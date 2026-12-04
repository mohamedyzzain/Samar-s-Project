"""Unified perception pipeline combining vehicle detection and Egyptian plate OCR."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Sequence, TypedDict

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.perception.detector import VehicleDetection, VehicleDetector
    from src.perception.ocr_reader import EgyptianPlateReader
else:
    from .detector import VehicleDetection, VehicleDetector
    from .ocr_reader import EgyptianPlateReader


class PerceptionResult(TypedDict):
    """Unified output payload returned by PerceptionPipeline.process_frame."""

    is_emergency: bool
    plate_text: str | None
    confidence: float


class PerceptionPipeline:
    """Pipeline Pattern wrapper chaining VehicleDetector and EgyptianPlateReader."""

    def __init__(
        self,
        detector: VehicleDetector | None = None,
        ocr_reader: EgyptianPlateReader | None = None,
    ) -> None:
        """Initialize or inject vehicle detection and LPR OCR components."""
        self.detector = detector if detector is not None else VehicleDetector()
        self.ocr_reader = (
            ocr_reader if ocr_reader is not None else EgyptianPlateReader()
        )

    @staticmethod
    def _extract_plate_candidate(vehicle_crop: np.ndarray) -> np.ndarray:
        """Focus on the lower vehicle bumper region where license plates typically sit."""
        height = vehicle_crop.shape[0]
        if height < 40:
            return vehicle_crop
        start_y = int(height * 0.45)
        return np.ascontiguousarray(vehicle_crop[start_y:, :].copy())

    def localize_plate_crop(
        self,
        frame: np.ndarray,
        vehicle_bbox: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Crop a vehicle ROI and localize the tightest Egyptian license plate region inside it."""
        vehicle_crop = self.detector.crop_region(frame, vehicle_bbox)
        if hasattr(self.detector, "detect_plate_bbox"):
            local_plate_bbox = self.detector.detect_plate_bbox(vehicle_crop)
            plate_crop = self.detector.crop_region(vehicle_crop, local_plate_bbox)
        else:
            height, width = vehicle_crop.shape[:2]
            start_y = int(height * 0.45) if height >= 40 else 0
            local_plate_bbox = [0, start_y, width, height]
            plate_crop = self._extract_plate_candidate(vehicle_crop)

        frame_plate_bbox = VehicleDetector.translate_bbox_to_frame(
            vehicle_bbox,
            local_plate_bbox,
            frame.shape,
        )
        return vehicle_crop, plate_crop, frame_plate_bbox

    def _run_ocr_detailed(self, image: np.ndarray) -> dict[str, Any]:
        """Call read_plate_detailed when available, or adapt legacy read_plate."""
        if hasattr(self.ocr_reader, "read_plate_detailed"):
            return self.ocr_reader.read_plate_detailed(image)
        plate_text, ocr_conf = self.ocr_reader.read_plate(image)
        return {
            "plate_text": plate_text,
            "confidence": float(ocr_conf),
            "raw_tokens": [],
            "preprocessed_image": None,
            "pass_used": "standard",
        }

    def analyze_frame_detailed(self, frame: np.ndarray) -> dict[str, Any]:
        """Run full pipeline with stage timings, crops, OCR diagnostics, and close-up fallback."""
        if (
            frame is None
            or not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim < 2
        ):
            raise ValueError("frame must be a non-empty NumPy BGR image array.")

        t_total_start = time.perf_counter()

        # Stage 1: Vehicle and emergency detection
        t1_start = time.perf_counter()
        detections: list[VehicleDetection] = self.detector.detect_vehicles(frame)
        stage1_ms = (time.perf_counter() - t1_start) * 1000.0

        stage2_ms = 0.0
        stage3_ms = 0.0

        # Close-up fallback when Stage 1 detects no full vehicle
        if not detections:
            t2_start = time.perf_counter()
            direct_bbox = None
            if hasattr(self.detector, "detect_plate_in_frame"):
                direct_bbox, _ = self.detector.detect_plate_in_frame(frame)
            stage2_ms = (time.perf_counter() - t2_start) * 1000.0

            plate_bboxes: list[list[int]] = []
            plate_crop: np.ndarray | None = None
            if direct_bbox is not None:
                plate_bboxes.append(direct_bbox)
                plate_crop = self.detector.crop_region(frame, direct_bbox)
            else:
                h, w = frame.shape[:2]
                aspect = float(w) / float(max(1, h))
                if aspect >= 1.75 and w <= 900:
                    plate_crop = frame

            if plate_crop is not None:
                t3_start = time.perf_counter()
                ocr_detail = self._run_ocr_detailed(plate_crop)
                stage3_ms = (time.perf_counter() - t3_start) * 1000.0
                total_ms = (time.perf_counter() - t_total_start) * 1000.0
                if ocr_detail.get("is_emergency_text"):
                    return {
                        "perception": {
                            "is_emergency": True,
                            "plate_text": None,
                            "confidence": float(ocr_detail.get("confidence", 0.0)),
                        },
                        "detections": [],
                        "emergency_details": None,
                        "plate_bboxes": plate_bboxes,
                        "plate_crop": plate_crop,
                        "preprocessed_plate": ocr_detail.get("preprocessed_image"),
                        "raw_ocr_tokens": ocr_detail.get("raw_tokens", []),
                        "ocr_pass_used": ocr_detail.get("pass_used"),
                        "stage_path": "emergency_ocr_bypass",
                        "timings_ms": {
                            "stage1_vehicle_ms": stage1_ms,
                            "stage2_plate_ms": stage2_ms,
                            "stage3_ocr_ms": stage3_ms,
                            "total_ms": total_ms,
                        },
                    }
                plate_text = ocr_detail["plate_text"]
                conf = float(ocr_detail["confidence"]) if plate_text is not None else 0.0
                return {
                    "perception": {
                        "is_emergency": False,
                        "plate_text": plate_text,
                        "confidence": conf,
                    },
                    "detections": [],
                    "emergency_details": None,
                    "plate_bboxes": plate_bboxes,
                    "plate_crop": plate_crop,
                    "preprocessed_plate": ocr_detail.get("preprocessed_image"),
                    "raw_ocr_tokens": ocr_detail.get("raw_tokens", []),
                    "ocr_pass_used": ocr_detail.get("pass_used"),
                    "stage_path": "direct_plate_fallback",
                    "timings_ms": {
                        "stage1_vehicle_ms": stage1_ms,
                        "stage2_plate_ms": stage2_ms,
                        "stage3_ocr_ms": stage3_ms,
                        "total_ms": total_ms,
                    },
                }

            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return {
                "perception": {
                    "is_emergency": False,
                    "plate_text": None,
                    "confidence": 0.0,
                },
                "detections": [],
                "emergency_details": None,
                "plate_bboxes": [],
                "plate_crop": None,
                "preprocessed_plate": None,
                "raw_ocr_tokens": [],
                "ocr_pass_used": None,
                "stage_path": "no_detection",
                "timings_ms": {
                    "stage1_vehicle_ms": stage1_ms,
                    "stage2_plate_ms": stage2_ms,
                    "stage3_ocr_ms": 0.0,
                    "total_ms": total_ms,
                },
            }

        # Stage 2: Zero-latency emergency bypass (emergency detections are sorted first)
        primary = detections[0]
        emergency_details = None
        if hasattr(self.detector, "evaluate_emergency_details"):
            emergency_details = self.detector.evaluate_emergency_details(
                frame,
                primary["bbox"],
                primary["class_name"],
            )

        if primary["is_emergency"]:
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return {
                "perception": {
                    "is_emergency": True,
                    "plate_text": None,
                    "confidence": float(primary["confidence"]),
                },
                "detections": detections,
                "emergency_details": emergency_details,
                "plate_bboxes": [],
                "plate_crop": None,
                "preprocessed_plate": None,
                "raw_ocr_tokens": [],
                "ocr_pass_used": None,
                "stage_path": "emergency_bypass",
                "timings_ms": {
                    "stage1_vehicle_ms": stage1_ms,
                    "stage2_plate_ms": 0.0,
                    "stage3_ocr_ms": 0.0,
                    "total_ms": total_ms,
                },
            }

        # Stage 3: Two-stage plate localization + Egyptian license plate OCR
        plate_bboxes_all: list[list[int]] = []
        last_plate_crop: np.ndarray | None = None
        last_ocr_detail: dict[str, Any] = {}

        for det in detections:
            t2_start = time.perf_counter()
            _, plate_crop, frame_plate_bbox = self.localize_plate_crop(
                frame, det["bbox"]
            )
            stage2_ms += (time.perf_counter() - t2_start) * 1000.0
            plate_bboxes_all.append(frame_plate_bbox)
            last_plate_crop = plate_crop

            t3_start = time.perf_counter()
            ocr_detail = self._run_ocr_detailed(plate_crop)
            stage3_ms += (time.perf_counter() - t3_start) * 1000.0
            last_ocr_detail = ocr_detail

            if ocr_detail.get("is_emergency_text"):
                total_ms = (time.perf_counter() - t_total_start) * 1000.0
                return {
                    "perception": {
                        "is_emergency": True,
                        "plate_text": None,
                        "confidence": max(
                            float(det["confidence"]),
                            float(ocr_detail.get("confidence", 0.0)),
                        ),
                    },
                    "detections": detections,
                    "emergency_details": emergency_details,
                    "plate_bboxes": plate_bboxes_all,
                    "plate_crop": plate_crop,
                    "preprocessed_plate": ocr_detail.get("preprocessed_image"),
                    "raw_ocr_tokens": ocr_detail.get("raw_tokens", []),
                    "ocr_pass_used": ocr_detail.get("pass_used"),
                    "stage_path": "emergency_ocr_bypass",
                    "timings_ms": {
                        "stage1_vehicle_ms": stage1_ms,
                        "stage2_plate_ms": stage2_ms,
                        "stage3_ocr_ms": stage3_ms,
                        "total_ms": total_ms,
                    },
                }

            if ocr_detail["plate_text"] is not None:
                total_ms = (time.perf_counter() - t_total_start) * 1000.0
                return {
                    "perception": {
                        "is_emergency": False,
                        "plate_text": ocr_detail["plate_text"],
                        "confidence": float(ocr_detail["confidence"]),
                    },
                    "detections": detections,
                    "emergency_details": emergency_details,
                    "plate_bboxes": plate_bboxes_all,
                    "plate_crop": plate_crop,
                    "preprocessed_plate": ocr_detail.get("preprocessed_image"),
                    "raw_ocr_tokens": ocr_detail.get("raw_tokens", []),
                    "ocr_pass_used": ocr_detail.get("pass_used"),
                    "stage_path": "two_stage_lpr",
                    "timings_ms": {
                        "stage1_vehicle_ms": stage1_ms,
                        "stage2_plate_ms": stage2_ms,
                        "stage3_ocr_ms": stage3_ms,
                        "total_ms": total_ms,
                    },
                }

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        return {
            "perception": {
                "is_emergency": False,
                "plate_text": None,
                "confidence": 0.0,
            },
            "detections": detections,
            "emergency_details": emergency_details,
            "plate_bboxes": plate_bboxes_all,
            "plate_crop": last_plate_crop,
            "preprocessed_plate": last_ocr_detail.get("preprocessed_image"),
            "raw_ocr_tokens": last_ocr_detail.get("raw_tokens", []),
            "ocr_pass_used": last_ocr_detail.get("pass_used"),
            "stage_path": "two_stage_lpr",
            "timings_ms": {
                "stage1_vehicle_ms": stage1_ms,
                "stage2_plate_ms": stage2_ms,
                "stage3_ocr_ms": stage3_ms,
                "total_ms": total_ms,
            },
        }

    def process_frame(self, frame: np.ndarray) -> PerceptionResult:
        """Detect vehicles, fast-track emergencies, and extract Egyptian plate text."""
        return self.analyze_frame_detailed(frame)["perception"]

    def __call__(self, frame: np.ndarray) -> PerceptionResult:
        """Allow invoking the pipeline instance directly on a frame."""
        return self.process_frame(frame)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if len(sys.argv) > 1:
        img_path = Path(sys.argv[1])
        input_frame = cv2.imread(str(img_path))
        if input_frame is None:
            raise FileNotFoundError(f"Unable to read image at: {img_path}")
    else:
        input_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    pipeline = PerceptionPipeline()
    payload = pipeline.process_frame(input_frame)
    print(f"Pipeline output payload: {payload}")
    print("PerceptionPipeline verification completed without errors.")
