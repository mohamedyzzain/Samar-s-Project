"""Tests for VehicleDetector HSV emergency heuristics, bbox math, and PerceptionPipeline."""

from __future__ import annotations

import numpy as np

from src.perception.detector import VehicleDetector
from src.perception.pipeline import PerceptionPipeline


def _make_detector_without_weights() -> VehicleDetector:
    det = object.__new__(VehicleDetector)
    det.device = "cpu"
    det.conf_threshold = 0.25
    det.plate_conf_threshold = 0.45
    det.enable_emergency_heuristic = True
    det.plate_model = None
    return det


def test_emergency_heuristic_dual_lightbar_triggers() -> None:
    det = _make_detector_without_weights()
    frame = np.full((300, 400, 3), 200, dtype=np.uint8)
    # Paint vivid red and blue lightbar patches inside top 30% roof band of bbox [50, 50, 350, 250]
    frame[55:85, 110:190] = (0, 0, 255)   # BGR red
    frame[55:85, 210:290] = (255, 0, 0)   # BGR blue

    details = det.evaluate_emergency_details(frame, [50, 50, 350, 250], "car")
    assert details["is_emergency"] is True
    assert details["trigger_reason"] == "Dual Red+Blue Roof Lightbar"


def test_emergency_heuristic_white_truck_single_beacon_triggers() -> None:
    det = _make_detector_without_weights()
    frame = np.full((300, 400, 3), 245, dtype=np.uint8)  # Bright white body
    frame[55:85, 120:260] = (0, 0, 255)  # Single red beacon on roof

    details = det.evaluate_emergency_details(frame, [50, 50, 350, 250], "truck")
    assert details["is_emergency"] is True
    assert details["trigger_reason"] == "Large White Vehicle + Beacon"


def test_emergency_heuristic_normal_car_returns_false() -> None:
    det = _make_detector_without_weights()
    frame = np.full((300, 400, 3), 90, dtype=np.uint8)
    details = det.evaluate_emergency_details(frame, [50, 50, 350, 250], "car")
    assert details["is_emergency"] is False


def test_bbox_translation_and_bumper_fallback() -> None:
    translated = VehicleDetector.translate_bbox_to_frame(
        [100, 50, 400, 300],
        [20, 120, 180, 200],
        frame_shape=(480, 640, 3),
    )
    assert translated == [120, 170, 280, 250]
    bumper = VehicleDetector._bumper_fallback_bbox(200, 400)
    assert bumper == [60, 100, 340, 190]


class _StubDetector:
    def __init__(self, detections, direct_bbox=None) -> None:
        self._detections = detections
        self._direct_bbox = direct_bbox

    def detect_vehicles(self, frame: np.ndarray):
        return self._detections

    def crop_region(self, frame: np.ndarray, bbox, padding: int = 0):
        x1, y1, x2, y2 = bbox
        return frame[y1:y2, x1:x2].copy()

    def detect_plate_bbox(self, vehicle_crop: np.ndarray):
        h, w = vehicle_crop.shape[:2]
        return [0, h // 2, w, h]

    def detect_plate_in_frame(self, frame: np.ndarray):
        if self._direct_bbox is None:
            return None, 0.0
        return self._direct_bbox, 0.92

    def evaluate_emergency_details(self, frame, bbox, class_name):
        return {"is_emergency": self._detections[0]["is_emergency"]}


class _StubOCR:
    def __init__(self, plate_text: str | None = "ا ب ج ١٢٣", conf: float = 0.91) -> None:
        self.calls = 0
        self._plate_text = plate_text
        self._conf = conf

    def read_plate_detailed(self, plate_img: np.ndarray):
        self.calls += 1
        return {
            "plate_text": self._plate_text,
            "confidence": self._conf,
            "raw_tokens": [],
            "preprocessed_image": plate_img,
            "pass_used": "clahe",
        }

    def read_plate(self, plate_img: np.ndarray):
        self.calls += 1
        return self._plate_text, self._conf


def test_pipeline_emergency_bypass_skips_ocr() -> None:
    det = _StubDetector(
        [{"class_name": "ambulance", "confidence": 0.95, "bbox": [10, 10, 200, 200], "is_emergency": True}]
    )
    ocr = _StubOCR()
    pipeline = PerceptionPipeline(detector=det, ocr_reader=ocr)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    detailed = pipeline.analyze_frame_detailed(frame)
    assert detailed["stage_path"] == "emergency_bypass"
    assert detailed["perception"]["is_emergency"] is True
    assert detailed["perception"]["plate_text"] is None
    assert ocr.calls == 0


def test_pipeline_closeup_plate_fallback_when_no_vehicle_detected() -> None:
    det = _StubDetector([], direct_bbox=[20, 20, 280, 140])
    ocr = _StubOCR("س م ر ٤٥٦٧", 0.89)
    pipeline = PerceptionPipeline(detector=det, ocr_reader=ocr)
    frame = np.zeros((160, 300, 3), dtype=np.uint8)

    detailed = pipeline.analyze_frame_detailed(frame)
    assert detailed["stage_path"] == "direct_plate_fallback"
    assert detailed["perception"]["plate_text"] == "س م ر ٤٥٦٧"
    assert ocr.calls == 1
