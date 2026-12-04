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


def test_emergency_heuristic_police_blue_beacon_triggers() -> None:
    det = _make_detector_without_weights()
    frame = np.full((300, 400, 3), 25, dtype=np.uint8)  # Dark police patrol car
    frame[55:85, 130:270] = (255, 40, 0)  # Blue roof lightbar

    details = det.evaluate_emergency_details(frame, [50, 50, 350, 250], "car")
    assert details["is_emergency"] is True
    assert details["emergency_type"] == "Police"


def test_emergency_heuristic_fire_truck_red_body_triggers() -> None:
    det = _make_detector_without_weights()
    frame = np.full((300, 400, 3), (20, 20, 220), dtype=np.uint8)  # Red fire truck body
    frame[130:160, 55:345] = (245, 245, 245)  # White reflective stripe

    details = det.evaluate_emergency_details(frame, [50, 50, 350, 250], "truck")
    assert details["is_emergency"] is True
    assert details["emergency_type"] == "Fire Truck"


def test_emergency_heuristic_egyptian_ambulance_yellow_livery_triggers() -> None:
    det = _make_detector_without_weights()
    frame = np.full((300, 400, 3), 245, dtype=np.uint8)  # White ambulance body
    # Paint yellow stripe in middle body band (0.25H to 0.65H of [50, 50, 350, 250] -> y=100..180)
    frame[120:155, 60:340] = (0, 220, 240)  # BGR yellow (H~27, S=255, V=240)

    details = det.evaluate_emergency_details(frame, [50, 50, 350, 250], "truck")
    assert details["is_emergency"] is True
    assert details["trigger_reason"] == "Egyptian Ambulance Livery (White + Yellow/Blue Band)"


def test_emergency_heuristic_egyptian_ambulance_blue_livery_triggers() -> None:
    det = _make_detector_without_weights()
    frame = np.full((300, 400, 3), 245, dtype=np.uint8)  # White ambulance body
    frame[120:155, 60:340] = (230, 80, 10)  # BGR blue stripe in middle body band

    details = det.evaluate_emergency_details(frame, [50, 50, 350, 250], "car")
    assert details["is_emergency"] is True
    assert details["trigger_reason"] == "Egyptian Ambulance Livery (White + Yellow/Blue Band)"


def test_emergency_heuristic_yellow_taxi_not_white_returns_false() -> None:
    det = _make_detector_without_weights()
    frame = np.full((300, 400, 3), 40, dtype=np.uint8)  # Dark body, not white
    frame[120:155, 60:340] = (0, 220, 240)  # Yellow band

    details = det.evaluate_emergency_details(frame, [50, 50, 350, 250], "car")
    assert details["is_emergency"] is False


def test_emergency_heuristic_police_blue_beacon_triggers() -> None:
    det = _make_detector_without_weights()
    frame = np.full((300, 400, 3), 25, dtype=np.uint8)  # Dark police patrol car
    frame[55:85, 130:270] = (255, 40, 0)  # Blue roof lightbar

    details = det.evaluate_emergency_details(frame, [50, 50, 350, 250], "car")
    assert details["is_emergency"] is True
    assert details["emergency_type"] == "Police"


def test_emergency_heuristic_fire_truck_red_body_triggers() -> None:
    det = _make_detector_without_weights()
    frame = np.full((300, 400, 3), (20, 20, 220), dtype=np.uint8)  # Red fire truck body
    frame[130:160, 55:345] = (245, 245, 245)  # White reflective stripe

    details = det.evaluate_emergency_details(frame, [50, 50, 350, 250], "truck")
    assert details["is_emergency"] is True
    assert details["emergency_type"] == "Fire Truck"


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
    def __init__(
        self,
        plate_text: str | None = "ا ب ج ١٢٣",
        conf: float = 0.91,
        is_emergency_text: bool = False,
    ) -> None:
        self.calls = 0
        self.received_shapes: list[tuple[int, ...]] = []
        self._plate_text = plate_text
        self._conf = conf
        self._is_emergency_text = is_emergency_text

    def read_plate_detailed(self, plate_img: np.ndarray):
        self.calls += 1
        self.received_shapes.append(plate_img.shape)
        return {
            "plate_text": self._plate_text,
            "confidence": self._conf,
            "raw_tokens": [],
            "preprocessed_image": plate_img,
            "pass_used": "clahe",
            "is_emergency_text": self._is_emergency_text,
            "emergency_keyword": "اسعاف" if self._is_emergency_text else None,
        }

    def read_plate(self, plate_img: np.ndarray):
        self.calls += 1
        self.received_shapes.append(plate_img.shape)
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


def test_pipeline_never_falls_back_to_full_vehicle_crop_on_ocr_none() -> None:
    det = _StubDetector(
        [{"class_name": "truck", "confidence": 0.90, "bbox": [10, 10, 210, 210], "is_emergency": False}]
    )
    ocr = _StubOCR(plate_text=None, conf=0.0)
    pipeline = PerceptionPipeline(detector=det, ocr_reader=ocr)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    detailed = pipeline.analyze_frame_detailed(frame)
    assert ocr.calls == 1
    assert ocr.received_shapes == [(100, 200, 3)]  # Strictly plate_crop, never 200x200 vehicle_crop
    assert detailed["perception"]["plate_text"] is None


def test_pipeline_promotes_ocr_emergency_keyword_to_emergency_bypass() -> None:
    det = _StubDetector(
        [{"class_name": "truck", "confidence": 0.92, "bbox": [10, 10, 210, 210], "is_emergency": False}]
    )
    ocr = _StubOCR(plate_text=None, conf=0.88, is_emergency_text=True)
    pipeline = PerceptionPipeline(detector=det, ocr_reader=ocr)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    detailed = pipeline.analyze_frame_detailed(frame)
    assert detailed["stage_path"] == "emergency_ocr_bypass"
    assert detailed["perception"]["is_emergency"] is True
    assert detailed["perception"]["plate_text"] is None
