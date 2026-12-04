"""Tests for DashboardCameraSession threaded capture, detection stages, cooldown, and DB cleanup."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.database.repository import GateRepository
from src.ui.camera_session import DashboardCameraSession


class _FakeCapture:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame
        self._opened = True
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if not self._opened:
            return False, None
        return True, self._frame.copy()

    def release(self) -> None:
        self._opened = False
        self.released = True


class _StubDetector:
    def __init__(self, emergency: bool = False) -> None:
        self.plate_conf_threshold = 0.45
        self._emergency = emergency

    def detect_vehicles(self, frame: np.ndarray):
        return [
            {
                "class_name": "ambulance" if self._emergency else "car",
                "confidence": 0.94,
                "bbox": [40, 40, 260, 200],
                "is_emergency": self._emergency,
            }
        ]

    def crop_region(self, frame: np.ndarray, bbox, padding: int = 0):
        x1, y1, x2, y2 = bbox
        return frame[y1:y2, x1:x2].copy()

    def detect_plate_bbox(self, vehicle_crop: np.ndarray):
        h, w = vehicle_crop.shape[:2]
        return [20, h // 2, w - 20, h - 10]

    def evaluate_emergency_details(self, frame, bbox, class_name):
        return {
            "is_emergency": self._emergency,
            "red_ratio": 0.05 if self._emergency else 0.0,
            "blue_ratio": 0.05 if self._emergency else 0.0,
            "white_ratio": 0.40 if self._emergency else 0.0,
            "trigger_reason": "Dual Red+Blue Roof Lightbar" if self._emergency else "Normal Vehicle Profile",
        }


class _StubOCR:
    def read_plate_detailed(self, plate_img: np.ndarray):
        return {
            "plate_text": "ا ب ج ١٢٣",
            "confidence": 0.91,
            "raw_tokens": [{"raw_text": "أ ب ج 123", "confidence": 0.91}],
            "preprocessed_image": plate_img[:, :, 0],
            "pass_used": "clahe",
        }


class _StubPipeline:
    def __init__(self, emergency: bool = False) -> None:
        self.detector = _StubDetector(emergency=emergency)
        self.ocr_reader = _StubOCR()

    def localize_plate_crop(self, frame: np.ndarray, vehicle_bbox):
        crop = self.detector.crop_region(frame, vehicle_bbox)
        local_plate = self.detector.detect_plate_bbox(crop)
        plate_crop = self.detector.crop_region(crop, local_plate)
        frame_plate = [
            vehicle_bbox[0] + local_plate[0],
            vehicle_bbox[1] + local_plate[1],
            vehicle_bbox[0] + local_plate[2],
            vehicle_bbox[1] + local_plate[3],
        ]
        return crop, plate_crop, frame_plate


def test_camera_session_live_detection_cooldown_and_release(tmp_path: Path) -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cap = _FakeCapture(frame)

    with GateRepository(":memory:") as repo:
        repo.add_resident("Real Driver", "ا ب ج ١٢٣", "A-1")
        pipeline = _StubPipeline(emergency=False)

        session = DashboardCameraSession(
            source=0,
            pipeline=pipeline,  # type: ignore[arg-type]
            repository=repo,
            ocr_interval=5,
            cooldown_seconds=10.0,
            snapshot_dir=tmp_path,
            capture_factory=lambda _src: cap,
        )
        session.start()

        deadline = time.monotonic() + 3.0
        snap = {}
        while time.monotonic() < deadline:
            snap = session.get_snapshot()
            if snap["decision"] is not None and snap["annotated_frame"] is not None:
                break
            time.sleep(0.05)

        assert snap["decision"] == {
            "action": "OPEN",
            "reason": "Authorized Resident",
            "plate": "ا ب ج ١٢٣",
        }
        assert snap["status_label"] == "GATE OPEN"
        assert snap["plate_crop"] is not None
        assert snap["preprocessed_plate"] is not None
        assert len(repo.get_recent_logs()) == 1  # Cooldown debounced further frames

        saved = session.save_current_snapshot()
        assert saved is not None and saved.is_file()

        session.stop()
        assert cap.released is True


def test_repository_clear_access_logs() -> None:
    with GateRepository(":memory:") as repo:
        repo.log_access("ا ب ج ١٢٣", "Authorized Resident", action="OPEN")
        repo.log_access("م ج ه ٩٩٩", "Unknown/Visitor", action="DENY")
        assert repo.get_access_stats()["total_attempts"] == 2
        removed = repo.clear_access_logs()
        assert removed == 2
        assert repo.get_access_stats()["total_attempts"] == 0
