"""Tests for LiveGateMonitor cooldown debounce, OCR throttling, HUD rendering, and snapshots."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.gate_controller import GateController
from src.database.repository import GateRepository
from src.ui.live_monitor import LiveGateMonitor, MonitorState, parse_video_source, shape_arabic_text


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _StubPipeline:
    def __init__(self, plate: str = "ا ب ج ١٢٣", is_emergency: bool = False) -> None:
        self.calls = 0
        self.plate = plate
        self.is_emergency = is_emergency

    def process_frame(self, frame: np.ndarray):
        self.calls += 1
        return {
            "is_emergency": self.is_emergency,
            "plate_text": None if self.is_emergency else self.plate,
            "confidence": 0.92,
        }


def test_parse_video_source_and_arabic_shaping() -> None:
    assert parse_video_source("0") == 0
    assert parse_video_source(" 1 ") == 1
    assert parse_video_source("http://192.168.1.15:8080/video") == "http://192.168.1.15:8080/video"
    shaped = shape_arabic_text("ا ب ج ١٢٣")
    assert isinstance(shaped, str) and len(shaped) > 0


def test_cooldown_debounces_duplicate_database_writes(tmp_path: Path) -> None:
    clock = _FakeClock(start=10.0)
    pipeline = _StubPipeline(plate="ا ب ج ١٢٣")

    with GateRepository(":memory:") as repo:
        repo.seed_dummy_data()
        with GateController(repository=repo, pipeline=pipeline) as ctrl:
            monitor = LiveGateMonitor(
                controller=ctrl,
                cooldown_seconds=5.0,
                snapshot_dir=tmp_path,
                async_inference=False,
                clock=clock,
            )
            frame = np.zeros((240, 320, 3), dtype=np.uint8)

            # Frame 1 with run_ocr=False should stay SCANNING
            st0 = monitor.analyze_frame(frame, run_ocr=False)
            assert st0.status_label == "SCANNING..."
            assert len(repo.get_recent_logs()) == 0

            # Frame 2 with run_ocr=True logs once
            st1 = monitor.analyze_frame(frame, run_ocr=True)
            assert st1.status_label == "GATE OPEN"
            assert len(repo.get_recent_logs()) == 1

            # Frame 3 within 5s cooldown uses cached decision (no duplicate DB row)
            clock.now = 12.5
            st2 = monitor.analyze_frame(frame, run_ocr=True)
            assert st2.status_label == "GATE OPEN"
            assert len(repo.get_recent_logs()) == 1

            # Frame 4 past 5s cooldown logs again
            clock.now = 16.0
            monitor.analyze_frame(frame, run_ocr=True)
            assert len(repo.get_recent_logs()) == 2


def test_render_hud_and_save_snapshot(tmp_path: Path) -> None:
    with GateRepository(":memory:") as repo:
        with GateController(repository=repo, pipeline=_StubPipeline()) as ctrl:
            monitor = LiveGateMonitor(
                controller=ctrl,
                snapshot_dir=tmp_path,
                async_inference=False,
            )
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            state = MonitorState(
                detections=[
                    {"class_name": "car", "confidence": 0.9, "bbox": [100, 150, 500, 430], "is_emergency": False}
                ],
                plate_bboxes=[[220, 340, 380, 400]],
                decision={"action": "OPEN", "reason": "Authorized Resident", "plate": "ا ب ج ١٢٣"},
                status_label="GATE OPEN",
            )
            annotated = monitor.render_hud(frame, state, fps=29.5, snapshot_notice="Saved test")
            assert annotated.shape == frame.shape
            saved = monitor.save_snapshot(annotated)
            assert saved.is_file()
