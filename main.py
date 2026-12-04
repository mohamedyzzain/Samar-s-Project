"""SafeGate AI entrypoint for live gate monitoring, image inspection, dashboard, and simulation."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.core import GateController
from src.database import GateRepository
from src.perception.pipeline import PerceptionResult
from src.ui import LiveGateMonitor, MonitorState, parse_video_source

PROJECT_ROOT = Path(__file__).resolve().parent


class SimulatedPerceptionPipeline:
    """Deterministic perception pipeline stub yielding pre-built test payloads."""

    def __init__(self, payloads: Sequence[PerceptionResult]) -> None:
        self._payloads: deque[PerceptionResult] = deque(payloads)

    def process_frame(self, frame: np.ndarray) -> PerceptionResult:
        """Return the next simulated perception payload for an incoming frame."""
        if not self._payloads:
            raise RuntimeError("No more simulated perception payloads remaining.")
        return self._payloads.popleft()


def _configure_runtime() -> None:
    """Ensure UTF-8 stdout encoding and standard application logging."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def run_integration_test() -> None:
    """Simulate emergency and resident traffic through GateController in an isolated in-memory DB."""
    _configure_runtime()

    payloads: list[PerceptionResult] = [
        {"is_emergency": True, "plate_text": None, "confidence": 0.96},
        {"is_emergency": False, "plate_text": "ا ب ج ١٢٣", "confidence": 0.92},
        {"is_emergency": False, "plate_text": "م ج ه ٩٩٩", "confidence": 0.87},
    ]
    expected_decisions = [
        {"action": "OPEN", "reason": "Emergency Vehicle Bypass", "plate": "EMERGENCY"},
        {"action": "OPEN", "reason": "Authorized Resident", "plate": "ا ب ج ١٢٣"},
        {"action": "DENY", "reason": "Unknown/Visitor", "plate": "م ج ه ٩٩٩"},
    ]

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    with GateRepository(":memory:") as repo:
        repo.seed_dummy_data()
        pipeline = SimulatedPerceptionPipeline(payloads)

        with GateController(repository=repo, pipeline=pipeline) as controller:
            for idx, expected in enumerate(expected_decisions, start=1):
                decision = controller.process_frame(dummy_frame)
                print(f"Scenario {idx} Decision: {decision}")
                assert decision == expected, (
                    f"Scenario {idx} mismatch: expected {expected}, got {decision}"
                )

        recent_logs = repo.get_recent_logs(limit=5)
        print("Recent Access_Logs entries in isolated simulation DB:")
        for log_id, plate, timestamp, status in recent_logs:
            print(f"  [{log_id}] {timestamp} | plate={plate} | status={status}")

        persisted_pairs = {(plate, status) for _, plate, _, status in recent_logs}
        assert ("EMERGENCY", "Emergency Vehicle Bypass") in persisted_pairs
        assert ("ا ب ج ١٢٣", "Authorized Resident") in persisted_pairs
        assert ("م ج ه ٩٩٩", "Unknown/Visitor") in persisted_pairs

    print("End-to-end SafeGate AI integration test passed.")


def run_image_inspection(
    image_path: str | Path,
    max_fuzzy_distance: int = 0,
) -> None:
    """Run the full PerceptionPipeline and GateController on a single image and save HUD output."""
    _configure_runtime()
    resolved = Path(image_path)
    frame = cv2.imread(str(resolved))
    if frame is None:
        raise FileNotFoundError(f"Unable to read image at: {resolved}")

    with GateRepository() as repo:
        with GateController(
            repository=repo,
            max_fuzzy_distance=max_fuzzy_distance,
        ) as controller:
            detailed = controller.pipeline.analyze_frame_detailed(frame)
            perception = detailed["perception"]
            decision = controller.evaluate_perception(perception)

            status_label = (
                "GATE OPEN" if decision["action"] == "OPEN" else "ACCESS DENIED"
            )
            if decision["plate"] is None and not perception["is_emergency"]:
                status_label = "SCANNING..."

            monitor = LiveGateMonitor(
                controller=controller,
                async_inference=False,
            )
            state = MonitorState(
                detections=detailed["detections"],
                plate_bboxes=detailed["plate_bboxes"],
                decision=decision,
                status_label=status_label,
            )
            annotated = monitor.render_hud(frame, state, fps=0.0)
            saved_path = monitor.save_snapshot(annotated)

    print("=== SafeGate AI Single-Image Inspection ===")
    print(f"Image          : {resolved}")
    print(f"Stage Path     : {detailed['stage_path']}")
    print(f"Detections     : {len(detailed['detections'])}")
    print(f"Plate BBoxes   : {detailed['plate_bboxes']}")
    print(f"OCR Pass       : {detailed['ocr_pass_used']}")
    print(f"Perception     : {perception}")
    print(f"Gate Decision  : {decision}")
    print(f"Timings (ms)   : {detailed['timings_ms']}")
    print(f"Annotated Out  : {saved_path}")


def run_dashboard() -> None:
    """Launch the SafeGate AI Streamlit Admin Dashboard."""
    _configure_runtime()
    app_path = PROJECT_ROOT / "src" / "ui" / "app.py"
    if not app_path.is_file():
        raise FileNotFoundError(f"Dashboard app not found at: {app_path}")
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    subprocess.run(cmd, check=True)


def run_live_monitor(
    source: int | str,
    ocr_interval: int = 10,
    cooldown: float = 5.0,
    max_fuzzy_distance: int = 0,
) -> None:
    """Launch LiveGateMonitor connected to data/safegate.db."""
    _configure_runtime()
    logger = logging.getLogger(__name__)
    logger.info("Starting SafeGate AI Live Monitor on source=%r", source)

    with GateRepository() as repo:
        controller = GateController(
            repository=repo,
            max_fuzzy_distance=max_fuzzy_distance,
        )
        monitor = LiveGateMonitor(
            source=source,
            controller=controller,
            ocr_interval=ocr_interval,
            cooldown_seconds=cooldown,
        )
        try:
            monitor.run()
        except KeyboardInterrupt:
            logger.info("Interrupted by user. Closing SafeGate AI monitor.")
        finally:
            monitor.close()
            controller.close()


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for SafeGate AI."""
    parser = argparse.ArgumentParser(
        description="SafeGate AI Smart Gate Access Control & Live Monitor",
    )
    parser.add_argument(
        "--source",
        default="0",
        help=(
            "Video source: local webcam index (e.g. 0) or IP/RTSP stream URL "
            "(e.g. http://192.168.1.15:8080/video). Default: 0."
        ),
    )
    parser.add_argument(
        "--ocr-interval",
        type=int,
        default=10,
        help="Run heavy OCR every N processed frames (default: 10).",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=5.0,
        help="Seconds to debounce duplicate DB logging per unique plate (default: 5.0).",
    )
    parser.add_argument(
        "--fuzzy",
        type=int,
        default=0,
        choices=[0, 1],
        help="Maximum Levenshtein edit distance for resident plate matching (0=exact, 1=fuzzy).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Run full SafeGate AI inspection on a single image file and save an annotated HUD snapshot.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the Streamlit Admin Dashboard (src/ui/app.py).",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run the offline DB integration simulation instead of live camera monitoring.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint dispatching live monitoring, dashboard, image inspection, or simulation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.simulate:
        run_integration_test()
        return

    if args.dashboard:
        run_dashboard()
        return

    if args.image:
        run_image_inspection(args.image, max_fuzzy_distance=args.fuzzy)
        return

    parsed_source = parse_video_source(args.source)
    run_live_monitor(
        source=parsed_source,
        ocr_interval=args.ocr_interval,
        cooldown=args.cooldown,
        max_fuzzy_distance=args.fuzzy,
    )


if __name__ == "__main__":
    main()
