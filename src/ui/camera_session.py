"""Threaded live camera capture and real-time AI detection session for the Streamlit dashboard."""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.core import AccessDecision, GateController
from src.core.access_strategy import ResidentVerificationStrategy
from src.database import GateRepository
from src.perception import PerceptionPipeline, VehicleDetection, VehicleDetector
from src.ui.live_monitor import DEFAULT_SNAPSHOT_DIR, LiveGateMonitor, MonitorState, parse_video_source

logger = logging.getLogger(__name__)


def open_video_capture(source: int | str) -> cv2.VideoCapture:
    """Open webcam index (with DirectShow on Windows) or network IP/RTSP stream URL."""
    if isinstance(source, int):
        if os.name == "nt":
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if cap is not None and cap.isOpened():
                return cap
            if cap is not None:
                cap.release()
        return cv2.VideoCapture(source)

    cap = cv2.VideoCapture(source)
    if cap is not None:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def probe_available_webcams(max_index: int = 4) -> list[int]:
    """Probe local camera indices [0..max_index-1] and return indices delivering valid frames."""
    available: list[int] = []
    for idx in range(max(1, int(max_index))):
        cap = open_video_capture(idx)
        try:
            if cap is not None and cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    available.append(idx)
        finally:
            if cap is not None:
                cap.release()
    return available


class DashboardCameraSession:
    """Runs background video capture and throttled multi-stage AI detection for Streamlit UI."""

    def __init__(
        self,
        source: int | str,
        pipeline: PerceptionPipeline,
        repository: GateRepository,
        *,
        ocr_interval: int = 8,
        cooldown_seconds: float = 5.0,
        max_fuzzy_distance: int = 0,
        plate_conf_threshold: float = 0.45,
        enable_closeup_fallback: bool = True,
        snapshot_dir: str | Path = DEFAULT_SNAPSHOT_DIR,
        capture_factory: Optional[Callable[[int | str], cv2.VideoCapture]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.source = parse_video_source(source)
        self.pipeline = pipeline
        self.repository = repository
        self.snapshot_dir = Path(snapshot_dir)
        self._capture_factory = capture_factory or open_video_capture
        self._clock = clock

        self._policy_lock = threading.Lock()
        self.ocr_interval = max(1, int(ocr_interval))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.max_fuzzy_distance = max(0, int(max_fuzzy_distance))
        self.plate_conf_threshold = float(plate_conf_threshold)
        self.enable_closeup_fallback = bool(enable_closeup_fallback)

        self._controller = GateController(
            repository=self.repository,
            pipeline=self.pipeline,
            max_fuzzy_distance=self.max_fuzzy_distance,
        )
        self._hud_helper = LiveGateMonitor(
            source=self.source,
            controller=self._controller,
            snapshot_dir=self.snapshot_dir,
            async_inference=False,
        )

        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._state_lock = threading.Lock()
        self._cooldown_lock = threading.Lock()

        self._latest_raw_frame: np.ndarray | None = None
        self._last_annotated_frame: np.ndarray | None = None
        self._fps: float = 0.0
        self._inference_count: int = 0
        self._error: str | None = None

        self._last_logged_at: dict[str, float] = {}
        self._cached_decisions: dict[str, AccessDecision] = {}

        self._state: dict[str, Any] = {
            "detections": [],
            "plate_bboxes": [],
            "decision": None,
            "status_label": "SCANNING...",
            "stage_status": "Initializing camera stream...",
            "stage_path": "idle",
            "emergency_details": None,
            "plate_crop": None,
            "preprocessed_plate": None,
            "raw_ocr_tokens": [],
            "ocr_pass_used": None,
            "timings_ms": {
                "stage1_vehicle_ms": 0.0,
                "stage2_plate_ms": 0.0,
                "stage3_ocr_ms": 0.0,
                "total_ms": 0.0,
            },
            "updated_at": 0.0,
        }

        self._capture_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None

    def update_policy(
        self,
        *,
        max_fuzzy_distance: int | None = None,
        plate_conf_threshold: float | None = None,
        ocr_interval: int | None = None,
        cooldown_seconds: float | None = None,
        enable_closeup_fallback: bool | None = None,
    ) -> None:
        """Update detection/OCR/cooldown parameters live without restarting the camera."""
        with self._policy_lock:
            if max_fuzzy_distance is not None:
                self.max_fuzzy_distance = max(0, int(max_fuzzy_distance))
                self._controller.max_fuzzy_distance = self.max_fuzzy_distance
                if isinstance(self._controller.resident_strategy, ResidentVerificationStrategy):
                    self._controller.resident_strategy.max_fuzzy_distance = self.max_fuzzy_distance
            if plate_conf_threshold is not None:
                self.plate_conf_threshold = float(plate_conf_threshold)
                if hasattr(self.pipeline, "detector") and hasattr(
                    self.pipeline.detector, "plate_conf_threshold"
                ):
                    self.pipeline.detector.plate_conf_threshold = self.plate_conf_threshold
            if ocr_interval is not None:
                self.ocr_interval = max(1, int(ocr_interval))
            if cooldown_seconds is not None:
                self.cooldown_seconds = max(0.0, float(cooldown_seconds))
            if enable_closeup_fallback is not None:
                self.enable_closeup_fallback = bool(enable_closeup_fallback)

    def start(self) -> None:
        """Start capture and inference worker threads if not already running."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._error = None
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="safegate-dash-capture",
            daemon=True,
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="safegate-dash-infer",
            daemon=True,
        )
        self._capture_thread.start()
        self._inference_thread.start()

    @property
    def is_running(self) -> bool:
        """Return True while the camera session is active."""
        return (
            not self._stop_event.is_set()
            and self._capture_thread is not None
            and self._capture_thread.is_alive()
        )

    def _set_stage(self, stage_status: str) -> None:
        with self._state_lock:
            self._state["stage_status"] = stage_status

    def _evaluate_with_cooldown(
        self,
        key: str,
        perception_data: dict[str, Any],
        cooldown_seconds: float,
    ) -> AccessDecision:
        """Evaluate GateController decision while debouncing duplicate DB log entries."""
        now = self._clock()
        with self._cooldown_lock:
            last_seen = self._last_logged_at.get(key)
            if (
                last_seen is not None
                and (now - last_seen) < cooldown_seconds
                and key in self._cached_decisions
            ):
                return self._cached_decisions[key]

            decision = self._controller.evaluate_perception(perception_data)
            self._last_logged_at[key] = now
            self._cached_decisions[key] = decision
            return decision

    def _capture_loop(self) -> None:
        """Continuously read frames from webcam or stream URL without blocking inference."""
        cap: cv2.VideoCapture | None = None
        try:
            cap = self._capture_factory(self.source)
            if cap is None or not cap.isOpened():
                with self._state_lock:
                    self._error = f"Unable to open camera source {self.source!r}."
                    self._state["stage_status"] = "Camera open failed"
                self._stop_event.set()
                return

            self._set_stage("Camera connected — scanning for vehicles...")
            last_tick = time.perf_counter()
            consecutive_failures = 0

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    consecutive_failures += 1
                    if consecutive_failures >= 25:
                        with self._state_lock:
                            self._error = f"Camera stream {self.source!r} lost signal."
                            self._state["stage_status"] = "Camera stream disconnected"
                        self._stop_event.set()
                        break
                    time.sleep(0.03)
                    continue

                consecutive_failures = 0
                now_perf = time.perf_counter()
                dt = now_perf - last_tick
                last_tick = now_perf
                instant_fps = 1.0 / dt if dt > 0 else 0.0

                with self._frame_lock:
                    self._latest_raw_frame = frame
                    self._fps = (
                        instant_fps
                        if self._fps == 0.0
                        else (0.85 * self._fps + 0.15 * instant_fps)
                    )
                    self._frame_ready.set()

                time.sleep(0.005)
        except Exception as exc:
            logger.exception("Dashboard camera capture error")
            with self._state_lock:
                self._error = f"Camera capture error: {exc}"
            self._stop_event.set()
        finally:
            if cap is not None:
                cap.release()

    def _run_ocr_detailed(self, image: np.ndarray) -> dict[str, Any]:
        if hasattr(self.pipeline.ocr_reader, "read_plate_detailed"):
            return self.pipeline.ocr_reader.read_plate_detailed(image)
        plate_text, ocr_conf = self.pipeline.ocr_reader.read_plate(image)
        return {
            "plate_text": plate_text,
            "confidence": float(ocr_conf),
            "raw_tokens": [],
            "preprocessed_image": None,
            "pass_used": "standard",
        }

    def _analyze_live_frame(self, frame: np.ndarray) -> None:
        """Execute Stage 1 -> Stage 2 -> throttled Stage 3 detection and update live state."""
        with self._policy_lock:
            ocr_interval = self.ocr_interval
            cooldown_seconds = self.cooldown_seconds
            enable_closeup = self.enable_closeup_fallback

        self._inference_count += 1
        now = self._clock()
        t_total_start = time.perf_counter()

        with self._state_lock:
            prev_decision = self._state["decision"]
            prev_status = self._state["status_label"]
            prev_updated = float(self._state["updated_at"])
            prev_plate_crop = self._state["plate_crop"]
            prev_preproc = self._state["preprocessed_plate"]
            prev_tokens = self._state["raw_ocr_tokens"]
            prev_pass = self._state["ocr_pass_used"]

        holding_recent = (
            prev_decision is not None and (now - prev_updated) < cooldown_seconds
        )

        # Stage 1: Vehicle & Emergency Detection
        self._set_stage("Stage 1: Detecting vehicles & emergency beacons...")
        t1_start = time.perf_counter()
        detections: list[VehicleDetection] = self.pipeline.detector.detect_vehicles(frame)
        stage1_ms = (time.perf_counter() - t1_start) * 1000.0

        stage2_ms = 0.0
        stage3_ms = 0.0

        # Case A: Emergency Vehicle Detected -> Zero-Latency Bypass
        if detections and detections[0]["is_emergency"]:
            primary = detections[0]
            em_details = (
                self.pipeline.detector.evaluate_emergency_details(
                    frame, primary["bbox"], primary["class_name"]
                )
                if hasattr(self.pipeline.detector, "evaluate_emergency_details")
                else None
            )
            decision = self._evaluate_with_cooldown(
                "EMERGENCY",
                {
                    "is_emergency": True,
                    "plate_text": None,
                    "confidence": float(primary["confidence"]),
                },
                cooldown_seconds,
            )
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            with self._state_lock:
                self._state.update(
                    {
                        "detections": detections,
                        "plate_bboxes": [],
                        "decision": decision,
                        "status_label": "GATE OPEN",
                        "stage_status": "Stage 1: Emergency vehicle detected -> Zero-Latency Bypass!",
                        "stage_path": "emergency_bypass",
                        "emergency_details": em_details,
                        "plate_crop": None,
                        "preprocessed_plate": None,
                        "raw_ocr_tokens": [],
                        "ocr_pass_used": None,
                        "timings_ms": {
                            "stage1_vehicle_ms": stage1_ms,
                            "stage2_plate_ms": 0.0,
                            "stage3_ocr_ms": 0.0,
                            "total_ms": total_ms,
                        },
                        "updated_at": now,
                    }
                )
            return

        # Case B: Normal Vehicle(s) Detected -> Stage 2 Plate Localization + Throttled Stage 3 OCR
        if detections:
            self._set_stage("Stage 2: Localizing Egyptian license plate...")
            plate_bboxes: list[list[int]] = []
            plate_crops: list[tuple[np.ndarray, np.ndarray]] = []

            t2_start = time.perf_counter()
            for det in detections:
                vehicle_crop, plate_crop, frame_plate_bbox = (
                    self.pipeline.localize_plate_crop(frame, det["bbox"])
                )
                plate_bboxes.append(frame_plate_bbox)
                plate_crops.append((vehicle_crop, plate_crop))
            stage2_ms = (time.perf_counter() - t2_start) * 1000.0

            em_details = (
                self.pipeline.detector.evaluate_emergency_details(
                    frame, detections[0]["bbox"], detections[0]["class_name"]
                )
                if hasattr(self.pipeline.detector, "evaluate_emergency_details")
                else None
            )

            run_ocr = (
                self._inference_count == 1
                or (self._inference_count % ocr_interval) == 0
                or not holding_recent
            )

            if run_ocr and plate_crops:
                self._set_stage("Stage 3: Running Arabic OCR & Egyptian normalization...")
                t3_start = time.perf_counter()
                chosen_crop = plate_crops[0][1]
                ocr_detail: dict[str, Any] = {}
                matched_decision: AccessDecision | None = None

                for det_idx, (_, plate_crop) in enumerate(plate_crops):
                    chosen_crop = plate_crop
                    ocr_detail = self._run_ocr_detailed(plate_crop)

                    if ocr_detail.get("is_emergency_text"):
                        matched_decision = self._evaluate_with_cooldown(
                            "EMERGENCY",
                            {
                                "is_emergency": True,
                                "plate_text": None,
                                "confidence": max(
                                    float(detections[det_idx]["confidence"]),
                                    float(ocr_detail.get("confidence", 0.0)),
                                ),
                            },
                            cooldown_seconds,
                        )
                        break

                    plate_text = ocr_detail.get("plate_text")
                    if plate_text is not None:
                        matched_decision = self._evaluate_with_cooldown(
                            plate_text,
                            {
                                "is_emergency": False,
                                "plate_text": plate_text,
                                "confidence": float(ocr_detail.get("confidence", 0.0)),
                            },
                            cooldown_seconds,
                        )
                        break

                stage3_ms = (time.perf_counter() - t3_start) * 1000.0
                total_ms = (time.perf_counter() - t_total_start) * 1000.0

                if matched_decision is not None:
                    status_label = (
                        "GATE OPEN"
                        if matched_decision["action"] == "OPEN"
                        else "ACCESS DENIED"
                    )
                    stage_msg = (
                        f"Stage 3: Plate '{matched_decision['plate']}' -> "
                        f"{matched_decision['action']} ({matched_decision['reason']})"
                    )
                    updated_at = now
                else:
                    matched_decision = prev_decision if holding_recent else None
                    status_label = prev_status if holding_recent else "SCANNING..."
                    stage_msg = "Stage 3: Plate localized — awaiting clearer OCR read..."
                    updated_at = prev_updated if holding_recent else now

                with self._state_lock:
                    self._state.update(
                        {
                            "detections": detections,
                            "plate_bboxes": plate_bboxes,
                            "decision": matched_decision,
                            "status_label": status_label,
                            "stage_status": stage_msg,
                            "stage_path": "two_stage_lpr",
                            "emergency_details": em_details,
                            "plate_crop": chosen_crop,
                            "preprocessed_plate": ocr_detail.get("preprocessed_image"),
                            "raw_ocr_tokens": ocr_detail.get("raw_tokens", []),
                            "ocr_pass_used": ocr_detail.get("pass_used"),
                            "timings_ms": {
                                "stage1_vehicle_ms": stage1_ms,
                                "stage2_plate_ms": stage2_ms,
                                "stage3_ocr_ms": stage3_ms,
                                "total_ms": total_ms,
                            },
                            "updated_at": updated_at,
                        }
                    )
                return

            # Throttled frame: keep live bounding boxes updated while preserving OCR artifacts
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            with self._state_lock:
                self._state.update(
                    {
                        "detections": detections,
                        "plate_bboxes": plate_bboxes,
                        "decision": prev_decision if holding_recent else None,
                        "status_label": prev_status if holding_recent else "SCANNING...",
                        "stage_status": "Stage 2: Tracking vehicle & plate (OCR throttled)",
                        "stage_path": "two_stage_lpr",
                        "emergency_details": em_details,
                        "plate_crop": plate_crops[0][1] if plate_crops else prev_plate_crop,
                        "preprocessed_plate": prev_preproc,
                        "raw_ocr_tokens": prev_tokens,
                        "ocr_pass_used": prev_pass,
                        "timings_ms": {
                            "stage1_vehicle_ms": stage1_ms,
                            "stage2_plate_ms": stage2_ms,
                            "stage3_ocr_ms": 0.0,
                            "total_ms": total_ms,
                        },
                        "updated_at": prev_updated if holding_recent else now,
                    }
                )
            return

        # Case C: No full vehicle detected -> Close-Up Plate Fallback via Stage 2 detector
        if enable_closeup and hasattr(self.pipeline.detector, "detect_plate_in_frame"):
            self._set_stage("Stage 2 (Close-Up): Scanning frame for license plate...")
            t2_start = time.perf_counter()
            direct_bbox, _ = self.pipeline.detector.detect_plate_in_frame(frame)
            stage2_ms = (time.perf_counter() - t2_start) * 1000.0

            if direct_bbox is not None:
                plate_crop = self.pipeline.detector.crop_region(frame, direct_bbox)
                run_ocr = (
                    self._inference_count == 1
                    or (self._inference_count % ocr_interval) == 0
                    or not holding_recent
                )
                if run_ocr:
                    self._set_stage("Stage 3 (Close-Up): Running Arabic OCR...")
                    t3_start = time.perf_counter()
                    ocr_detail = self._run_ocr_detailed(plate_crop)
                    stage3_ms = (time.perf_counter() - t3_start) * 1000.0
                    total_ms = (time.perf_counter() - t_total_start) * 1000.0

                    if ocr_detail.get("is_emergency_text"):
                        decision = self._evaluate_with_cooldown(
                            "EMERGENCY",
                            {
                                "is_emergency": True,
                                "plate_text": None,
                                "confidence": float(ocr_detail.get("confidence", 0.0)),
                            },
                            cooldown_seconds,
                        )
                        status_label = "GATE OPEN"
                        stage_msg = "Close-Up OCR: Emergency marking detected -> OPEN"
                        updated_at = now
                    else:
                        plate_text = ocr_detail.get("plate_text")
                        if plate_text is not None:
                            decision = self._evaluate_with_cooldown(
                                plate_text,
                                {
                                    "is_emergency": False,
                                    "plate_text": plate_text,
                                    "confidence": float(ocr_detail.get("confidence", 0.0)),
                                },
                                cooldown_seconds,
                            )
                            status_label = (
                                "GATE OPEN" if decision["action"] == "OPEN" else "ACCESS DENIED"
                            )
                            stage_msg = (
                                f"Close-Up LPR: Plate '{decision['plate']}' -> "
                                f"{decision['action']} ({decision['reason']})"
                            )
                            updated_at = now
                        else:
                            decision = prev_decision if holding_recent else None
                            status_label = prev_status if holding_recent else "SCANNING..."
                            stage_msg = "Close-Up LPR: Plate detected — awaiting clearer OCR read..."
                            updated_at = prev_updated if holding_recent else now

                    with self._state_lock:
                        self._state.update(
                            {
                                "detections": [],
                                "plate_bboxes": [direct_bbox],
                                "decision": decision,
                                "status_label": status_label,
                                "stage_status": stage_msg,
                                "stage_path": "direct_plate_fallback",
                                "emergency_details": None,
                                "plate_crop": plate_crop,
                                "preprocessed_plate": ocr_detail.get("preprocessed_image"),
                                "raw_ocr_tokens": ocr_detail.get("raw_tokens", []),
                                "ocr_pass_used": ocr_detail.get("pass_used"),
                                "timings_ms": {
                                    "stage1_vehicle_ms": stage1_ms,
                                    "stage2_plate_ms": stage2_ms,
                                    "stage3_ocr_ms": stage3_ms,
                                    "total_ms": total_ms,
                                },
                                "updated_at": updated_at,
                            }
                        )
                    return

                total_ms = (time.perf_counter() - t_total_start) * 1000.0
                with self._state_lock:
                    self._state.update(
                        {
                            "detections": [],
                            "plate_bboxes": [direct_bbox],
                            "decision": prev_decision if holding_recent else None,
                            "status_label": prev_status if holding_recent else "SCANNING...",
                            "stage_status": "Close-Up LPR: Tracking plate (OCR throttled)",
                            "stage_path": "direct_plate_fallback",
                            "emergency_details": None,
                            "plate_crop": plate_crop,
                            "preprocessed_plate": prev_preproc,
                            "raw_ocr_tokens": prev_tokens,
                            "ocr_pass_used": prev_pass,
                            "timings_ms": {
                                "stage1_vehicle_ms": stage1_ms,
                                "stage2_plate_ms": stage2_ms,
                                "stage3_ocr_ms": 0.0,
                                "total_ms": total_ms,
                            },
                            "updated_at": prev_updated if holding_recent else now,
                        }
                    )
                return

        # Case D: Idle / No Vehicle or Plate in View
        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        with self._state_lock:
            self._state.update(
                {
                    "detections": [],
                    "plate_bboxes": [],
                    "decision": prev_decision if holding_recent else None,
                    "status_label": prev_status if holding_recent else "SCANNING...",
                    "stage_status": "Stage 1: Monitoring feed — no vehicle or plate in view",
                    "stage_path": "no_detection",
                    "emergency_details": None,
                    "plate_crop": prev_plate_crop if holding_recent else None,
                    "preprocessed_plate": prev_preproc if holding_recent else None,
                    "raw_ocr_tokens": prev_tokens if holding_recent else [],
                    "ocr_pass_used": prev_pass if holding_recent else None,
                    "timings_ms": {
                        "stage1_vehicle_ms": stage1_ms,
                        "stage2_plate_ms": stage2_ms,
                        "stage3_ocr_ms": 0.0,
                        "total_ms": total_ms,
                    },
                    "updated_at": prev_updated if holding_recent else now,
                }
            )

    def _inference_loop(self) -> None:
        """Process the newest available frame in background without blocking camera FPS."""
        while not self._stop_event.is_set():
            if not self._frame_ready.wait(timeout=0.1):
                continue

            with self._frame_lock:
                frame = (
                    self._latest_raw_frame.copy()
                    if self._latest_raw_frame is not None
                    else None
                )
                self._frame_ready.clear()

            if frame is None:
                continue

            try:
                self._analyze_live_frame(frame)
            except Exception as exc:
                logger.exception("Dashboard live inference error")
                with self._state_lock:
                    self._state["stage_status"] = f"Inference error: {exc}"

    def get_snapshot(self) -> dict[str, Any]:
        """Return latest HUD-annotated frame and full detection telemetry for UI rendering."""
        with self._frame_lock:
            raw_frame = (
                self._latest_raw_frame.copy()
                if self._latest_raw_frame is not None
                else None
            )
            fps = float(self._fps)

        with self._state_lock:
            state_copy = dict(self._state)
            state_copy["detections"] = list(self._state["detections"])
            state_copy["plate_bboxes"] = list(self._state["plate_bboxes"])
            state_copy["timings_ms"] = dict(self._state["timings_ms"])
            error = self._error

        annotated_frame: np.ndarray | None = None
        if raw_frame is not None:
            hud_state = MonitorState(
                detections=state_copy["detections"],
                plate_bboxes=state_copy["plate_bboxes"],
                decision=state_copy["decision"],
                status_label=state_copy["status_label"],
                updated_at=float(state_copy["updated_at"]),
            )
            annotated_frame = self._hud_helper.render_hud(raw_frame, hud_state, fps=fps)
            with self._frame_lock:
                self._last_annotated_frame = annotated_frame

        return {
            "annotated_frame": annotated_frame,
            "raw_frame": raw_frame,
            "fps": fps,
            "inference_count": self._inference_count,
            "is_running": self.is_running,
            "error": error,
            "source": self.source,
            **state_copy,
        }

    def save_current_snapshot(self) -> Path | None:
        """Save the latest annotated HUD frame into logs/snapshots/."""
        with self._frame_lock:
            target = (
                self._last_annotated_frame
                if self._last_annotated_frame is not None
                else self._latest_raw_frame
            )
            frame_copy = target.copy() if target is not None else None

        if frame_copy is None:
            return None
        return self._hud_helper.save_snapshot(frame_copy)

    def stop(self) -> None:
        """Signal threads to stop, release camera capture, and wait for clean shutdown."""
        self._stop_event.set()
        self._frame_ready.set()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.5)
        if self._inference_thread is not None and self._inference_thread.is_alive():
            self._inference_thread.join(timeout=2.5)
