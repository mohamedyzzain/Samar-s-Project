"""SafeGate AI Streamlit Admin Dashboard, Live Camera Monitor & AI Explainability Console."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core import GateController
from src.database import GateRepository
from src.perception import PerceptionPipeline, VehicleDetector, normalize_plate_text
from src.ui.camera_session import DashboardCameraSession, probe_available_webcams
from src.ui.live_monitor import LiveGateMonitor, MonitorState

RESULTS_CURVE_PATH = PROJECT_ROOT / "docs" / "results.png"
BENCHMARK_JSON_PATH = PROJECT_ROOT / "docs" / "benchmark_results.json"

st.set_page_config(
    page_title="SafeGate AI — Smart Gate Control",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .decision-card {
        padding: 1.0rem 1.2rem;
        border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.12);
        margin-bottom: 0.85rem;
    }
    .decision-open {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.20), rgba(6, 78, 59, 0.35));
        border-left: 6px solid #10b981;
    }
    .decision-deny {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.20), rgba(127, 29, 29, 0.35));
        border-left: 6px solid #ef4444;
    }
    .decision-scan {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.18), rgba(120, 53, 15, 0.30));
        border-left: 6px solid #f59e0b;
    }
    .arabic-plate-box {
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        direction: rtl;
        text-align: center;
        padding: 0.6rem 1rem;
        border-radius: 8px;
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.35);
        margin: 0.45rem 0;
    }
    .stage-banner {
        padding: 0.55rem 0.9rem;
        border-radius: 8px;
        background: rgba(30, 41, 59, 0.80);
        border: 1px solid rgba(56, 189, 248, 0.35);
        font-size: 0.92rem;
        margin-bottom: 0.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading YOLOv8 + EasyOCR AI Models...")
def get_cached_pipeline(plate_conf: float = 0.45) -> PerceptionPipeline:
    """Load and cache PerceptionPipeline once per Streamlit server process."""
    detector = VehicleDetector(plate_conf_threshold=plate_conf)
    return PerceptionPipeline(detector=detector)


@st.cache_resource
def get_repository() -> GateRepository:
    """Create a thread-safe GateRepository singleton backed by real SQLite data."""
    return GateRepository()


def _decode_uploaded_image(uploaded_file) -> np.ndarray | None:
    """Decode uploaded image bytes into an OpenCV BGR array."""
    file_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale image to RGB for Streamlit display."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _stop_active_camera() -> None:
    """Stop and clear any active DashboardCameraSession stored in session_state."""
    session: DashboardCameraSession | None = st.session_state.get("camera_session")
    if session is not None:
        session.stop()
        st.session_state["camera_session"] = None


def _render_detection_details(
    *,
    decision: dict[str, Any] | None,
    status_label: str,
    stage_path: str,
    timings: dict[str, float],
    detections: list[dict[str, Any]],
    emergency_details: dict[str, Any] | None,
    plate_crop: np.ndarray | None,
    preprocessed_plate: np.ndarray | None,
    raw_ocr_tokens: list[dict[str, Any]],
    ocr_pass_used: str | None,
    fps: float | None = None,
) -> None:
    """Render decision card, Arabic plate box, latency metrics, and explainability artifacts."""
    action = decision["action"] if decision is not None else None
    card_cls = (
        "decision-open"
        if action == "OPEN"
        else ("decision-deny" if status_label == "ACCESS DENIED" else "decision-scan")
    )
    reason_text = decision["reason"] if decision is not None else "Scanning gate view..."
    st.markdown(
        f"""
        <div class="decision-card {card_cls}">
            <h3 style="margin:0;">{status_label}</h3>
            <p style="margin:0.35rem 0 0 0;"><strong>Reason:</strong> {reason_text}</p>
            <p style="margin:0.2rem 0 0 0;"><strong>Pipeline Path:</strong> <code>{stage_path}</code></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    plate_display = (decision["plate"] if decision is not None and decision["plate"] else "—")
    st.markdown(
        f'<div class="arabic-plate-box">{plate_display}</div>',
        unsafe_allow_html=True,
    )

    if fps is not None:
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Camera FPS", f"{fps:.1f}")
        t2.metric("Stage 1 (YOLO)", f"{timings.get('stage1_vehicle_ms', 0.0):.0f} ms")
        t3.metric("Stage 2 (Plate)", f"{timings.get('stage2_plate_ms', 0.0):.0f} ms")
        t4.metric("Stage 3 (OCR)", f"{timings.get('stage3_ocr_ms', 0.0):.0f} ms")
    else:
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Stage 1 (YOLO)", f"{timings.get('stage1_vehicle_ms', 0.0):.0f} ms")
        t2.metric("Stage 2 (Plate)", f"{timings.get('stage2_plate_ms', 0.0):.0f} ms")
        t3.metric("Stage 3 (OCR)", f"{timings.get('stage3_ocr_ms', 0.0):.0f} ms")
        t4.metric("Total", f"{timings.get('total_ms', 0.0):.0f} ms")

    st.markdown("**Live Detection Process**")
    p1, p2 = st.columns(2)
    with p1:
        st.caption("Stage 2: Localized Plate Crop")
        if plate_crop is not None:
            st.image(_bgr_to_rgb(plate_crop), width="stretch")
        else:
            st.caption("Waiting for vehicle/plate crop...")
    with p2:
        st.caption(f"Stage 3: Preprocessed ({ocr_pass_used or 'pending'})")
        if preprocessed_plate is not None:
            st.image(_bgr_to_rgb(preprocessed_plate), width="stretch")
        else:
            st.caption("Waiting for OCR pass...")

    with st.expander("Stage-by-Stage AI Telemetry & OCR Tokens", expanded=False):
        st.markdown("**Stage 1: Vehicle Detections**")
        if detections:
            st.json(detections)
        else:
            st.caption("No full COCO vehicle detected in current frame.")
        if emergency_details:
            st.markdown("**HSV Roof Lightbar & Emergency Heuristic**")
            st.json(emergency_details)
        st.markdown("**Stage 3: Raw EasyOCR Tokens**")
        if raw_ocr_tokens:
            st.dataframe(pd.DataFrame(raw_ocr_tokens), width="stretch", hide_index=True)
        else:
            st.caption("No OCR tokens emitted yet.")


def _render_live_camera_panel(
    repo: GateRepository,
    *,
    max_fuzzy: int,
    plate_conf: float,
    ocr_interval: int,
    cooldown_seconds: float,
    enable_closeup: bool,
) -> None:
    """Render live camera source selection, controls, and streaming detection UI."""
    if "detected_webcams" not in st.session_state:
        st.session_state["detected_webcams"] = probe_available_webcams()

    src_col1, src_col2, src_col3 = st.columns([1.4, 2.2, 1.0])
    with src_col1:
        source_kind = st.radio(
            "Camera Source Type",
            ["Local Webcam", "IP / RTSP Stream URL"],
            horizontal=True,
        )

    selected_source: int | str
    with src_col2:
        if source_kind == "Local Webcam":
            cams: list[int] = st.session_state.get("detected_webcams", [])
            if cams:
                options = [f"Webcam #{idx}" for idx in cams]
                chosen_cam = st.selectbox("Detected Local Cameras", options)
                selected_source = int(chosen_cam.split("#")[-1])
            else:
                selected_source = int(
                    st.number_input(
                        "Webcam Device Index",
                        min_value=0,
                        max_value=10,
                        value=0,
                        step=1,
                    )
                )
        else:
            selected_source = st.text_input(
                "Stream URL (Android IP Webcam / RTSP)",
                value="http://192.168.1.15:8080/video",
                placeholder="http://192.168.x.x:8080/video or rtsp://...",
            )

    with src_col3:
        st.write("")
        if source_kind == "Local Webcam" and st.button("🔄 Scan Cameras", width="stretch"):
            st.session_state["detected_webcams"] = probe_available_webcams()
            st.rerun()

    btn_col1, btn_col2, btn_col3, _ = st.columns([1.2, 1.2, 1.2, 2.4])
    active_session: DashboardCameraSession | None = st.session_state.get("camera_session")
    running_now = active_session is not None and active_session.is_running

    with btn_col1:
        if st.button("▶️ Start Live Camera", type="primary", width="stretch", disabled=running_now):
            _stop_active_camera()
            pipeline = get_cached_pipeline(plate_conf=plate_conf)
            pipeline.detector.plate_conf_threshold = float(plate_conf)
            new_session = DashboardCameraSession(
                source=selected_source,
                pipeline=pipeline,
                repository=repo,
                ocr_interval=ocr_interval,
                cooldown_seconds=cooldown_seconds,
                max_fuzzy_distance=max_fuzzy,
                plate_conf_threshold=plate_conf,
                enable_closeup_fallback=enable_closeup,
            )
            new_session.start()
            st.session_state["camera_session"] = new_session
            st.rerun()

    with btn_col2:
        if st.button("⏹️ Stop Camera", width="stretch", disabled=not running_now):
            _stop_active_camera()
            st.rerun()

    with btn_col3:
        if st.button("📸 Save Snapshot", width="stretch", disabled=not running_now):
            if active_session is not None:
                saved = active_session.save_current_snapshot()
                if saved is not None:
                    st.success(f"Saved: {saved.name}")

    active_session = st.session_state.get("camera_session")
    if active_session is not None:
        active_session.update_policy(
            max_fuzzy_distance=max_fuzzy,
            plate_conf_threshold=plate_conf,
            ocr_interval=ocr_interval,
            cooldown_seconds=cooldown_seconds,
            enable_closeup_fallback=enable_closeup,
        )

    if active_session is None:
        st.info(
            "Choose a webcam or IP/RTSP stream above and click **Start Live Camera** "
            "to view the real-time feed and multi-stage detection pipeline."
        )
        return

    @st.fragment(run_every=0.25)
    def _live_stream_fragment() -> None:
        session: DashboardCameraSession | None = st.session_state.get("camera_session")
        if session is None:
            return

        snap = session.get_snapshot()
        if snap["error"]:
            st.error(snap["error"])
            return

        st.markdown(
            f'<div class="stage-banner">⚡ <strong>Detection Pipeline:</strong> '
            f'{snap["stage_status"]} &nbsp;|&nbsp; <strong>Cycle #{snap["inference_count"]}</strong></div>',
            unsafe_allow_html=True,
        )

        col_cam, col_proc = st.columns([3, 2])
        with col_cam:
            if snap["annotated_frame"] is not None:
                st.image(
                    _bgr_to_rgb(snap["annotated_frame"]),
                    caption=f"Live Gate Camera ({snap['source']}) — Real-Time Annotated HUD",
                    width="stretch",
                )
            else:
                st.info("Waiting for first frame from camera...")

        with col_proc:
            _render_detection_details(
                decision=snap["decision"],
                status_label=snap["status_label"],
                stage_path=snap["stage_path"],
                timings=snap["timings_ms"],
                detections=snap["detections"],
                emergency_details=snap["emergency_details"],
                plate_crop=snap["plate_crop"],
                preprocessed_plate=snap["preprocessed_plate"],
                raw_ocr_tokens=snap["raw_ocr_tokens"],
                ocr_pass_used=snap["ocr_pass_used"],
                fps=snap["fps"],
            )

        recent_live = repo.get_detailed_logs(limit=5)
        st.markdown("**Live Database Log Stream (Latest 5 Real Events)**")
        if recent_live:
            st.dataframe(
                pd.DataFrame(recent_live)[
                    ["id", "timestamp", "plate_number", "action", "status", "strategy", "confidence"]
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No gate events logged yet — present a vehicle or license plate to the camera.")

    _live_stream_fragment()


def main() -> None:
    repo = get_repository()

    # ── Sidebar Controls & System Telemetry ─────────────────────────────
    with st.sidebar:
        st.title("🛡️ SafeGate AI")
        st.caption("Autonomous Smart Gate & Egyptian LPR Control Console")
        st.divider()

        device_label = (
            f"CUDA ({torch.cuda.get_device_name(0)})"
            if torch.cuda.is_available()
            else "CPU Fallback"
        )
        st.markdown("**Runtime Environment**")
        st.info(
            f"Compute: `{device_label}`\n\n"
            f"Stage 1: `yolov8n.pt`\n\n"
            f"Stage 2: `egyptian_plate_yolov8n.pt`\n\n"
            f"Database: `data/safegate.db`"
        )

        st.subheader("Detection & Matching Policy")
        fuzzy_enabled = st.toggle(
            "Fuzzy OCR Matching (Edit Dist ≤ 1)",
            value=False,
            help="Allow 1-character Levenshtein tolerance for slightly smudged plates.",
        )
        max_fuzzy = 1 if fuzzy_enabled else 0
        plate_conf = st.slider(
            "Plate Detector Confidence",
            min_value=0.20,
            max_value=0.85,
            value=0.45,
            step=0.05,
        )

        st.subheader("Live Camera Tuning")
        ocr_interval = st.slider(
            "OCR Every N Cycles",
            min_value=1,
            max_value=20,
            value=8,
            step=1,
            help="Vehicle & plate tracking runs every frame; heavy OCR runs periodically.",
        )
        cooldown_seconds = st.slider(
            "DB Log Cooldown (seconds)",
            min_value=1.0,
            max_value=15.0,
            value=5.0,
            step=0.5,
        )
        enable_closeup = st.checkbox(
            "Enable Close-Up Plate Detection",
            value=True,
            help="Run Stage 2 plate detector directly if a plate is held close to the webcam.",
        )

        st.divider()
        st.subheader("Manual Gate Override")
        operator_name = st.text_input("Operator ID", value="Gate Admin")
        override_note = st.text_input("Override Note", value="Security desk action")
        col_ov1, col_ov2 = st.columns(2)
        with col_ov1:
            if st.button("🟢 Force OPEN", width="stretch"):
                with GateController(repository=repo, max_fuzzy_distance=max_fuzzy) as ctrl:
                    ctrl.manual_override("OPEN", operator=operator_name, reason=override_note)
                st.success("Gate opened & audited.")
        with col_ov2:
            if st.button("🔴 Force DENY", width="stretch"):
                with GateController(repository=repo, max_fuzzy_distance=max_fuzzy) as ctrl:
                    ctrl.manual_override("DENY", operator=operator_name, reason=override_note)
                st.warning("Gate locked & audited.")

    # ── Header & Real-Time KPI Metrics ──────────────────────────────────
    st.title("SafeGate AI — Smart Compound Gate Operations")
    stats = repo.get_access_stats()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Gate Attempts", stats["total_attempts"])
    k2.metric("Authorization Rate", f"{stats['authorization_rate']:.1f}%")
    k3.metric("Emergency Bypasses", stats["emergency_count"])
    k4.metric(
        "Active Passes",
        f"{stats['active_residents']} Res / {stats['active_visitors']} Vis",
    )

    tab_inspect, tab_directory, tab_logs, tab_eval = st.tabs(
        [
            "📷 Live Camera & AI Inspector",
            "🪪 Residents & Visitors",
            "📊 Access Logs & Analytics",
            "🧠 Model Evaluation & Architecture",
        ]
    )

    # ── TAB 1: Live Webcam / IP Stream & Image Upload Inspector ─────────
    with tab_inspect:
        st.subheader("Real-Time Vehicle, Emergency & Egyptian Plate Detection")
        input_mode = st.radio(
            "Select Input Mode",
            ["📹 Live Webcam / IP Camera", "🖼️ Upload Vehicle / Plate Image"],
            horizontal=True,
        )

        if input_mode == "📹 Live Webcam / IP Camera":
            _render_live_camera_panel(
                repo,
                max_fuzzy=max_fuzzy,
                plate_conf=plate_conf,
                ocr_interval=ocr_interval,
                cooldown_seconds=cooldown_seconds,
                enable_closeup=enable_closeup,
            )
        else:
            _stop_active_camera()
            uploaded = st.file_uploader(
                "Upload a real vehicle or license plate photo",
                type=["jpg", "jpeg", "png", "bmp"],
            )
            if uploaded is not None:
                frame = _decode_uploaded_image(uploaded)
                if frame is not None:
                    run_col, _ = st.columns([1, 3])
                    with run_col:
                        run_now = st.button(
                            "🚀 Run SafeGate AI Pipeline",
                            type="primary",
                            width="stretch",
                        )

                    if run_now or st.session_state.get("last_uploaded_name") != uploaded.name:
                        pipeline = get_cached_pipeline(plate_conf=plate_conf)
                        pipeline.detector.plate_conf_threshold = float(plate_conf)
                        with GateController(
                            repository=repo,
                            pipeline=pipeline,
                            max_fuzzy_distance=max_fuzzy,
                        ) as ctrl:
                            detailed = pipeline.analyze_frame_detailed(frame)
                            decision = ctrl.evaluate_perception(detailed["perception"])

                            status_label = (
                                "GATE OPEN" if decision["action"] == "OPEN" else "ACCESS DENIED"
                            )
                            if decision["plate"] is None and not detailed["perception"]["is_emergency"]:
                                status_label = "SCANNING..."

                            monitor = LiveGateMonitor(controller=ctrl, async_inference=False)
                            state = MonitorState(
                                detections=detailed["detections"],
                                plate_bboxes=detailed["plate_bboxes"],
                                decision=decision,
                                status_label=status_label,
                            )
                            annotated = monitor.render_hud(frame, state, fps=0.0)

                        st.session_state["last_uploaded_name"] = uploaded.name
                        st.session_state["last_detailed"] = detailed
                        st.session_state["last_decision"] = decision
                        st.session_state["last_annotated"] = annotated
                        st.session_state["last_status"] = status_label

                    detailed = st.session_state.get("last_detailed")
                    decision = st.session_state.get("last_decision")
                    annotated = st.session_state.get("last_annotated")
                    status_label = st.session_state.get("last_status", "SCANNING...")

                    if detailed is not None and decision is not None and annotated is not None:
                        c_left, c_right = st.columns([3, 2])
                        with c_left:
                            st.image(
                                _bgr_to_rgb(annotated),
                                caption=f"Annotated Gate HUD — {uploaded.name}",
                                width="stretch",
                            )
                        with c_right:
                            _render_detection_details(
                                decision=decision,
                                status_label=status_label,
                                stage_path=detailed["stage_path"],
                                timings=detailed["timings_ms"],
                                detections=detailed["detections"],
                                emergency_details=detailed["emergency_details"],
                                plate_crop=detailed["plate_crop"],
                                preprocessed_plate=detailed["preprocessed_plate"],
                                raw_ocr_tokens=detailed["raw_ocr_tokens"],
                                ocr_pass_used=detailed["ocr_pass_used"],
                            )

    # ── TAB 2: Residents & Temporary Visitors CRUD ───────────────────────
    with tab_directory:
        col_res, col_vis = st.columns([3, 2])
        with col_res:
            st.subheader("Registered Compound Residents")
            search_q = st.text_input("Search by name, plate, or apartment", value="")
            residents = repo.list_residents(search=search_q)
            if residents:
                st.dataframe(
                    pd.DataFrame(residents)[
                        ["id", "name", "plate_number", "apartment_num", "vehicle_model", "phone", "is_active"]
                    ],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info(
                    "No residents registered yet. Add real resident vehicles below to authorize them at the gate."
                )

            st.markdown("**Onboard New Resident**")
            reg_mode = st.radio(
                "Registration Method",
                ["📸 Upload Car Photo (Auto OCR)", "✍️ Manual Entry"],
                horizontal=True,
                key="resident_reg_mode",
            )

            if reg_mode == "📸 Upload Car Photo (Auto OCR)":
                st.caption(
                    "Upload a photo of the car or license plate — OCR extracts the plate and vehicle "
                    "type and adds it directly to the database with no manual input."
                )
                reg_upload = st.file_uploader(
                    "Upload car photo to auto-add to Residents DB",
                    type=["jpg", "jpeg", "png", "bmp"],
                    key="resident_auto_upload",
                )
                if reg_upload is not None:
                    raw_bytes = reg_upload.getvalue()
                    file_sig = hashlib.sha256(raw_bytes).hexdigest()
                    if st.session_state.get("last_auto_reg_sig") != file_sig:
                        frame = cv2.imdecode(
                            np.frombuffer(raw_bytes, dtype=np.uint8),
                            cv2.IMREAD_COLOR,
                        )
                        if frame is None:
                            st.session_state["last_auto_reg_sig"] = file_sig
                            st.session_state["auto_reg_result"] = {
                                "status": "error",
                                "message": "Could not decode the uploaded image file.",
                            }
                        else:
                            pipeline = get_cached_pipeline(plate_conf=plate_conf)
                            pipeline.detector.plate_conf_threshold = float(plate_conf)
                            with st.spinner("Detecting car, cropping plate & extracting OCR..."):
                                detailed = pipeline.analyze_frame_detailed(frame)

                            perception = detailed["perception"]
                            detections = detailed["detections"]
                            vehicle_label = (
                                str(detections[0]["class_name"]).title()
                                if detections
                                else "Vehicle"
                            )
                            plate_text = perception.get("plate_text")
                            ocr_conf = float(perception.get("confidence", 0.0))

                            st.session_state["last_auto_reg_sig"] = file_sig
                            if perception.get("is_emergency"):
                                st.session_state["auto_reg_result"] = {
                                    "status": "emergency",
                                    "message": (
                                        "Emergency vehicle detected — automatically bypassed at gates "
                                        "and not added as a resident."
                                    ),
                                    "plate_crop": detailed.get("plate_crop"),
                                    "preprocessed_plate": detailed.get("preprocessed_plate"),
                                }
                            elif not plate_text:
                                st.session_state["auto_reg_result"] = {
                                    "status": "no_plate",
                                    "message": (
                                        "Could not read a valid Egyptian license plate from this photo. "
                                        "Try a clearer or closer photo."
                                    ),
                                    "plate_crop": detailed.get("plate_crop"),
                                    "preprocessed_plate": detailed.get("preprocessed_plate"),
                                    "raw_ocr_tokens": detailed.get("raw_ocr_tokens", []),
                                }
                            else:
                                db_res = repo.register_resident_from_ocr(
                                    plate_text,
                                    vehicle_model=vehicle_label,
                                    confidence=ocr_conf,
                                )
                                st.session_state["auto_reg_result"] = {
                                    **db_res,
                                    "vehicle_model": vehicle_label,
                                    "confidence": ocr_conf,
                                    "ocr_pass_used": detailed.get("ocr_pass_used"),
                                    "plate_crop": detailed.get("plate_crop"),
                                    "preprocessed_plate": detailed.get("preprocessed_plate"),
                                }
                                if db_res["status"] == "created":
                                    st.rerun()

                auto_res = st.session_state.get("auto_reg_result")
                if auto_res is not None:
                    res_status = auto_res.get("status")
                    if res_status == "created":
                        st.success(
                            f"Added to database directly: **{auto_res['name']}** | "
                            f"Plate: `{auto_res['plate_number']}` | "
                            f"Vehicle: `{auto_res['vehicle_model']}` | "
                            f"OCR Confidence: `{auto_res['confidence']:.1%}`"
                        )
                    elif res_status == "duplicate":
                        st.info(
                            f"Plate `{auto_res['plate_number']}` is already registered "
                            f"(**#{auto_res['resident_id']} — {auto_res['name']}**)."
                        )
                    elif res_status == "emergency":
                        st.warning(auto_res["message"])
                    else:
                        st.error(auto_res["message"])

                    prev_crop = auto_res.get("plate_crop")
                    prev_pre = auto_res.get("preprocessed_plate")
                    if prev_crop is not None or prev_pre is not None:
                        pc1, pc2 = st.columns(2)
                        with pc1:
                            if prev_crop is not None:
                                st.image(
                                    _bgr_to_rgb(prev_crop),
                                    caption="Localized Plate Crop",
                                    width="stretch",
                                )
                        with pc2:
                            if prev_pre is not None:
                                st.image(
                                    _bgr_to_rgb(prev_pre),
                                    caption=f"Preprocessed ({auto_res.get('ocr_pass_used') or 'OCR'})",
                                    width="stretch",
                                )
            else:
                with st.form("add_resident_form", clear_on_submit=True):
                    r1, r2 = st.columns(2)
                    new_name = r1.text_input("Full Name *")
                    new_apt = r2.text_input("Apartment / Villa # *", placeholder="e.g. D-22")
                    r3, r4 = st.columns(2)
                    raw_plate_in = r3.text_input("Egyptian Plate *", placeholder="e.g. أ ب ج 123")
                    new_model = r4.text_input("Vehicle Model", placeholder="e.g. Nissan Sunny")
                    new_phone = st.text_input("Phone", placeholder="010...")

                    norm_preview = normalize_plate_text(raw_plate_in)
                    if raw_plate_in.strip():
                        st.caption(f"Normalized DB Format Preview: `{norm_preview or 'Invalid plate'}`")

                    if st.form_submit_button("➕ Add Resident", width="stretch"):
                        try:
                            repo.add_resident(
                                name=new_name,
                                plate_number=raw_plate_in,
                                apartment_num=new_apt,
                                phone=new_phone,
                                vehicle_model=new_model,
                            )
                            st.success(f"Resident '{new_name}' registered with plate '{norm_preview}'.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not add resident: {exc}")

            if residents:
                st.markdown("**Manage Existing Resident**")
                res_map = {f"#{r['id']} — {r['name']} ({r['plate_number']})": r for r in residents}
                chosen_res_label = st.selectbox("Select Resident", list(res_map.keys()))
                chosen_res = res_map[chosen_res_label]
                m1, m2 = st.columns(2)
                with m1:
                    toggle_label = "Deactivate Pass" if chosen_res["is_active"] else "Activate Pass"
                    if st.button(toggle_label, width="stretch"):
                        repo.update_resident(chosen_res["id"], is_active=not chosen_res["is_active"])
                        st.rerun()
                with m2:
                    if st.button("🗑️ Delete Resident", width="stretch"):
                        repo.delete_resident(chosen_res["id"])
                        st.rerun()

        with col_vis:
            st.subheader("Temporary Visitor Passes")
            with st.form("add_visitor_form", clear_on_submit=True):
                v_name = st.text_input("Visitor Name *")
                v_plate = st.text_input("Visitor Plate *", placeholder="e.g. س د ه 445")
                v_apt = st.text_input("Host Apartment *", placeholder="e.g. B-12")
                v_hours = st.number_input("Valid Duration (hours)", min_value=1.0, max_value=168.0, value=12.0, step=1.0)
                if st.form_submit_button("🎟️ Issue Visitor Pass", width="stretch"):
                    try:
                        repo.add_visitor(v_name, v_plate, v_apt, valid_hours=float(v_hours))
                        st.success(f"Visitor pass issued for {normalize_plate_text(v_plate)}.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not issue visitor pass: {exc}")

            visitors = repo.list_visitors(include_expired=True)
            if visitors:
                st.dataframe(
                    pd.DataFrame(visitors)[
                        ["id", "visitor_name", "plate_number", "host_apartment", "valid_until", "is_currently_valid"]
                    ],
                    width="stretch",
                    hide_index=True,
                )
                active_visitors = [v for v in visitors if v["is_currently_valid"]]
                if active_visitors:
                    vis_map = {
                        f"#{v['id']} — {v['visitor_name']} ({v['plate_number']})": v["id"]
                        for v in active_visitors
                    }
                    rev_choice = st.selectbox("Revoke Active Pass", list(vis_map.keys()))
                    if st.button("Revoke Selected Pass", width="stretch"):
                        repo.revoke_visitor(vis_map[rev_choice])
                        st.rerun()
            else:
                st.info("No visitor passes recorded yet.")

    # ── TAB 3: Access Logs & Analytics ───────────────────────────────────
    with tab_logs:
        st.subheader("Gate Audit Trail & Performance Telemetry")
        f1, f2, f3 = st.columns([2, 2, 1])
        status_options = ["All"] + sorted(stats["status_counts"].keys())
        sel_status = f1.selectbox("Filter by Status", status_options)
        plate_filter = f2.text_input("Search Plate or Notes", value="")
        row_limit = f3.number_input("Max Rows", min_value=20, max_value=1000, value=200, step=20)

        detailed_logs = repo.get_detailed_logs(
            limit=int(row_limit),
            status_filter=sel_status,
            plate_search=plate_filter,
        )
        if detailed_logs:
            df_logs = pd.DataFrame(detailed_logs)
            st.dataframe(df_logs, width="stretch", hide_index=True)

            act_c1, act_c2, _ = st.columns([1.4, 1.4, 2.2])
            with act_c1:
                csv_bytes = df_logs.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "⬇️ Export Filtered Logs (CSV)",
                    data=csv_bytes,
                    file_name="safegate_access_logs.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with act_c2:
                confirm_clear = st.checkbox("Confirm log reset", value=False)
                if st.button("🗑️ Clear Access Logs", disabled=not confirm_clear, width="stretch"):
                    removed = repo.clear_access_logs()
                    st.success(f"Cleared {removed} log entries.")
                    st.rerun()

            ch1, ch2 = st.columns(2)
            with ch1:
                status_df = (
                    df_logs.groupby("status", as_index=False)
                    .size()
                    .rename(columns={"size": "count"})
                )
                fig_pie = px.pie(
                    status_df,
                    names="status",
                    values="count",
                    hole=0.45,
                    title="Access Outcomes Distribution",
                )
                st.plotly_chart(fig_pie, width="stretch")

            with ch2:
                lat_df = df_logs[(df_logs["strategy"] != "") & (df_logs["latency_ms"] > 0)]
                if not lat_df.empty:
                    avg_lat = lat_df.groupby("strategy", as_index=False)["latency_ms"].mean()
                    fig_bar = px.bar(
                        avg_lat,
                        x="strategy",
                        y="latency_ms",
                        title="Mean Decision Latency by Strategy (ms)",
                        text_auto=".2f",
                    )
                    st.plotly_chart(fig_bar, width="stretch")
                else:
                    st.info("Run live camera or image inspections to populate latency telemetry.")
        else:
            st.info("No real access logs recorded yet. Start the live camera or upload an image.")

    # ── TAB 4: Model Evaluation & Architecture ───────────────────────────
    with tab_eval:
        st.subheader("Custom YOLOv8n Egyptian Plate Detector — Training & Test Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test mAP@50", "99.50%")
        m2.metric("Test mAP@50-95", "88.97%")
        m3.metric("Precision / Recall", "100.0% / 98.94%")
        m4.metric("Mean / Median IoU", "0.9088 / 0.9226")

        if RESULTS_CURVE_PATH.is_file():
            st.image(
                str(RESULTS_CURVE_PATH),
                caption="YOLOv8n Fine-Tuning Curves (36 Epochs on Kaggle Tesla T4 — EALPR Dataset: 2,031 images)",
                width="stretch",
            )

        if BENCHMARK_JSON_PATH.is_file():
            st.subheader("Local Hardware Benchmark (`docs/benchmark_results.json`)")
            bench = json.loads(BENCHMARK_JSON_PATH.read_text(encoding="utf-8"))
            b_norm = bench.get("normalization_benchmark", {})
            b_lat = bench.get("latency_benchmark", {})
            bc1, bc2 = st.columns(2)
            with bc1:
                st.markdown("**Arabic Normalization Suite**")
                st.metric(
                    "Normalization Accuracy",
                    f"{b_norm.get('accuracy_pct', 0):.1f}%",
                    f"{b_norm.get('passed', 0)}/{b_norm.get('total', 0)} cases",
                )
            with bc2:
                st.markdown("**CPU/GPU Inference Latency Summary**")
                st.json(b_lat)

        st.subheader("Software Design Patterns")
        st.markdown(
            """
            - **Pipeline Pattern** (`src/perception/pipeline.py`): Stage 1 Vehicle & Emergency Detection → Stage 2 Custom Egyptian Plate Localization (`egyptian_plate_yolov8n.pt`) → Stage 3 OpenCV CLAHE/Adaptive Preprocessing + EasyOCR + Arabic Normalization.
            - **Strategy Pattern** (`src/core/access_strategy.py`): Dynamic dispatch across `EmergencyPriorityStrategy` (zero-latency bypass), `ResidentVerificationStrategy` (exact + bounded Levenshtein fuzzy matching), and `VisitorPassStrategy` (time-bounded host passes).
            - **Repository / DAO Pattern** (`src/database/repository.py`): Thread-safe SQLite persistence (`RLock` + WAL journaling) encapsulating `Residents`, `Visitors`, and `Access_Logs`.
            - **Threaded Producer-Consumer Capture** (`src/ui/camera_session.py`): Continuous webcam/IP capture decoupled from throttled AI inference with per-plate cooldown debouncing.
            """
        )


if __name__ == "__main__":
    main()
