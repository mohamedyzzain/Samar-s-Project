"""Real-time user interface and live stream monitoring layer for SafeGate AI."""

from .camera_session import DashboardCameraSession, open_video_capture, probe_available_webcams
from .live_monitor import (
    LiveGateMonitor,
    MonitorState,
    parse_video_source,
    shape_arabic_text,
)

__all__ = [
    "DashboardCameraSession",
    "LiveGateMonitor",
    "MonitorState",
    "open_video_capture",
    "parse_video_source",
    "probe_available_webcams",
    "shape_arabic_text",
]
