"""Computer vision perception layer for SafeGate AI."""

from .detector import VehicleDetection, VehicleDetector
from .ocr_reader import EgyptianPlateReader
from .pipeline import PerceptionPipeline, PerceptionResult
from .plate_utils import (
    clean_plate_text,
    compact_plate,
    detect_emergency_keyword,
    fuzzy_match_plate,
    is_header_token,
    is_valid_egyptian_plate,
    levenshtein_distance,
    normalize_plate_text,
)

__all__ = [
    "EgyptianPlateReader",
    "PerceptionPipeline",
    "PerceptionResult",
    "VehicleDetection",
    "VehicleDetector",
    "clean_plate_text",
    "compact_plate",
    "detect_emergency_keyword",
    "fuzzy_match_plate",
    "is_header_token",
    "is_valid_egyptian_plate",
    "levenshtein_distance",
    "normalize_plate_text",
]
