"""Tests for Egyptian plate normalization, header filtering, fuzzy matching, and OCR."""

from __future__ import annotations

import numpy as np
import pytest

from src.perception.ocr_reader import EgyptianPlateReader
from src.perception.plate_utils import (
    detect_emergency_keyword,
    fuzzy_match_plate,
    is_header_token,
    is_valid_egyptian_plate,
    levenshtein_distance,
    normalize_plate_text,
)


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("أ ب ج 123", "ا ب ج ١٢٣"),
        ("مصر أ ب ج 123", "ا ب ج ١٢٣"),
        ("ملاكي س م ر 4567", "س م ر ٤٥٦٧"),
        ("ح ب ى 789", "ح ب ي ٧٨٩"),
        ("ح ب ی ۷۸۹", "ح ب ي ٧٨٩"),
        ("ة ك ک 102", "ه ك ك ١٠٢"),
        ("سـمـر 4567", "س م ر ٤٥٦٧"),
        ("EGYPT مصر ق ص ط 841", "ق ص ط ٨٤١"),
    ],
)
def test_normalize_plate_text_variants(raw_text: str, expected: str) -> None:
    assert normalize_plate_text(raw_text) == expected


def test_header_detection_and_validation() -> None:
    assert is_header_token("مصر") is True
    assert is_header_token("ملاكي") is True
    assert is_header_token("ا ب ج") is False
    assert is_valid_egyptian_plate("ا ب ج ١٢٣") is True
    assert is_valid_egyptian_plate("١٢٣") is False


def test_levenshtein_and_fuzzy_match() -> None:
    assert levenshtein_distance("ابج١٢٣", "ابج١٢٣") == 0
    assert levenshtein_distance("ابج١٢٣", "ابد١٢٣") == 1
    matched, dist = fuzzy_match_plate("ا ب د ١٢٣", ["ا ب ج ١٢٣", "س م ر ٤٥٦٧"], max_distance=1)
    assert matched == "ا ب ج ١٢٣"
    assert dist == 1
    none_hit, none_dist = fuzzy_match_plate("ق ص ط ٩٩٩", ["ا ب ج ١٢٣"], max_distance=1)
    assert none_hit is None
    assert none_dist == -1


class _StubEasyOCRReader:
    """Mock EasyOCR reader returning configurable outputs per readtext call."""

    def __init__(self, responses: list[list[tuple]]) -> None:
        self._responses = list(responses)

    def readtext(self, image: np.ndarray, detail: int = 1):
        if self._responses:
            return self._responses.pop(0)
        return []


def _make_reader_without_init(responses: list[list[tuple]], min_conf: float = 0.4) -> EgyptianPlateReader:
    reader = object.__new__(EgyptianPlateReader)
    reader.languages = ["ar"]
    reader.min_confidence = min_conf
    reader.use_adaptive_threshold = False
    reader.use_gpu = False
    reader.device = "cpu"
    reader.reader = _StubEasyOCRReader(responses)
    return reader


def test_preprocess_upscales_small_crop_and_thresholds() -> None:
    reader = _make_reader_without_init([])
    small_bgr = np.full((30, 100, 3), 200, dtype=np.uint8)
    enhanced = reader.preprocess_plate(small_bgr, apply_threshold=False)
    assert enhanced.shape == (128, 352)  # 96x320 + 16px white border on all 4 sides
    assert enhanced.ndim == 2

    thresh = reader.preprocess_plate(small_bgr, apply_threshold=True)
    assert thresh.shape == (128, 352)
    assert set(np.unique(thresh)).issubset({0, 255})

    otsu = reader.preprocess_plate(small_bgr, mode="otsu_unsharp")
    assert otsu.shape == (128, 352)
    assert set(np.unique(otsu)).issubset({0, 255})


def test_ocr_filters_egypt_header_and_orders_rtl_letters_ltr_digits() -> None:
    # Simulated plate image height 100 -> top strip < 28, body >= 28
    # Letters on right (x=220..260), digits on left (x=40..90), plus 'مصر' header at top
    raw_entries = [
        ([[150, 5], [220, 5], [220, 22], [150, 22]], "مصر", 0.95),
        ([[200, 45], [260, 45], [260, 85], [200, 85]], "أ ب ج", 0.91),
        ([[40, 45], [120, 45], [120, 85], [40, 85]], "123", 0.93),
        ([[10, 80], [20, 80], [20, 90], [10, 90]], "noise", 0.15),
    ]
    reader = _make_reader_without_init([raw_entries])
    plate_img = np.full((100, 300, 3), 240, dtype=np.uint8)
    detail = reader.read_plate_detailed(plate_img)
    assert detail["plate_text"] == "ا ب ج ١٢٣"
    assert detail["confidence"] > 0.9
    assert detail["pass_used"] == "clahe"


def test_ocr_adaptive_threshold_fallback_triggers_when_pass1_empty() -> None:
    pass1 = []
    pass2 = [
        ([[180, 45], [250, 45], [250, 85], [180, 85]], "س م ر", 0.85),
        ([[40, 45], [130, 45], [130, 85], [40, 85]], "4567", 0.88),
    ]
    reader = _make_reader_without_init([pass1, pass2])
    plate_img = np.full((100, 300, 3), 240, dtype=np.uint8)
    plate_text, conf = reader.read_plate(plate_img)
    assert plate_text == "س م ر ٤٥٦٧"
    assert conf > 0.8


def test_ocr_otsu_unsharp_fallback_triggers_when_pass1_and_pass2_fail() -> None:
    pass1 = []
    pass2 = []
    pass3 = [
        ([[190, 45], [260, 45], [260, 85], [190, 85]], "ع م ا", 0.86),
        ([[40, 45], [130, 45], [130, 85], [40, 85]], "7467", 0.89),
    ]
    reader = _make_reader_without_init([pass1, pass2, pass3])
    plate_img = np.full((60, 200, 3), 240, dtype=np.uint8)
    detail = reader.read_plate_detailed(plate_img)
    assert detail["plate_text"] == "ع م ا ٧٤٦٧"
    assert detail["pass_used"] == "otsu_unsharp_fallback"
    assert detail["is_emergency_text"] is False


@pytest.mark.parametrize(
    "emergency_text",
    ["اسعاف", "إسعاف", "شرطة", "مطافي", "AMBULANCE", "POLICE"],
)
def test_ocr_detects_emergency_keywords_and_flags_emergency(emergency_text: str) -> None:
    assert detect_emergency_keyword(emergency_text) is not None
    raw_entries = [([[40, 20], [200, 20], [200, 70], [40, 70]], emergency_text, 0.90)]
    reader = _make_reader_without_init([raw_entries])
    plate_img = np.full((100, 300, 3), 240, dtype=np.uint8)
    detail = reader.read_plate_detailed(plate_img)
    assert detail["is_emergency_text"] is True
    assert detail["emergency_keyword"] is not None
