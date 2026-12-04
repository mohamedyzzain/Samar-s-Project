"""Pure-Python Egyptian license plate normalization, validation, and fuzzy matching."""

from __future__ import annotations

import re
from typing import Sequence

# Standardize Arabic character variants (alef forms, alef maksura, teh marbuta, Persian forms)
_ARABIC_LETTER_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ی": "ي",
        "ة": "ه",
        "ک": "ك",
    }
)

# Convert Western (0-9) and Eastern Persian numerals to Arabic-Indic numerals (٠-٩)
_DIGIT_TO_ARABIC_INDIC = str.maketrans(
    "0123456789۰۱۲۳۴۵۶۷۸۹",
    "٠١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩",
)

# Strip Arabic diacritics (tashkeel) and elongation (tatweel)
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u063a\u0641-\u064a]")
_ARABIC_INDIC_DIGIT_RE = re.compile(r"[\u0660-\u0669]")

# Known Egyptian plate top-banner / category words (already normalized)
EGYPTIAN_HEADER_WORDS: frozenset[str] = frozenset(
    {
        "مصر",
        "ملاكي",
        "الملاكي",
        "اجره",
        "نقل",
        "شرطه",
        "جمرك",
        "هيئه",
        "دبلوماسيه",
        "خاص",
        "سياحه",
        "تجاري",
        "مقطوره",
        "محافظه",
    }
)

# Normalized emergency vehicle markings in Arabic and English
EMERGENCY_ARABIC_KEYWORDS: frozenset[str] = frozenset(
    {
        "اسعاف",
        "شرطه",
        "مطافي",
        "مطافئ",
    }
)
EMERGENCY_LATIN_KEYWORDS: frozenset[str] = frozenset({"AMBULANCE", "POLICE"})


def clean_plate_text(raw_text: str) -> str:
    """Strip diacritics and standardize Arabic letters and Arabic-Indic digits."""
    if not raw_text:
        return ""
    cleaned = _DIACRITICS_RE.sub("", raw_text)
    return cleaned.translate(_ARABIC_LETTER_MAP).translate(_DIGIT_TO_ARABIC_INDIC)


def is_header_token(cleaned_text: str) -> bool:
    """Return True if the Arabic letters in cleaned_text form a known Egyptian header word."""
    if not cleaned_text:
        return False
    joined_letters = "".join(_ARABIC_LETTER_RE.findall(cleaned_text))
    if not joined_letters:
        return False
    if joined_letters in EGYPTIAN_HEADER_WORDS:
        return True
    # Also handle joined multi-word header fragments like "مصر ملاكي"
    tokens = ["".join(_ARABIC_LETTER_RE.findall(tok)) for tok in cleaned_text.split()]
    non_empty = [t for t in tokens if t]
    return bool(non_empty) and all(t in EGYPTIAN_HEADER_WORDS for t in non_empty)


def detect_emergency_keyword(raw_text: str) -> str | None:
    """Return matched emergency vehicle keyword (Arabic or English), or None."""
    if not raw_text:
        return None

    upper_text = str(raw_text).upper()
    for latin_kw in EMERGENCY_LATIN_KEYWORDS:
        if latin_kw in upper_text:
            return latin_kw

    cleaned = clean_plate_text(str(raw_text))
    for tok in cleaned.split():
        joined_tok = "".join(_ARABIC_LETTER_RE.findall(tok))
        for ar_kw in EMERGENCY_ARABIC_KEYWORDS:
            if ar_kw in joined_tok:
                return ar_kw

    joined_all = "".join(_ARABIC_LETTER_RE.findall(cleaned))
    for ar_kw in EMERGENCY_ARABIC_KEYWORDS:
        if ar_kw in joined_all:
            return ar_kw

    return None


def format_plate_parts(letters: Sequence[str], digits: Sequence[str]) -> str:
    """Join space-separated Arabic letters followed by contiguous Arabic-Indic digits."""
    letters_part = " ".join(letters)
    digits_part = "".join(digits)
    return " ".join(part for part in (letters_part, digits_part) if part).strip()


def normalize_plate_text(raw_text: str) -> str:
    """Normalize raw OCR/user text to standard Egyptian plate format (e.g. 'ا ب ج ١٢٣')."""
    if not raw_text:
        return ""

    cleaned = clean_plate_text(str(raw_text))

    # Filter out standalone header tokens (e.g. 'مصر', 'ملاكي') before extracting characters
    filtered_tokens: list[str] = []
    for token in cleaned.split():
        if is_header_token(token):
            continue
        # Handle glued header prefix at start of token if followed by remaining chars (rare)
        filtered_tokens.append(token)

    filtered_text = " ".join(filtered_tokens)
    letters = _ARABIC_LETTER_RE.findall(filtered_text)
    digits = _ARABIC_INDIC_DIGIT_RE.findall(filtered_text)
    return format_plate_parts(letters, digits)


def compact_plate(normalized_plate: str) -> str:
    """Remove all whitespace from a plate string for edit-distance comparisons."""
    return "".join(normalized_plate.split())


def is_valid_egyptian_plate(normalized_plate: str) -> bool:
    """Check whether a normalized plate contains 1-4 Arabic letters and 1-5 Arabic-Indic digits."""
    if not normalized_plate:
        return False
    letters = _ARABIC_LETTER_RE.findall(normalized_plate)
    digits = _ARABIC_INDIC_DIGIT_RE.findall(normalized_plate)
    return (1 <= len(letters) <= 4) and (1 <= len(digits) <= 5)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    if len(a) < len(b):
        a, b = b, a

    previous_row = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        current_row = [i]
        for j, ch_b in enumerate(b, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            replace_cost = previous_row[j - 1] + (0 if ch_a == ch_b else 1)
            current_row.append(min(insert_cost, delete_cost, replace_cost))
        previous_row = current_row
    return previous_row[-1]


def fuzzy_match_plate(
    query_plate: str,
    candidate_plates: Sequence[str],
    max_distance: int = 1,
) -> tuple[str | None, int]:
    """Find closest matching candidate plate within max_distance (on compacted plates of len >= 4)."""
    normalized_query = normalize_plate_text(query_plate)
    compact_query = compact_plate(normalized_query)
    if len(compact_query) < 4 or max_distance < 0:
        return None, -1

    best_plate: str | None = None
    best_distance: int | None = None

    for candidate in candidate_plates:
        normalized_cand = normalize_plate_text(candidate) or candidate
        compact_cand = compact_plate(normalized_cand)
        if len(compact_cand) < 4:
            continue
        dist = levenshtein_distance(compact_query, compact_cand)
        if dist <= max_distance and (best_distance is None or dist < best_distance):
            best_distance = dist
            best_plate = candidate

    if best_plate is None or best_distance is None:
        return None, -1
    return best_plate, best_distance
