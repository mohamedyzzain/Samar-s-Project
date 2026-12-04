"""Egyptian License Plate Recognition (LPR) module using OpenCV and EasyOCR."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import cv2
import easyocr
import numpy as np
import torch

from src.perception.plate_utils import (
    _ARABIC_INDIC_DIGIT_RE,
    _ARABIC_LETTER_RE,
    clean_plate_text,
    detect_emergency_keyword,
    format_plate_parts,
    is_header_token,
    is_valid_egyptian_plate,
    normalize_plate_text,
)


class EgyptianPlateReader:
    """Preprocesses license plate crops and reads/normalizes Egyptian Arabic plates."""

    def __init__(
        self,
        languages: Sequence[str] = ("ar",),
        gpu: bool = True,
        min_confidence: float = 0.20,
        use_adaptive_threshold: bool = False,
    ) -> None:
        """Initialize EasyOCR with GPU when CUDA is available, falling back to CPU."""
        self.languages = list(languages)
        self.min_confidence = min_confidence
        self.use_adaptive_threshold = use_adaptive_threshold

        requested_gpu = bool(gpu and torch.cuda.is_available())
        if requested_gpu:
            try:
                self.reader = easyocr.Reader(self.languages, gpu=True, verbose=False)
                self.use_gpu = True
            except (RuntimeError, AssertionError):
                self.use_gpu = False
                self.reader = easyocr.Reader(self.languages, gpu=False, verbose=False)
        else:
            self.use_gpu = False
            self.reader = easyocr.Reader(self.languages, gpu=False, verbose=False)

        self.device = "cuda" if self.use_gpu else "cpu"

    def preprocess_plate(
        self,
        plate_img: np.ndarray,
        apply_threshold: bool | None = None,
        mode: str | None = None,
    ) -> np.ndarray:
        """Upscale small crops to >=96px (LANCZOS4), denoise, CLAHE, and optionally threshold."""
        if (
            plate_img is None
            or not isinstance(plate_img, np.ndarray)
            or plate_img.size == 0
            or plate_img.ndim < 2
        ):
            raise ValueError("plate_img must be a non-empty NumPy image array.")

        if plate_img.ndim == 2:
            gray = plate_img.copy()
        elif plate_img.ndim == 3 and plate_img.shape[2] == 3:
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        elif plate_img.ndim == 3 and plate_img.shape[2] == 4:
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGRA2GRAY)
        elif plate_img.ndim == 3 and plate_img.shape[2] == 1:
            gray = plate_img[:, :, 0].copy()
        else:
            raise ValueError("Unsupported channel count in plate_img.")

        # Upscale small crops to at least 96px height so Arabic dots and glyphs stay crisp
        if gray.shape[0] < 96:
            scale = 96.0 / float(gray.shape[0])
            new_w = max(1, int(round(gray.shape[1] * scale)))
            gray = cv2.resize(
                gray,
                (new_w, 96),
                interpolation=cv2.INTER_LANCZOS4,
            )

        denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)

        resolved_mode = mode
        if resolved_mode is None:
            do_threshold = (
                self.use_adaptive_threshold
                if apply_threshold is None
                else apply_threshold
            )
            resolved_mode = "adaptive" if do_threshold else "clahe"

        if resolved_mode == "adaptive":
            out = cv2.adaptiveThreshold(
                enhanced,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                15,
                5,
            )
        elif resolved_mode == "otsu_unsharp":
            blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.5)
            sharpened = cv2.addWeighted(enhanced, 1.6, blurred, -0.6, 0)
            _, out = cv2.threshold(
                sharpened,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )
        else:
            out = enhanced

        # Add white margin so CRAFT text detector cleanly isolates edge characters
        return cv2.copyMakeBorder(
            out, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255
        )

    @staticmethod
    def _clean_text(raw_text: str) -> str:
        """Strip diacritics and standardize Arabic letters and Arabic-Indic digits."""
        return clean_plate_text(raw_text)

    @staticmethod
    def _format_plate_parts(letters: Sequence[str], digits: Sequence[str]) -> str:
        """Join space-separated Arabic letters followed by contiguous Arabic-Indic digits."""
        return format_plate_parts(letters, digits)

    @classmethod
    def normalize_plate_text(cls, raw_text: str) -> str:
        """Normalize raw OCR text to standard Egyptian plate format (e.g. 'ا ب ج ١٢٣')."""
        return normalize_plate_text(raw_text)

    def _parse_ocr_results(
        self,
        raw_results: Sequence[Any],
        img_height: int,
    ) -> tuple[str | None, float, list[dict[str, Any]], str | None]:
        """Filter confidence, flag emergency markings, drop 'مصر' noise, and sort RTL+LTR."""
        candidates: list[dict[str, Any]] = []
        raw_tokens: list[dict[str, Any]] = []
        emergency_keyword: str | None = None
        emergency_conf: float = 0.0

        for entry in raw_results:
            bbox, text, conf = entry
            conf_val = float(conf)
            cleaned = self._clean_text(str(text))
            cx = float(sum(pt[0] for pt in bbox)) / len(bbox) if bbox else 0.0
            cy = float(sum(pt[1] for pt in bbox)) / len(bbox) if bbox else float(img_height) * 0.5
            is_header = is_header_token(cleaned)

            token_info: dict[str, Any] = {
                "raw_text": str(text),
                "cleaned_text": cleaned,
                "confidence": conf_val,
                "cx": cx,
                "cy": cy,
                "accepted": False,
                "filter_reason": "",
            }

            if conf_val < self.min_confidence:
                token_info["filter_reason"] = f"low_conf (< {self.min_confidence:.2f})"
                raw_tokens.append(token_info)
                continue

            matched_em = detect_emergency_keyword(str(text))
            if matched_em is not None:
                emergency_keyword = matched_em
                emergency_conf = max(emergency_conf, conf_val)
                token_info["accepted"] = True
                token_info["filter_reason"] = f"emergency_keyword ({matched_em})"
                raw_tokens.append(token_info)
                continue

            if is_header:
                token_info["filter_reason"] = "egyptian_header_word"
                raw_tokens.append(token_info)
                continue

            letters = _ARABIC_LETTER_RE.findall(cleaned)
            digits = _ARABIC_INDIC_DIGIT_RE.findall(cleaned)
            if not letters and not digits:
                token_info["filter_reason"] = "non_alphanumeric_arabic"
                raw_tokens.append(token_info)
                continue

            token_info["letters"] = letters
            token_info["digits"] = digits
            candidates.append(token_info)
            raw_tokens.append(token_info)

        if emergency_keyword is not None:
            return None, float(emergency_conf), raw_tokens, emergency_keyword

        if not candidates:
            return None, 0.0, raw_tokens, None

        # If there are body tokens below the top 28% strip, drop top-strip-only letter tokens
        # (protects against misread "مصر" / "EGYPT" banner artifacts)
        body_tokens = [tok for tok in candidates if tok["cy"] >= img_height * 0.28]
        if body_tokens:
            filtered_candidates: list[dict[str, Any]] = []
            for tok in candidates:
                if tok["cy"] < img_height * 0.28 and not tok["digits"]:
                    tok["filter_reason"] = "top_header_strip"
                    continue
                filtered_candidates.append(tok)
            candidates = filtered_candidates if filtered_candidates else body_tokens

        letter_boxes: list[tuple[float, list[str]]] = []
        digit_boxes: list[tuple[float, list[str]]] = []
        confs: list[float] = []

        for tok in candidates:
            tok["accepted"] = True
            if tok["letters"]:
                letter_boxes.append((tok["cx"], tok["letters"]))
            if tok["digits"]:
                digit_boxes.append((tok["cx"], tok["digits"]))
            confs.append(tok["confidence"])

        if not confs:
            return None, 0.0, raw_tokens, None

        # Egyptian plates place Arabic letters on the right (RTL) and digits on the left (LTR)
        letter_boxes.sort(key=lambda item: item[0], reverse=True)
        digit_boxes.sort(key=lambda item: item[0], reverse=False)

        all_letters = [ch for _, chars in letter_boxes for ch in chars]
        all_digits = [ch for _, chars in digit_boxes for ch in chars]
        normalized = self._format_plate_parts(all_letters, all_digits)
        if not normalized:
            return None, 0.0, raw_tokens, None

        avg_confidence = float(sum(confs) / len(confs))
        return normalized, avg_confidence, raw_tokens, None

    def _should_adopt_pass(
        self,
        best_plate: str | None,
        best_conf: float,
        cand_plate: str | None,
        cand_conf: float,
    ) -> bool:
        """Select candidate pass when it recovers or improves a valid Egyptian plate."""
        if cand_plate is None:
            return False
        if best_plate is None:
            return True
        if is_valid_egyptian_plate(cand_plate) and not is_valid_egyptian_plate(best_plate):
            return True
        if is_valid_egyptian_plate(cand_plate) and cand_conf > best_conf + 0.05:
            return True
        return False

    def _call_reader(self, img: np.ndarray) -> list[Any]:
        """Invoke EasyOCR with tuned CRAFT thresholds (falling back for minimal stubs)."""
        try:
            return self.reader.readtext(
                img,
                detail=1,
                text_threshold=0.5,
                low_text=0.3,
                min_size=10,
            )
        except TypeError:
            return self.reader.readtext(img, detail=1)

    def read_plate_detailed(self, plate_img: np.ndarray) -> dict[str, Any]:
        """Run OCR strictly on plate_img across CLAHE, adaptive threshold, Otsu+unsharp, and body-only passes."""
        pass1_mode = "adaptive" if self.use_adaptive_threshold else "clahe"
        pass1_img = self.preprocess_plate(plate_img, mode=pass1_mode)
        raw1: list[Any] = self._call_reader(pass1_img)
        plate1, conf1, tokens1, em1 = self._parse_ocr_results(raw1, pass1_img.shape[0])

        best_plate = plate1
        best_conf = conf1
        best_tokens = tokens1
        best_img = pass1_img
        pass_used = "adaptive_threshold" if self.use_adaptive_threshold else "clahe"
        emergency_kw = em1

        if emergency_kw is None and (best_plate is None or not is_valid_egyptian_plate(best_plate)):
            fallback_passes: list[tuple[np.ndarray, str, str]] = []
            if not self.use_adaptive_threshold:
                fallback_passes.append((plate_img, "adaptive", "adaptive_threshold_fallback"))
            fallback_passes.append((plate_img, "otsu_unsharp", "otsu_unsharp_fallback"))

            # Pass 4: crop out top 28% EGYPT/مصر header strip when plate height allows
            if plate_img.shape[0] >= 40:
                body_start = int(plate_img.shape[0] * 0.28)
                body_crop = np.ascontiguousarray(plate_img[body_start:, :].copy())
                fallback_passes.append((body_crop, "clahe", "lower_body_clahe_fallback"))

            for src_img, mode_name, pass_label in fallback_passes:
                cand_img = self.preprocess_plate(src_img, mode=mode_name)
                cand_raw: list[Any] = self._call_reader(cand_img)
                cand_plate, cand_conf, cand_tokens, cand_em = self._parse_ocr_results(
                    cand_raw, cand_img.shape[0]
                )
                if cand_em is not None:
                    emergency_kw = cand_em
                    best_plate = None
                    best_conf = cand_conf
                    best_tokens = cand_tokens
                    best_img = cand_img
                    pass_used = pass_label
                    break
                if self._should_adopt_pass(best_plate, best_conf, cand_plate, cand_conf):
                    best_plate = cand_plate
                    best_conf = cand_conf
                    best_tokens = cand_tokens
                    best_img = cand_img
                    pass_used = pass_label
                if best_plate is not None and is_valid_egyptian_plate(best_plate):
                    break

        return {
            "plate_text": best_plate,
            "confidence": float(best_conf),
            "raw_tokens": best_tokens,
            "preprocessed_image": best_img,
            "pass_used": pass_used,
            "is_emergency_text": emergency_kw is not None,
            "emergency_keyword": emergency_kw,
        }

    def read_plate(self, plate_img: np.ndarray) -> tuple[str | None, float]:
        """Run OCR on a plate crop, filter noise (< min_confidence), and normalize text."""
        result = self.read_plate_detailed(plate_img)
        return result["plate_text"], result["confidence"]


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    reader = EgyptianPlateReader()
    print(f"OCR hardware device: {reader.device}")

    samples = ["أ ب ج 123", "مصر أ ب ج 123", "سمر4567", "٧٨٩ ح-ب-ى !@#"]
    for sample in samples:
        print(f"Normalized '{sample}' -> '{reader.normalize_plate_text(sample)}'")

    if len(sys.argv) > 1:
        img_path = Path(sys.argv[1])
        plate_frame = cv2.imread(str(img_path))
        if plate_frame is None:
            raise FileNotFoundError(f"Unable to read plate image at: {img_path}")
    else:
        plate_frame = np.full((120, 320, 3), 240, dtype=np.uint8)

    preprocessed = reader.preprocess_plate(plate_frame)
    plate_text, confidence = reader.read_plate(plate_frame)
    print(f"Preprocessed shape: {preprocessed.shape}")
    print(f"OCR output: plate_text={plate_text!r}, confidence={confidence:.3f}")
    print("EgyptianPlateReader verification completed without errors.")
