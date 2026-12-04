"""Benchmark SafeGate AI Arabic normalization accuracy and inference latency."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.perception import PerceptionPipeline, normalize_plate_text

BENCHMARK_OUT = PROJECT_ROOT / "docs" / "benchmark_results.json"
DEMO_PLATE_PATH = PROJECT_ROOT / "data" / "test_images" / "resident_plate_zain.jpg"


NORMALIZATION_CASES: list[tuple[str, str]] = [
    ("أ ب ج 123", "ا ب ج ١٢٣"),
    ("إ ب ج ١٢٣", "ا ب ج ١٢٣"),
    ("آ ب ج 123", "ا ب ج ١٢٣"),
    ("مصر أ ب ج 123", "ا ب ج ١٢٣"),
    ("ملاكي س م ر 4567", "س م ر ٤٥٦٧"),
    ("ح ب ى 789", "ح ب ي ٧٨٩"),
    ("ح ب ی ۷۸۹", "ح ب ي ٧٨٩"),
    ("ة ك ک 102", "ه ك ك ١٠٢"),
    ("سـمـر 4567", "س م ر ٤٥٦٧"),
    ("مَ جُ هْ ٩٩٩", "م ج ه ٩٩٩"),
    ("د/هـ/و 5120", "د ه و ٥١٢٠"),
    ("EGYPT مصر ق ص ط 841", "ق ص ط ٨٤١"),
    ("نقل ن ق ل 2233", "ن ق ل ٢٢٣٣"),
    ("شرطه ش ر ط 911", "ش ر ط ٩١١"),
    ("ر م ض ٠١٢٣", "ر م ض ٠١٢٣"),
]


def run_normalization_benchmark() -> dict[str, object]:
    """Evaluate Egyptian Arabic plate normalization across 15 real-world edge cases."""
    passed = 0
    details = []
    for raw_input, expected in NORMALIZATION_CASES:
        actual = normalize_plate_text(raw_input)
        ok = actual == expected
        if ok:
            passed += 1
        details.append(
            {
                "raw": raw_input,
                "expected": expected,
                "actual": actual,
                "passed": ok,
            }
        )

    total = len(NORMALIZATION_CASES)
    return {
        "total": total,
        "passed": passed,
        "accuracy_pct": round((passed / total) * 100.0, 2),
        "cases": details,
    }


def run_latency_benchmark() -> dict[str, object]:
    """Measure real-time stage timings on the current machine (CPU/CUDA)."""
    pipeline = PerceptionPipeline()

    # Warmup pass so JIT / model weights are loaded in RAM
    warmup_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pipeline.detector.detect_vehicles(warmup_frame)

    if DEMO_PLATE_PATH.is_file():
        plate_frame = cv2.imread(str(DEMO_PLATE_PATH))
    else:
        plate_frame = np.full((320, 640, 3), 240, dtype=np.uint8)

    # 1. Stage 1 Vehicle Detection latency (average of 5 runs)
    stage1_runs = []
    for _ in range(5):
        t0 = time.perf_counter()
        pipeline.detector.detect_vehicles(warmup_frame)
        stage1_runs.append((time.perf_counter() - t0) * 1000.0)

    # 2. Emergency HSV Heuristic latency (average of 10 runs on synthetic ROI)
    synthetic_amb = np.full((300, 400, 3), 245, dtype=np.uint8)
    synthetic_amb[10:45, 80:190] = (0, 0, 255)
    synthetic_amb[10:45, 210:320] = (255, 30, 0)
    hsv_runs = []
    for _ in range(10):
        t0 = time.perf_counter()
        pipeline.detector.evaluate_emergency_details(synthetic_amb, [0, 0, 400, 300], "car")
        hsv_runs.append((time.perf_counter() - t0) * 1000.0)

    # 3. Stage 2 Plate Localization latency (average of 5 runs)
    stage2_runs = []
    for _ in range(5):
        t0 = time.perf_counter()
        pipeline.detector.detect_plate_bbox(plate_frame)
        stage2_runs.append((time.perf_counter() - t0) * 1000.0)

    # 4. Stage 3 EasyOCR + Preprocessing latency (average of 3 runs)
    stage3_runs = []
    ocr_sample_text = None
    ocr_sample_conf = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        res = pipeline.ocr_reader.read_plate_detailed(plate_frame)
        stage3_runs.append((time.perf_counter() - t0) * 1000.0)
        ocr_sample_text = res["plate_text"]
        ocr_sample_conf = res["confidence"]

    avg_s1 = float(np.mean(stage1_runs))
    avg_hsv = float(np.mean(hsv_runs))
    avg_s2 = float(np.mean(stage2_runs))
    avg_s3 = float(np.mean(stage3_runs))

    emergency_bypass_total = avg_s1 + avg_hsv
    full_lpr_total = avg_s1 + avg_s2 + avg_s3
    speedup = full_lpr_total / max(0.01, emergency_bypass_total)

    return {
        "device": pipeline.detector.device,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "stage1_vehicle_yolo_ms": round(avg_s1, 2),
        "emergency_hsv_heuristic_ms": round(avg_hsv, 2),
        "stage2_plate_yolo_ms": round(avg_s2, 2),
        "stage3_easyocr_ms": round(avg_s3, 2),
        "emergency_bypass_total_ms": round(emergency_bypass_total, 2),
        "full_lpr_total_ms": round(full_lpr_total, 2),
        "emergency_bypass_speedup_x": round(speedup, 2),
        "demo_plate_ocr_text": ocr_sample_text,
        "demo_plate_ocr_conf": round(float(ocr_sample_conf), 4),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    norm_results = run_normalization_benchmark()
    lat_results = run_latency_benchmark()

    payload = {
        "normalization_benchmark": norm_results,
        "latency_benchmark": lat_results,
    }
    BENCHMARK_OUT.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== SafeGate AI Benchmark Summary ===")
    print(
        f"Normalization Accuracy: {norm_results['passed']}/{norm_results['total']} "
        f"({norm_results['accuracy_pct']}%)"
    )
    print(f"Latency Summary: {json.dumps(lat_results, indent=2, ensure_ascii=False)}")
    print(f"Saved benchmark JSON to: {BENCHMARK_OUT}")


if __name__ == "__main__":
    main()
