# SafeGate AI — Smart Gate Access Control & Egyptian LPR System

**SafeGate AI** is an autonomous, edge-ready Smart Gate Access Control and License Plate Recognition (LPR) graduation project tailored for Egyptian residential compounds. It combines **Two-Stage YOLOv8 Computer Vision** (vehicle/emergency detection + fine-tuned Egyptian license plate localization), **Arabic OCR** (OpenCV preprocessing + EasyOCR + `"مصر"` header filtering), a **Strategy-driven Decision Engine** (Emergency Bypass, Resident Exact/Fuzzy Verification, Temporary Visitor Passes), **Thread-Safe SQLite WAL Persistence**, a **Live OpenCV/Pillow HUD Monitor**, and a **Streamlit Admin & AI Explainability Dashboard**.

> **Full Graduation Project Report & Defense Guide:** See [docs/SafeGate_AI_Graduation_Project_Documentation.md](docs/SafeGate_AI_Graduation_Project_Documentation.md)

---

## System Architecture & Design Patterns

```mermaid
flowchart TD
    Cam["Camera / IP Stream / Dashboard Upload"] --> Monitor["LiveGateMonitor (src/ui/live_monitor.py)<br/>Async Frame Queue, OCR Throttling, 5s Cooldown, OpenCV + Pillow HUD"]

    Monitor -->|"Stage 1: Every Frame"| Det["VehicleDetector (models/yolov8n.pt)<br/>Vehicle & Emergency Detection + HSV Roof Heuristic"]
    Det -->|"Emergency Detected"| Bypass["Zero-Latency Emergency Bypass<br/>(Skips Plate Crop & OCR)"]
    Det -->|"Normal Vehicle"| PlateDet["Stage 2: Custom Plate Detector<br/>(models/egyptian_plate_yolov8n.pt + Bumper Fallback)"]
    Det -->|"No Full Vehicle (Close-Up)"| DirectFallback["Direct Stage 2 Plate Fallback"]

    PlateDet -->|"Every N Frames (--ocr-interval)"| OCR["EgyptianPlateReader (src/perception/ocr_reader.py)<br/>Grayscale + 2x Upscale + Bilateral + CLAHE / Adaptive Thresh + EasyOCR ('ar')"]
    DirectFallback --> OCR

    Bypass --> Ctrl["GateController (src/core/gate_controller.py)"]
    OCR -->|"PerceptionResult"| Ctrl

    Ctrl -->|"is_emergency == True"| StratE["EmergencyPriorityStrategy<br/>Action: OPEN ('EMERGENCY')"]
    Ctrl -->|"Resident Check"| StratR["ResidentVerificationStrategy<br/>Exact + Optional Fuzzy (Edit Dist <= 1)"]
    Ctrl -->|"Visitor Fallback"| StratV["VisitorPassStrategy<br/>Time-Bounded Temporary Passes"]

    StratE -->|"Audit Log"| Repo["GateRepository (src/database/repository.py)<br/>Thread-Safe SQLite WAL: data/safegate.db"]
    StratR --> Repo
    StratV --> Repo
    Repo -->|"OPEN / DENY"| Gate["Gate Action + HUD / Admin Dashboard"]
```

### Core Design Patterns
- **Pipeline Pattern (`src/perception/pipeline.py`)**: `PerceptionPipeline` chains `VehicleDetector` (Stage 1 vehicle detection & Stage 2 `egyptian_plate_yolov8n.pt` plate localization) and `EgyptianPlateReader` into `process_frame(frame)` and `analyze_frame_detailed(frame)`.
- **Strategy Pattern (`src/core/access_strategy.py`)**: `GateController` dynamically dispatches `EmergencyPriorityStrategy`, `ResidentVerificationStrategy` (with optional bounded Levenshtein fuzzy matching), and `VisitorPassStrategy`.
- **Repository Pattern (`src/database/repository.py`)**: `GateRepository` encapsulates thread-safe (`RLock` + WAL mode) `sqlite3` persistence and migrations across `Residents`, `Visitors`, and `Access_Logs` in `data/safegate.db`.

---

## Directory Structure

```text
Samar-s-Project/
├── data/
│   ├── safegate.db                                      # Thread-safe SQLite WAL database
│   └── test_images/                                     # Synthetic Egyptian plate & emergency demos
├── docs/
│   ├── SafeGate_AI_Graduation_Project_Documentation.md  # Full graduation report & defense Q&A
│   ├── benchmark_results.json                           # Measured CPU latency & normalization metrics
│   ├── results.png                                      # YOLOv8n training/validation curves
│   └── safegate_ai_project_architecture_execution_plan.md
├── logs/
│   └── snapshots/                                       # Timestamped HUD snapshots ('s' key or --image)
├── models/
│   ├── yolov8n.pt                                       # Stage 1: Vehicle & general object detector
│   └── egyptian_plate_yolov8n.pt                        # Stage 2: Fine-tuned Egyptian plate detector
├── scripts/
│   ├── generate_demo_images.py                          # Generate Egyptian plate & emergency test images
│   └── evaluate_pipeline.py                             # Benchmark normalization accuracy & latency
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── access_strategy.py                           # Emergency, Resident, and Visitor strategies
│   │   └── gate_controller.py                           # GateController orchestrator & manual override
│   ├── database/
│   │   ├── __init__.py
│   │   └── repository.py                                # GateRepository (Residents, Visitors, Access_Logs)
│   ├── perception/
│   │   ├── __init__.py
│   │   ├── detector.py                                  # Two-stage VehicleDetector (YOLOv8 + HSV heuristic)
│   │   ├── ocr_reader.py                                # EgyptianPlateReader (OpenCV + EasyOCR)
│   │   ├── plate_utils.py                               # Normalization, header filter & Levenshtein matching
│   │   └── pipeline.py                                  # PerceptionPipeline & close-up fallback
│   └── ui/
│       ├── __init__.py
│       ├── app.py                                       # Streamlit Admin, Live Camera & AI Explainability Dashboard
│       ├── camera_session.py                            # Threaded webcam/IP capture & live detection session
│       └── live_monitor.py                              # LiveGateMonitor (stream, cooldown, HUD)
├── tests/                                               # Pytest unit & integration test suite (28 tests)
├── main.py                                              # CLI entrypoint (live, dashboard, image, simulate)
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Installation & Setup Guide

### 1. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

> **CUDA / CPU Fallback Handling:**
> Both `VehicleDetector` and `EgyptianPlateReader` check `torch.cuda.is_available()` at initialization. If a CUDA-capable GPU is available, inference runs on `cuda`; otherwise, both models automatically fall back to `cpu`.

### 2. Initialize Database & Demo Assets
```bash
python -m src.database.repository
python scripts/generate_demo_images.py
```

---

## Usage & CLI Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--source` | `"0"` | Video source: local webcam index (`0`) or mobile IP/RTSP stream URL (`http://192.168.1.15:8080/video`). |
| `--ocr-interval` | `10` | Run heavy EasyOCR every `N` processed frames. |
| `--cooldown` | `5.0` | Seconds to debounce duplicate `Access_Logs` database entries per unique plate. |
| `--fuzzy` | `0` | Maximum Levenshtein edit distance for resident plate matching (`0` = exact, `1` = fuzzy tolerance). |
| `--image` | `None` | Inspect a single image end-to-end, print timings/decisions, and save an annotated snapshot. |
| `--dashboard` | `False` | Launch the Streamlit Admin & AI Explainability Dashboard (`src/ui/app.py`). |
| `--simulate` | `False` | Run the offline end-to-end integration simulation against `data/safegate.db`. |

### Run Examples

```bash
# 1. Launch Streamlit Admin Dashboard
python main.py --dashboard

# 2. Inspect a Single Plate / Vehicle Image
python main.py --image data/test_images/resident_plate_zain.jpg

# 3. Live Webcam or Mobile IP Camera Stream
python main.py --source 0
python main.py --source http://192.168.1.15:8080/video --ocr-interval 10 --cooldown 5.0

# 4. Run Offline Simulation, Benchmark, and Automated Tests
python main.py --simulate
python scripts/evaluate_pipeline.py
pytest -v
```

### Interactive Keyboard Controls (Live OpenCV Window)
- **`s`**: Save a timestamped `.jpg` snapshot of the current annotated HUD frame to `logs/snapshots/`.
- **`o`**: Trigger an audited Manual Gate Open override.
- **`q`**: Cleanly release the video stream, close all OpenCV windows, and close the SQLite database connection.
