# SafeGate AI: Autonomous Smart Gate Access Control & Egyptian License Plate Recognition System

**Faculty of Computers & Information — Computer Science (Artificial Intelligence Track)**  
**Graduation Project Technical Documentation & Defense Reference**

---

## Abstract

**SafeGate AI** is a real-time, edge-ready intelligent gate access control system engineered specifically for Egyptian residential compounds and smart facilities. Unlike generic Automatic License Plate Recognition (ALPR) systems designed for Latin-script plates, SafeGate AI addresses three domain-specific challenges: (1) accurate localization of Egyptian license plates across varying camera distances, (2) optical character recognition and semantic normalization of bilingual/Arabic-script plates (handling Eastern Arabic-Indic numerals `٠–٩`, RTL letter / LTR numeral mixing, Arabic glyph variants, and the `"مصر"` / `"EGYPT"` top-banner strip), and (3) **zero-latency priority bypass for emergency vehicles** (ambulances, fire trucks, police) without waiting for OCR or database validation.

The perception core combines a **Two-Stage YOLOv8** architecture—COCO-pretrained `yolov8n.pt` for Stage 1 vehicle detection paired with an HSV roof-lightbar emergency heuristic, followed by a fine-tuned `egyptian_plate_yolov8n.pt` detector trained on **2,031 images** from the Kaggle EALPR Vehicles dataset (**99.50% mAP@50**, **88.97% mAP@50-95**, **100.00% Precision**, **98.94% Recall**, and **0.9088 Mean IoU**)—and a multi-pass OpenCV preprocessing + EasyOCR (`ar`) recognition pipeline with Egyptian header filtering and optional Levenshtein fuzzy matching.

Software architecture follows clean object-oriented design patterns (**Pipeline**, **Strategy**, **Repository/DAO**, and **Singleton/Resource Caching**) backed by thread-safe SQLite WAL persistence (`Residents`, `Visitors`, and `Access_Logs`). On local CPU hardware (`torch 2.9.1+cpu`), the Emergency Bypass path executes in **159.38 ms** compared to **5,891.85 ms** for the full LPR pipeline—achieving a **36.97× latency speedup** for life-critical vehicles—while achieving **100.0% (15/15)** accuracy across Egyptian Arabic plate normalization benchmarks and **28/28 passing** automated unit and integration tests.

---

## 1. Introduction & Problem Statement

### 1.1 Motivation
Traditional gated communities in Egypt rely on manual security guards inspecting vehicles, checking paper logs, or issuing physical RFID/sticker passes. These manual workflows suffer from traffic bottlenecks at peak hours, human transcription errors on Arabic plates, lack of immutable digital audit trails, and dangerous delays when emergency vehicles (ambulances or fire trucks) approach a closed barrier.

### 1.2 Egyptian Domain Challenges
Deploying an AI-driven smart gate in Egypt introduces distinct computer vision and NLP/text-normalization challenges compared to North American or European ALPR systems:
1. **Bilingual & Mixed-Directionality Plates:** Egyptian license plates contain **2–3 isolated Arabic letters** on the right (read Right-to-Left) and **3–4 Arabic-Indic numerals (`٠–٩`)** on the left (read Left-to-Right).
2. **Top Header Strip Contamination (`"مصر"` / `"EGYPT"`):** Every modern Egyptian plate carries a colored top band displaying `"مصر"` and `"EGYPT"` (plus category labels such as `"ملاكي"`, `"نقل"`, `"أجرة"`, `"شرطة"`). Naive OCR pipelines concatenate `"مصر"` into the vehicle's actual letters, corrupting every database lookup.
3. **Unicode & Keyboard Variant Mismatch:** Security operators and OCR engines produce heterogeneous Unicode representations (`أ`/`إ`/`آ`/`ٱ` vs `ا`, `ى`/`ی` vs `ي`, `ة` vs `ه`, Western `0–9` vs Persian `۰–۹` vs Arabic-Indic `٠–٩`, plus Arabic diacritics/tatweel).
4. **Emergency Vehicle Priority Under Dirty/Occluded Conditions:** During an emergency, plates may be obscured by glare, motion blur, or non-standard emergency plates. Relying on OCR before lifting the gate introduces multi-second latency where milliseconds matter.

### 1.3 Project Objectives
- Design and train a high-precision **custom Egyptian license plate detector** (`YOLOv8n`) integrated into a modular **Two-Stage Computer Vision Pipeline**.
- Build an **Arabic LPR normalization and fuzzy-matching engine** tailored to Egyptian plate rules.
- Implement a **Zero-Latency Emergency Bypass** path that skips Stage 2 localization and Stage 3 OCR entirely when emergency visual cues are detected.
- Provide **production-grade software engineering**: thread-safe SQLite persistence with resident/visitor/audit tables, anti-spam cooldown debouncing, a live OpenCV + Pillow RTL HUD monitor (`src/ui/live_monitor.py`), and a full-featured **Streamlit Admin & AI Explainability Dashboard** (`src/ui/app.py`).

---

## 2. System Architecture & Software Design Patterns

SafeGate AI enforces strict separation of concerns across four packages inside `src/`: `perception`, `core`, `database`, and `ui`.

### 2.1 End-to-End Architecture Flowchart

```mermaid
flowchart TD
    Input["Camera / IP Stream / Image<br/>(Webcam, RTSP/HTTP, or Admin Dashboard)"] --> Monitor["LiveGateMonitor / Admin Inspector<br/>Async Queue, OCR Throttling, 5s Cooldown"]

    Monitor -->|"Stage 1: Every Frame"| Stage1["VehicleDetector (models/yolov8n.pt)<br/>COCO Vehicle Detection + HSV Roof-Lightbar Heuristic"]

    Stage1 -->|"Emergency = True"| Bypass["Zero-Latency Emergency Bypass<br/>(Skips Plate Localization & EasyOCR)"]
    Stage1 -->|"Normal Vehicle"| Stage2["Stage 2: Custom Plate Detector<br/>(models/egyptian_plate_yolov8n.pt + Bumper Fallback)"]
    Stage1 -->|"No Full Vehicle (Close-up)"| Fallback["Direct Stage 2 Frame Fallback<br/>(Detects Close-Up Plate Crops)"]

    Stage2 --> Stage3["Stage 3: EgyptianPlateReader<br/>Grayscale + 2x Upscale + Bilateral + CLAHE / Adaptive Thresh"]
    Fallback --> Stage3

    Stage3 --> Norm["EasyOCR ('ar') + Header Stripper ('مصر') +<br/>RTL/LTR Ordering + Unicode Normalization"]

    Bypass --> Ctrl["GateController (src/core/gate_controller.py)<br/>Strategy Dispatcher + Latency Telemetry"]
    Norm --> Ctrl

    Ctrl -->|"is_emergency"| StratE["EmergencyPriorityStrategy<br/>Action: OPEN ('EMERGENCY')"]
    Ctrl -->|"Resident Lookup"| StratR["ResidentVerificationStrategy<br/>Exact + Optional Levenshtein (dist <= 1)"]
    Ctrl -->|"Not Resident"| StratV["VisitorPassStrategy<br/>Time-Bounded Host Visitor Passes"]
    Ctrl -->|"Guard Override"| StratM["ManualOverride<br/>Force OPEN / DENY"]

    StratE --> Repo["GateRepository (src/database/repository.py)<br/>Thread-Safe SQLite (RLock + WAL Mode)"]
    StratR --> Repo
    StratV --> Repo
    StratM --> Repo
```

### 2.2 Decision Sequence Diagram

```mermaid
sequenceDiagram
    participant Cam as Camera / Frame
    participant Det as VehicleDetector (Stage 1 & 2)
    participant OCR as EgyptianPlateReader (Stage 3)
    participant Ctrl as GateController
    participant DB as GateRepository (SQLite WAL)

    Cam->>Det: BGR Frame
    alt Emergency Vehicle (Class or HSV Beacon)
        Det-->>Ctrl: is_emergency=True, plate=None
        Ctrl->>Ctrl: EmergencyPriorityStrategy -> OPEN
        Ctrl->>DB: log_access("EMERGENCY", "Emergency Vehicle Bypass")
    else Standard Vehicle
        Det->>Det: Crop Vehicle ROI -> Detect Plate BBox
        Det-->>OCR: Cropped Plate Image
        OCR->>OCR: CLAHE (+ Adaptive Thresh Fallback) + EasyOCR + Strip "مصر"
        OCR-->>Ctrl: is_emergency=False, plate="ا ب ج ١٢٣"
        Ctrl->>DB: verify_resident(plate, max_fuzzy_distance)
        alt Resident Match
            Ctrl->>DB: log_access(plate, "Authorized Resident")
        else Check Visitor Pass
            Ctrl->>DB: verify_visitor(plate)
            alt Active Visitor Pass
                Ctrl->>DB: log_access(plate, "Authorized Visitor Pass")
            else Unknown Vehicle
                Ctrl->>DB: log_access(plate, "Unknown/Visitor")
            end
        end
    end
```

### 2.3 Applied Software Design Patterns

| Design Pattern | Implementation Module | Architectural Purpose |
| :--- | :--- | :--- |
| **Pipeline Pattern** | `PerceptionPipeline` (`src/perception/pipeline.py`) | Chains Stage 1 vehicle detection, Stage 2 custom plate localization, and Stage 3 Arabic OCR behind a unified `process_frame()` and `analyze_frame_detailed()` interface. |
| **Strategy Pattern** | `AccessStrategy` (`src/core/access_strategy.py`) | Encapsulates interchangeable gate policies (`EmergencyPriorityStrategy`, `ResidentVerificationStrategy`, `VisitorPassStrategy`) selected dynamically by `GateController`. |
| **Repository / DAO** | `GateRepository` (`src/database/repository.py`) | Isolates all SQL queries, schema migrations, and thread synchronization (`threading.RLock` + `PRAGMA journal_mode=WAL`) from CV and UI layers. |
| **Singleton / Cache** | `app.py` (`@st.cache_resource`) & `LiveGateMonitor` | Prevents repeated loading of PyTorch/YOLOv8/EasyOCR weights into memory across UI reruns or video frames. |
| **Producer-Consumer + Debounce** | `LiveGateMonitor` (`src/ui/live_monitor.py`) | Decouples camera I/O from neural inference via a latest-frame slot (dropping stale frames), throttles OCR every `--ocr-interval` frames, and applies a 5-second per-plate cooldown to prevent `Access_Logs` flooding. |

---

## 3. Deep Learning & Computer Vision Methodology

### 3.1 Stage 1: Vehicle Detection & HSV Emergency Heuristic (`src/perception/detector.py`)
1. **Base Detector:** Uses **YOLOv8n** (`models/yolov8n.pt`, COCO-pretrained 80-class anchor-free detector) filtered to road vehicles (`car`, `motorcycle`, `bus`, `truck`) plus explicit emergency class labels (`ambulance`, `fire_truck`, `police`, etc.) if custom-weighted models are swapped in.
2. **HSV Roof-Lightbar Emergency Heuristic:** Because standard COCO models lack an `"ambulance"` class, `VehicleDetector.evaluate_emergency_details()` crops each detected vehicle ROI and inspects the upper `ROOF_BAND_RATIO = 0.30` (top 30% roof band) in **HSV color space**—chosen over RGB because Hue/Saturation separates chromatic beacons cleanly from illumination changes:
   - **Red mask:** `H in [0, 10] U [170, 180]`, `S >= 160`, `V >= 180`
   - **Blue mask:** `H in [100, 130]`, `S >= 160`, `V >= 180`
   - **Rule A (Dual Beacon):** Triggers immediately if `red_ratio >= 0.015` **and** `blue_ratio >= 0.015` (1.5% of roof band pixels).
   - **Rule B (Large White Ambulance/Emergency Unit):** For `truck` or `bus` detections, triggers if (`red_ratio >= 0.035` **or** `blue_ratio >= 0.035`) **and** the full vehicle ROI white pixel ratio (`S <= 45, V >= 190`) meets `white_ratio >= 0.35`.

### 3.2 Stage 2: Custom Fine-Tuned Egyptian Plate Detector (`Training/egyptian-car-plates-yolov8-fine-tuned.ipynb`)
Instead of running OCR across an entire vehicle frame (which produces false positives from billboards, bumper stickers, and grille badges), SafeGate AI runs a dedicated single-class (`license_plate`) **YOLOv8n** detector (`models/egyptian_plate_yolov8n.pt`) trained via transfer learning from COCO weights:

- **Dataset:** Kaggle *Egyptian Cars Plates (EALPR Vehicles Dataset)* — **2,031 matched image/annotation pairs** split deterministically (`random_state=42`):
  - **Train:** `1,624` images (80%)
  - **Validation:** `203` images (10%)
  - **Test:** `204` images (10%, containing `209` plate instances)
- **Model Architecture:** YOLOv8n fused (`73 layers`, `3,005,843 parameters`), CSPDarknet backbone, PAN-FPN multi-scale neck (`80x80`, `40x40`, `20x20`), anchor-free decoupled detection head optimizing **CIoU box loss** (`box=7.5`), **Distribution Focal Loss** (`dfl=1.5`), and **BCE classification loss** (`cls=0.5`).
- **Training Configuration:** Kaggle Tesla T4 GPU (`14,913 MiB`), `imgsz=640`, `batch=16`, `epochs=50` with `patience=10` early stopping (converged cleanly at **36 epochs** in `0.216 hours`).
- **Domain-Aware Data Augmentation:** `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `degrees=5.0`, `translate=0.1`, `scale=0.5`, `mosaic=1.0`, `mixup=0.1`, `fliplr=0.5`, and **`flipud=0.0`** (explicitly disabled vertical flipping because license plates do not appear upside-down in gate scenes).
- **Tightest Box Selection & Fallback:** `detect_plate_bbox()` selects the tightest bounding box within `0.05` confidence of the highest-scoring plate candidate (`conf >= 0.45`), falling back to a lower-center bumper ROI `[0.15W, 0.50H, 0.85W, 0.95H]` if confidence is insufficient. If Stage 1 detects no full vehicle (e.g., close-up camera or cropped plate input), `PerceptionPipeline` runs `detect_plate_in_frame()` directly on the input frame.

### 3.3 Stage 3: Image Preprocessing, EasyOCR & Arabic Normalization (`src/perception/ocr_reader.py`, `plate_utils.py`)
1. **OpenCV Preprocessing (`preprocess_plate`):**
   - Converts ROI to grayscale and **upscales crops with `height < 64 px` by `2.0×`** (`cv2.INTER_CUBIC`) so small Arabic dots (nuqat, e.g., differentiating `ب` / `ت` / `ث` or `ج` / `ح` / `خ`) remain legible.
   - Applies edge-preserving **Bilateral Filtering** (`d=9, sigmaColor=75, sigmaSpace=75`) to suppress sensor noise without blurring character strokes.
   - Applies **CLAHE** (`clipLimit=2.0, tileGridSize=(8, 8)`) to normalize uneven outdoor shadows and headlight glare.
   - **Two-Pass Adaptive Threshold Fallback (`read_plate_detailed`):** If Pass 1 (CLAHE) returns `None` or fails Egyptian structural validation (`is_valid_egyptian_plate`: 1–4 Arabic letters + 1–5 Arabic-Indic digits), Pass 2 automatically re-runs OCR with Gaussian Adaptive Thresholding (`blockSize=15, C=5`) and adopts the result if it yields a valid plate.
2. **EasyOCR (`languages=['ar']`):** Uses **CRAFT** (Character Region Awareness for Text Detection) followed by a **CRNN + CTC** recognition network configured for Arabic script.
3. **Egyptian Header Filtering & RTL/LTR Ordering (`_parse_ocr_results`):**
   - Discards tokens below `min_confidence = 0.4`.
   - Removes known Egyptian plate banner/category words (`مصر`, `ملاكي`, `الملاكي`, `اجره`, `نقل`, `شرطه`, `جمرك`, `هيئه`, `دبلوماسيه`, `خاص`, `سياحه`, `تجاري`, `مقطوره`, `محافظه`) and top-strip-only tokens (`cy < 0.28 * height`) when body tokens exist.
   - Standardizes Unicode variants (`أ`/`إ`/`آ`/`ٱ` → `ا`, `ى`/`ی` → `ي`, `ة` → `ه`, `ک` → `ك`), strips tashkeel/tatweel, maps Western (`0-9`) and Persian (`۰-۹`) digits to Arabic-Indic (`٠-٩`), and sorts **Arabic letters descending by `cx` (RTL)** and **numerals ascending by `cx` (LTR)** to produce canonical strings like `"ا ب ج ١٢٣"`.
4. **Bounded Levenshtein Fuzzy Matching (`plate_utils.fuzzy_match_plate`):** Optionally allows an edit distance `<= 1` (compacted plate length `>= 4`) to tolerate single-character OCR ambiguity on weathered plates without compromising security.

---

## 4. Database Design & Persistence Layer

`GateRepository` (`src/database/repository.py`) manages `data/safegate.db` using SQLite with `check_same_thread=False`, `threading.RLock`, `PRAGMA journal_mode=WAL`, and non-destructive `ALTER TABLE` column migrations.

```mermaid
erDiagram
    Residents {
        INTEGER id PK
        TEXT name
        TEXT plate_number UK
        TEXT apartment_num
        TEXT phone
        TEXT vehicle_model
        INTEGER is_active
        DATETIME created_at
    }

    Visitors {
        INTEGER id PK
        TEXT visitor_name
        TEXT plate_number
        TEXT host_apartment
        DATETIME valid_until
        INTEGER is_revoked
        DATETIME created_at
    }

    Access_Logs {
        INTEGER id PK
        TEXT plate_number
        DATETIME timestamp
        TEXT status
        TEXT action
        TEXT strategy
        REAL confidence
        REAL latency_ms
        TEXT notes
    }
```

---

## 5. Experimental Results & Quantitative Evaluation

### 5.1 Stage 2 Plate Detector — EALPR Test Set Evaluation (`Training/egyptian-car-plates-yolov8-fine-tuned.ipynb`)
Evaluated on the held-out **204-image Test Split** (`209` ground-truth Egyptian plate instances) at `imgsz=640`:

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **mAP@50** | **0.9950 (99.50%)** | Near-perfect plate localization at IoU ≥ 0.50 |
| **mAP@50-95** | **0.8897 (88.97%)** | Tight bounding-box alignment across strict IoU thresholds |
| **Precision** | **1.0000 (100.00%)** | Zero false-positive plate detections on test split |
| **Recall** | **0.9894 (98.94%)** | Missed < 1.1% of instances across 209 plates |
| **Mean IoU (Test Set)** | **0.9088** | Computed across all 204 test images (`0` missed images) |
| **Median IoU (Test Set)** | **0.9226** | Exceeds 0.92 overlap with ground-truth boxes |
| **IoU ≥ 0.75 Rate** | **99.0% (202/204)** | High-precision crop quality for downstream OCR |
| **GPU Inference Speed (T4)** | **5.5 ms / image** | Plus `3.0 ms` preprocess, `1.1 ms` postprocess |

Training and validation loss/metric trajectories (`train/box_loss`, `val/box_loss`, `mAP50`, `mAP50-95`) are recorded in `docs/results.png`.

### 5.2 Local Runtime Latency & Normalization Benchmark (`docs/benchmark_results.json`)
Measured directly on the target Windows execution machine (`CPU`, `torch 2.9.1+cpu`, `CUDA available: False`) via `scripts/evaluate_pipeline.py`:

| Benchmark Metric | Measured Value |
| :--- | :---: |
| **Egyptian Arabic Normalization Suite** | **15 / 15 passed (100.0%)** |
| **Stage 1 Vehicle Detection (`yolov8n.pt`)** | **158.78 ms** |
| **HSV Emergency Heuristic (`evaluate_emergency_details`)** | **0.60 ms** |
| **Stage 2 Plate Localization (`egyptian_plate_yolov8n.pt`)** | **136.49 ms** |
| **Stage 3 EasyOCR (`ar`) + CLAHE Preprocessing** | **5,596.57 ms** |
| **Emergency Bypass End-to-End Perception** | **159.38 ms** |
| **Full LPR End-to-End Perception (CPU)** | **5,891.85 ms** |
| **Emergency Bypass Speedup Factor** | **36.97× faster than Full LPR** |
| **Demo Plate OCR (`resident_plate_zain.jpg`)** | **`"ا ب ج ١٢٣"` (conf `0.7486` → `OPEN`)** |

> **Key Architectural Finding:** Stage 3 EasyOCR accounts for **94.99%** of total CPU inference time (`5,596.57 ms` out of `5,891.85 ms`). This empirical measurement directly validates two core architectural decisions in SafeGate AI: (1) **Zero-Latency Emergency Bypass** achieves a **36.97× speedup** by short-circuiting prior to OCR, and (2) **Frame-Interval OCR Throttling** (`--ocr-interval 10`) keeps the live OpenCV HUD smooth while running lightweight YOLO tracking in the background.

### 5.3 Automated Verification Suite (`pytest`)
All **28 unit and integration tests** across 5 test modules pass (`28 passed in 5.01s`):
- `tests/test_repository.py`: Legacy DB column migration, Resident CRUD & auto-normalization, Visitor pass expiry/revocation, Levenshtein lookup, 5-thread concurrent SQLite write stress test.
- `tests/test_plate_utils_and_ocr.py`: 8 parameterized Arabic normalization cases, header word detection, Levenshtein distance, upscaling/thresholding, mocked RTL/LTR EasyOCR parsing & adaptive-threshold fallback.
- `tests/test_detector_and_pipeline.py`: Dual-beacon and white-vehicle HSV emergency heuristics, bbox coordinate translation, emergency OCR skip, close-up plate fallback.
- `tests/test_access_controller.py`: Strategy dispatch across Emergency, Resident (exact & fuzzy), Visitor Pass, Unknown Deny, and Manual Override.
- `tests/test_live_monitor.py`: 5-second per-plate cooldown DB deduplication, OCR interval gating, Arabic RTL HUD rendering via `arabic-reshaper` + `python-bidi`, snapshot persistence.

---

## 6. User Interfaces & Operations Guide

### 6.1 Streamlit Admin, Live Camera & AI Explainability Dashboard (`src/ui/app.py`)
Launch via:
```bash
python main.py --dashboard
# or: streamlit run src/ui/app.py
```
Features 4 interactive tabs backed exclusively by real SQLite records (`data/safegate.db`):
1. **Live Camera & AI Inspector:** Choose **Live Webcam / IP Camera** (auto-probing local webcams via DirectShow or entering a mobile IP/RTSP URL) or **Upload Vehicle / Plate Image** to watch real-time annotated video, live pipeline stage transitions (Stage 1 Vehicle/Emergency → Stage 2 Plate Localization → Stage 3 Arabic OCR), stage-by-stage latency, cropped/CLAHE plates, and live database log updates.
2. **Residents & Visitors:** Full CRUD directory for real compound residents (with live Egyptian Arabic normalization preview) and time-limited temporary visitor passes with instant revocation.
3. **Access Logs & Analytics:** Filterable audit table, log reset controls, CSV export, Plotly outcome distribution chart, and per-strategy latency comparison.
4. **Model Evaluation & Architecture:** Training curves (`docs/results.png`), EALPR test metrics, and live benchmark results from `docs/benchmark_results.json`.

### 6.2 Real-Time Live Gate Monitor (`src/ui/live_monitor.py`)
```bash
python main.py --source 0                        # Local webcam
python main.py --source http://192.168.1.15:8080/video --ocr-interval 10 --cooldown 5.0
python main.py --image data/test_images/resident_plate_zain.jpg --fuzzy 1
python main.py --simulate                         # Offline DB integration test
```
Keyboard hotkeys inside the live OpenCV window: `[S]` Save HUD snapshot (`logs/snapshots/`), `[O]` Manual Gate Open override, `[Q]` Quit cleanly.

---

## 7. Limitations & Future Work

1. **Dedicated Emergency Vehicle Training:** Replace/augment the HSV roof-beacon heuristic with a multi-class YOLOv8 model fine-tuned on Egyptian ambulances, police cruisers, and fire trucks to eliminate false positives from red/blue LED billboards or reflections.
2. **Lightweight Custom Arabic CRNN / ONNX Deployment:** EasyOCR's general Arabic model (`~5.6s` on CPU) is sensitive to synthetic/stylized fonts and dominates CPU latency. Replacing EasyOCR with a specialized 13-character + 10-digit Egyptian plate CRNN/LPRNet exported to **ONNX Runtime / TensorRT** (alongside the already-exported ONNX YOLOv8 weights) will drop full-pipeline CPU latency below `250 ms`.
3. **Hardware Barrier Actuation:** Connect `GateController._execute_gate_action()` to a GPIO/Modbus/MQTT relay module (e.g., Raspberry Pi or ESP32) with inductive loop sensor triggers and physical gate status feedback.
4. **Privacy & Security Hardening:** Add role-based authentication to the Streamlit dashboard, TLS encryption for RTSP camera streams, and configurable snapshot retention policies.

---

## 8. Graduation Defense Committee Q&A Guide

1. **Q: Why use a Two-Stage YOLO pipeline instead of passing the whole image directly to EasyOCR?**  
   **A:** Running CRAFT + CRNN on a full 1080p frame wastes seconds scanning trees, asphalt, and vehicle grilles, generating false text detections. Stage 1 (`yolov8n.pt`) isolates vehicles, and Stage 2 (`egyptian_plate_yolov8n.pt`, **99.50% mAP@50**) produces a tight plate crop (**0.9088 Mean IoU**), reducing background clutter and improving both accuracy and throughput.

2. **Q: Why did you disable vertical flip (`flipud=0.0`) during YOLOv8 training while keeping `mosaic=1.0` and `degrees=5.0`?**  
   **A:** Vehicles at a gate never drive upside down, so vertical flipping introduces unrealistic spatial priors and can confuse top-banner `"مصر"` positioning. Small rotations (`±5°`), scaling (`0.5`), and HSV jitter realistically model angled camera mounts and day/night lighting.

3. **Q: How do you guarantee emergency vehicles are never delayed by OCR or database queries?**  
   **A:** `VehicleDetector` evaluates emergency class labels and HSV roof-beacon ratios right inside Stage 1. When `is_emergency=True`, `PerceptionPipeline` short-circuits immediately—skipping Stage 2 and Stage 3—and `EmergencyPriorityStrategy` returns `OPEN` before writing the audit record, yielding a **36.97× speedup** on CPU (`159.38 ms` vs `5,891.85 ms`).

4. **Q: How do you handle the `"مصر"` / `"EGYPT"` strip and Arabic Unicode inconsistencies?**  
   **A:** `plate_utils.py` removes diacritics/tatweel, unifies alef/yeh/teh variants, converts Western and Persian numerals to Arabic-Indic (`٠-٩`), strips known Egyptian header tokens (`مصر`, `ملاكي`, etc.), drops top-strip-only OCR boxes (`cy < 0.28H`), and sorts letters RTL and digits LTR.

5. **Q: How does the system avoid freezing the live video UI or flooding SQLite when a car waits at the gate?**  
   **A:** `LiveGateMonitor` runs inference on a dedicated background thread using a single latest-frame slot (dropping stale frames), throttles OCR to every `N` frames (`--ocr-interval 10`), uses `RLock` + SQLite WAL mode (`check_same_thread=False`) for safe concurrent DB access, and debounces duplicate decisions per plate with a 5-second cooldown timer.
