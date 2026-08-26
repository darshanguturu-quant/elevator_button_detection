# PRD: Elevator Button Detection, OCR & Floor Recognition Pipeline

**Document type:** Product / Technical Requirements Document (Autonomous Build Execution)  
**Author:** Darshan  
**Status:** Ready for execution  

---

## 1. Purpose & Context

This PRD operationalizes an end-to-end AI perception pipeline for elevator panel perception. Given:
1. An input elevator panel image (arbitrary resolution, lighting, perspective, and button layout).
2. A requested target floor identity (e.g., `27`, `B1`, `G`, `LG`, `-1`, `PH`).

The system detects all button candidates, crops and pre-processes each button region, extracts and normalizes the alphanumeric text via OCR, resolves the target floor using spatial and confidence heuristics, and outputs the bounding box, center pixel coordinates, confidence score, and visual artifacts.

**Non-negotiable constraints:**
- Custom fine-tuned **YOLOv8n** detector trained on single-class `button`.
- Using an existing pretrained elevator-button detector without fine-tuning is disallowed.
- OCR **must** be executed per-crop (not on the full panel).
- Fully reproducible pipeline with zero hardcoded/fabricated metrics.

---

## 2. Goals & Non-Goals

### 2.1 Goals
1. **Button Detection:** High-recall, robust detection of all button instances on varied panel materials (brushed metal, reflective plastic, backlit panels).
2. **Preprocessing & OCR:** Robust text extraction handling both positive and negative polarity text, illumination glare, and low-resolution crops.
3. **Symbol & Text Normalization:** Parse numbers, basements (`B1`, `B2`), ground (`G`, `GF`, `LG`), penthouse (`PH`), and strip non-floor artifacts (Braille, stars `★`, floor indicators).
4. **Target Floor Resolution:** Deterministic mapping from input query to best-matching button candidate with structured JSON output and error reporting.
5. **Visual Output:** Bounding box and text overlay visualization for verification and debugging.
6. **Quantitative Evaluation:** Full benchmark suite covering Object Detection (P, R, mAP@50, mAP@50:95), OCR (Exact Match, CER), and End-to-End pipeline accuracy on held-out panels.
7. **Production Code Quality:** Modular, clean, documented repository with programmatic Python API and CLI entry points.

### 2.2 Non-Goals
- Real-time mobile/embedded edge deployment (ONNX/TensorRT optimization is future scope).
- Handling non-elevator control interfaces (intercoms, vending machines, ATMs).
- Multi-language scripts beyond standard Latin alphanumeric characters.
- Beating SOTA — the bar is a correctly-reasoned, working, evaluated pipeline.

---

## 3. Success Criteria (Definition of Done)

| Area | Quantitative / Qualitative Target | Verification Method |
|---|---|---|
| **Detection Quality** | mAP@50 $\ge 0.85$, Recall $\ge 0.90$ on test set | `eval/eval_detection.py` |
| **Detection Latency** | $< 35\text{ ms}$ on GPU (or $< 120\text{ ms}$ on modern CPU) | Benchmark script across 50 iterations |
| **OCR Accuracy** | Exact Match Accuracy $\ge 85\%$ on clean crops | `eval/eval_ocr.py` |
| **End-to-End Accuracy** | Top-1 target floor localization $\ge 80\%$ on held-out panels | `eval/eval_end_to_end.py` |
| **Robust Failure Handling** | Clean failure JSON when floor is missing; no unhandled crashes | Automated test suite on negative test cases |
| **Code Reproducibility** | One-command setup & execution via `requirements.txt` | Clean virtualenv validation |

---

## 4. End-to-End System Architecture

```
                    ┌───────────────────────────┐
                    │     Input Panel Image     │
                    │   (RGB, any resolution)   │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │    YOLOv8n Button Model   │ ──► Raw BBoxes: [x1, y1, x2, y2], conf
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │ Bounding Box Post-Filter  │ ──► Padding (10-15%), aspect ratio check,
                    │   & Crop Preprocessing    │     CLAHE / Polarity Inversion / Upscaling
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │        OCR Engine         │ ──► Raw Text Strings + OCR Confidences
                    │    (EasyOCR / PaddleOCR)  │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │  Text Normalization &     │ ──► Regex parsing, character correction
                    │   Non-Floor Filtering     │     (e.g., O->0, discard <|>, Alarm)
                    └─────────────┬─────────────┘
                                  │
                                  ▼
 ┌──────────────┐   ┌───────────────────────────┐
 │ Target Floor │──►│  Floor Selector & Spatial │ ──► Combined Score = Det_Conf * OCR_Conf
 │ (e.g., "B1") │   │   Disambiguation Engine   │     (+ Grid sanity check)
 └──────────────┘   └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │  Structured Output Engine │ ──► Return JSON + Optional Visual Overlay
                    └───────────────────────────┘
```

**Design Principle:** Decoupled modules (`src/detector.py`, `src/ocr.py`, `src/floor_selector.py`, `src/visualizer.py`) allowing independent unit testing, benchmarking, and component replacement.

---

## 5. Dataset Engineering & Preparation

### 5.1 Dataset Sourcing
1. **Roboflow Universe "Elevator" Datasets** (e.g., `yoloocr-nkrtb/elevator-vcdce-ulxwv`).
2. **Academic & Sourced Datasets**: Panels with diverse lighting, materials, languages, and layouts.
3. **Held-Out Test Set**: Minimum 50 images of elevator panels never seen during training/validation.

### 5.2 Multi-Class Remapping Logic (`prepare_dataset.py`)
Public datasets often contain disparate classes (`0: 1`, `1: 2`, `...`, `15: alarm`, `16: door_open`, `17: button`).
The dataset preparation script must:
1. Parse incoming `data.yaml`.
2. Map all button-like bounding boxes to a single unified class: `0: button`.
3. Drop non-button labels (panel housings, decorative borders, display screens).
4. Save standardized YOLO annotations (`0 x_center y_center width height`).

### 5.3 Augmentation Strategy
- **Safe Augmentations:** Mosaic, HSV color jitter (metal reflections, backlight variance), slight scaling ($0.8 - 1.2$), rotation ($\pm 10^\circ$), Gaussian blur.
- **Prohibited Augmentations:** Vertical or horizontal flipping (strictly prohibited as flips invert digits like `6`/`9` and text polarity, corrupting OCR label semantics).

---

## 6. YOLOv8 Button Detection Specification

### 6.1 Model Architecture & Configuration
- Base model: `yolov8n.pt` fine-tuned on custom button dataset.
- Classes: `0: button` (single class).
- Input resolution: $640 \times 640$ (letterboxed with preserved aspect ratio).
- Training hyperparameters:
  - Epochs: $100 - 150$ with early stopping (patience = 20).
  - Batch size: $16 - 32$ (GPU) or $8$ (CPU).
  - Optimizer: `AdamW` or `SGD` (Ultralytics `auto`).
  - Loss weights: Standard YOLOv8 box/cls/dfl defaults.

### 6.2 Inference Post-Processing (`src/detector.py`)
- **Confidence Threshold:** Default `0.25` (configurable `0.10 - 0.90`).
- **NMS IoU Threshold:** `0.45` to eliminate duplicate/overlapping boxes.
- **Aspect Ratio Filter:** Reject bboxes with extreme aspect ratios ($\text{aspect\_ratio} > 3.5$ or $< 0.28$) that represent panel trim or keyhole slots rather than buttons.

---

## 7. Button Crop Preprocessing & OCR Pipeline

### 7.1 Preprocessing Pipeline (`src/ocr.py`)
Each button crop undergoes conditioning prior to OCR:
1. **Bounding Box Padding:** Expand crop coordinates by $10\% - 15\%$ on all four sides (clamped to image boundaries) to ensure characters are not clipped.
2. **Super-Resolution / Upscaling:** Small crops ($\min(w, h) < 64\text{ px}$) are upscaled via bicubic interpolation by $2\times - 4\times$.
3. **Contrast Normalization & CLAHE:** Grayscale conversion + Contrast Limited Adaptive Histogram Equalization to neutralize glare on metallic panels.
4. **Dual-Polarity Inversion Check:**
   - Elevator buttons feature both light-on-dark (backlit) and dark-on-light (etched) text.
   - Run OCR on the processed crop. If OCR confidence $< 0.70$, invert the image (`255 - crop`) and evaluate OCR on the inverted crop.
   - Retain the crop candidate yielding higher OCR confidence.

### 7.2 Text Normalization & Symbol Cleansing
- **Character Correction Matrix (Context-Aware):**
  - `O`/`o` $\to$ `0` (e.g., `1O` $\to$ `10`)
  - `I`/`l`/`|` $\to$ `1` (e.g., `l2` $\to$ `12`)
  - `S`/`s` $\to$ `5` (e.g., `S` $\to$ `5` in numeric contexts)
  - `B` $\to$ `8` (only if not preceded/followed by basement identifiers like `B1`, `B2`)
- **Prefix / Suffix Stripping:** Strip decoration artifacts: `*`, `★`, `▲`, `▼`, `#`, `F`, `FL`, `.`
- **Basement & Ground Canonical Mapping:**
  - `-1`, `B1`, `BASEMENT 1`, `B-1` $\to$ `"B1"`
  - `-2`, `B2`, `BASEMENT 2` $\to$ `"B2"`
  - `0`, `G`, `GF`, `GROUND`, `LG` $\to$ `"G"` / `"LG"`
  - `PH`, `PENTHOUSE` $\to$ `"PH"`
- **Non-Floor Control Exclusion:** Discard non-floor symbols:
  - Door controls: `<|>`, `>|<`, `|<|`, `|>|`, `OPEN`, `CLOSE`
  - Emergency / Service: `ALARM`, `STOP`, `FAN`, `LIGHT`, `HELP`, `PHONE`, `BELL`
  - Braille-only noise: Isolated punctuation clusters like `...`, `:::`, `...`

---

## 8. Floor Selection & Spatial Resolution Logic

### 8.1 Matching Strategy (`src/floor_selector.py`)
Given detected candidates $C = \{c_1, c_2, \dots, c_n\}$ where $c_i = (\text{bbox}_i, \text{det\_conf}_i, \text{ocr\_text}_i, \text{ocr\_conf}_i)$:

1. **Target Normalization:** Standardize user input `target_floor` (e.g., `-1`, `"b1"`, `27`) to canonical key (`"B1"`, `"27"`).
2. **Exact Matching:** Identify all candidates where $\text{normalized}(\text{ocr\_text}_i) == \text{target\_key}$.
3. **Scoring Function:** For matched candidates, compute combined confidence:
   $$\text{Combined Score}_i = \text{det\_conf}_i \times \text{ocr\_conf}_i$$
4. **Fuzzy Fallback:** If no exact match:
   - Compute Levenshtein distance against normalized floor strings.
   - If a single candidate matches with edit distance $\le 1$ and $\text{ocr\_conf} \ge 0.60$, accept with `"match_type": "fuzzy"`.
5. **Spatial Consistency (Disambiguation):**
   - When multiple candidates match or ambiguity exists, verify monotonic layout: lower floor numbers must be physically lower in the image (higher $y$-coordinate) than higher floor numbers.

---

## 9. Output Schemas & Programmatic / CLI Interfaces

### 9.1 Success JSON Schema
```json
{
  "status": "success",
  "target_floor": "27",
  "match_type": "exact",
  "button": {
    "text": "27",
    "raw_ocr_text": "27*",
    "bbox": [412, 328, 468, 382],
    "center": [440, 355],
    "detection_confidence": 0.942,
    "ocr_confidence": 0.915,
    "combined_score": 0.862
  },
  "total_buttons_detected": 18
}
```

### 9.2 Failure JSON Schema (Target Floor Not Found)
```json
{
  "status": "not_found",
  "target_floor": "99",
  "error_message": "Target floor not detected on panel",
  "total_buttons_detected": 18,
  "detected_floors": ["B1", "G", "1", "2", "3", "4", "5", "6", "7", "8"]
}
```

### 9.3 CLI Commands
```bash
# Query target floor on a panel image with visual output saved
python detect_floor.py --image examples/panel_1.jpg --floor 27 --save-viz

# Full panel inspection (dumps all detected buttons to JSON & image)
python inference.py --image examples/panel_1.jpg --output results/panel_1.json --visualize
```

### 9.4 Programmatic Python API
```python
from src.detector import ButtonDetector
from src.ocr import ButtonOCR
from src.floor_selector import FloorSelector

detector = ButtonDetector(weights_path="models/best.pt", conf_thresh=0.25)
ocr_engine = ButtonOCR()
selector = FloorSelector()

# End-to-end execution
boxes = detector.detect(image)
buttons = ocr_engine.process_crops(image, boxes)
result = selector.select_floor(buttons, target_floor="27")
```

---

## 10. Repository Structure

```
elevator_button_detection/
│
├── README.md                          # Full project documentation
├── requirements.txt                   # Frozen dependencies
├── prepare_dataset.py                 # Dataset remapping & filtering
├── train.py                           # YOLOv8n fine-tuning script
├── detect_floor.py                    # Target floor CLI entry point
├── inference.py                       # Full panel inspection & visualization
│
├── models/
│   └── best.pt                        # Trained YOLOv8n weights
│
├── src/
│   ├── __init__.py
│   ├── detector.py                    # YOLOv8 wrapper & NMS handling
│   ├── ocr.py                         # Preprocessing, OCR & normalization
│   ├── floor_selector.py              # Matching, scoring & spatial ranking
│   └── visualizer.py                  # Debug overlay & bounding box drawer
│
├── data/
│   ├── data.yaml                      # Dataset YAML
│   └── README.md                      # Provenance & license details
│
├── eval/
│   ├── eval_detection.py              # Detection benchmark (mAP, P, R, Latency)
│   ├── eval_ocr.py                    # OCR benchmark (Exact Match, CER)
│   ├── eval_end_to_end.py             # End-to-end pipeline benchmark
│   └── evaluation_report.md           # Measured benchmark results
│
└── examples/
    ├── sample_panel_1.jpg
    └── sample_panel_1_result.json
```

---

## 11. Evaluation Framework & Benchmark Specifications

### 11.1 Metrics Specification
1. **Object Detection (`eval/eval_detection.py`):**
   - Precision ($P$), Recall ($R$), mAP@50, mAP@50:95.
   - Mean inference latency (ms) & FPS over 50 consecutive runs.
2. **OCR Engine (`eval/eval_ocr.py`):**
   - Exact Match (EM) Accuracy ($\%$).
   - Character Error Rate (CER).
3. **End-to-End Pipeline (`eval/eval_end_to_end.py`):**
   - Top-1 Floor Localization Accuracy ($\%$).
   - Mean Localization Error (Euclidean pixel distance between predicted center and ground truth center).

### 11.2 Evaluation Report Format (`eval/evaluation_report.md`)
The evaluation report must document:
- Hardware specifications (GPU model, CPU cores, RAM, OS).
- Tabulated results for Detection, OCR, and End-to-End splits.
- Categorized error breakdown (Detection False Positives/Negatives, OCR misread, Ambiguous floor layout).

---

## 12. Known Limitations & Mitigation Strategies

| Limitation | Root Cause | Implemented / Planned Mitigation |
|---|---|---|
| Low-light / Glare degradation | Specular reflections on stainless steel | Grayscale CLAHE + Dual-polarity contrast inversion |
| Non-floor button false positives | Door `<|>`, Alarm, Braille detected as buttons | Regex exclusion list + non-floor symbol discard filters |
| Ambiguous floor labels (`1` vs `7`) | Low-resolution crops | Combined confidence score + Spatial height monotonic checks |
| Angled panel perspective | Skew distortion | Future work: Homography / 4-point perspective rectification |

---

## 13. Build Sequencing & Execution Milestones

```mermaid
flowchart TD
    M1[1. Dataset Sourcing & Filtering] --> M2[2. Train YOLOv8n Detector]
    M2 --> M3[3. OCR Conditioning & Normalizer]
    M3 --> M4[4. Floor Selector & Scoring Engine]
    M4 --> M5[5. Evaluation Suite Execution]
    M5 --> M6[6. Report Assembly & Deliverables Packaging]
```

1. **Milestone 1 (Dataset):** Run `prepare_dataset.py` to source, remap, and validate `data/`.
2. **Milestone 2 (Detector):** Fine-tune `yolov8n.pt` using `train.py` $\to$ save `models/best.pt`.
3. **Milestone 3 (OCR & Preprocessing):** Implement `src/ocr.py` with CLAHE, upscaling, inversion, and regex normalizers.
4. **Milestone 4 (Floor Selector & Visualizer):** Implement `src/floor_selector.py` and `src/visualizer.py` with CLI entry points.
5. **Milestone 5 (Evaluation Suite):** Run `eval/eval_detection.py`, `eval/eval_ocr.py`, `eval/eval_end_to_end.py`.
6. **Milestone 6 (Report & Verification):** Fill `eval/evaluation_report.md` with real benchmark numbers and verify clean environment installation.
