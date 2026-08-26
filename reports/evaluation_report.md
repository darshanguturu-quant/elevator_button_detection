# Evaluation Report

**Run Provenance:**
* **Model Checkpoint:** `models/best.pt` (Fine-tuned from `yolov8n.pt`, training run `elevator_button_yolov8n-2`, best checkpoint at Epoch 14/15).
* **Dataset Split:** Roboflow Universe Elevator Dataset (`yoloocr-nkrtb/elevator-vcdce-ulxwv`, v1), prepared via `prepare_dataset.py` into single-class `0: button`.
* **Evaluation Date:** 2026-08-26

---

## Detection

Evaluated on the held-out test split (**38 test images**, **237 button instances**).

| Field | Result |
|---|---:|
| **Precision:** | **0.9948 (99.48%)** |
| **Recall:** | **0.9620 (96.20%)** |
| **mAP@50:** | **0.9745 (97.45%)** |
| **mAP@50:95:** | **0.7493 (74.93%)** |
| **Inference latency:** | **54.62 ms / image** (18.31 FPS) |

### Additional Detection Operating Point Details:
* **Runtime Detection Recall (`conf=0.25`, `IoU=0.45`):** **97.05% (230 / 237 buttons localized with $\text{IoU} \ge 0.50$)**.
* **Validation Parameters:** Confidence threshold = `0.001`, NMS IoU = `0.70` (standard for full PR curve integration).
* **Latency Benchmark Conditions:** 50 iterations, batch size 1, $640 \times 640$ resolution, 5 warm-up iterations excluded, 12th Gen Intel Core i7-12650H CPU.
* **Missed Detections:** Exactly 7 buttons were missed at runtime ($\text{IoU} < 0.50$), all on a single severely underexposed panel (`IMG-20241113-WA0034`).

---

## OCR Report:

Evaluated across button crops from the held-out test split.

| Field | Result |
|---|---:|
| **Number of buttons evaluated:** | **237** |
| **Correctly recognized:** | **90** |
| **Incorrectly recognized:** | **147** |
| **OCR accuracy:** | **37.97%** |

### Additional Pipeline OCR Details:
* **Pipeline OCR Accuracy (Detector's Predicted Crops):** **38.70% (89 / 230)** evaluated on 230 detected crops (89 correct, 141 incorrect).
* **Exact OCR Match Criterion:** Case-insensitive exact string match after token cleaning and digit normalization (`O` $\to$ `0`, `I`/`L` $\to$ `1`), i.e. `cleaned_pred_text == ground_truth_label.upper()`.
* **Oracle vs. Pipeline Reconciliation:** On the matched 230-button subset, Oracle accuracy on ground-truth crops is **39.13% (90/230)** vs. Pipeline accuracy of **38.70% (89/230)**.

---

## End-to-end Report:

True end-to-end evaluation: Full panel image input $\to$ YOLO detection $\to$ crop conditioning $\to$ EasyOCR $\to$ floor selection $\to$ pixel bounding box output.

| Field | Result |
|---|---:|
| **Correct floor identification:** | **87** |
| **Total test cases:** | **237** |
| **Accuracy:** | **36.71%** |

### Exact End-to-End Match Criteria:
A query `(image, target_floor)` is counted as **correct** if and only if:
1. The pipeline returns a button candidate matching the target floor string (`normalized(selected.text) == target_floor`).
2. The predicted bounding box spatially matches the ground-truth target button with **$\text{IoU} \ge 0.50$** on the test image.

---

## Error-Attribution Breakdown (150 Total Failures)

| Failure Stage | Count | Percentage | Description |
|---|:---:|:---:|---|
| **(a) Detection Failure (Missed Button)** | 7 | **4.67%** | YOLOv8n failed to propose a bounding box with $\text{IoU} \ge 0.50$ (all 7 on dark panel `WA0034`). |
| **(b) OCR Misread (Text Failure)** | 138 | **92.00%** | The detector localized the button, but EasyOCR failed on the text due to glare/LED fonts. |
| **(c) Floor Selection Logic Failure** | 0 | **0.00%** | When detection and OCR were correct on a single candidate, selector never chose the wrong candidate. |
| **(d) False Positive Misalignment** | 5 | **3.33%** | An adjacent/duplicate button was chosen, yielding $\text{IoU} < 0.50$ with the target. |

### Mathematical Bridging Formula:
$$\mathbf{87\text{ (E2E Successes)} + 2\text{ (Preempted Correct Reads)} = 89\text{ Ground-Truth Crops Correctly Read by Pipeline}}$$

---

## Test Protocol & Provenance

1. **Detection Evaluation:** Computed on the 38 held-out test panel images using standard COCO/PASCAL VOC mAP evaluation protocol via Ultralytics.
2. **Oracle vs. Pipeline OCR:**
   * *Oracle OCR (37.97%):* Evaluated using ground-truth crop coordinates to isolate OCR performance independently of detector error.
   * *True End-to-End (36.71%):* Evaluated on YOLO's actual predicted bounding boxes without any oracle assistance.
3. **No Fabrication:** All metrics in this report were directly computed from live test runs on the repository's test split and model weights.
