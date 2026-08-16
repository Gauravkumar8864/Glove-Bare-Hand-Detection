# Glove & Bare-Hand Detection

Real-time glove and bare-hand detection using an oriented bounding box (OBB) object detection model.

The project uses **YOLOv8n-OBB** to detect two classes:

- `gloves`
- `no-gloves`

The pipeline includes model inference, confidence-threshold analysis, error analysis, confusion-matrix evaluation, and inference benchmarking using Python.

---

## Highlights

- YOLOv8n-OBB object detection
- Oriented bounding boxes for hand detection
- Two-class glove compliance detection
- Held-out test evaluation
- Confidence-threshold analysis
- TP / FP / FN error analysis
- Confusion matrix
- JSON prediction reports
- Annotated image generation
- Python inference pipeline
- CPU/GPU-compatible Ultralytics inference
- Inference performance benchmarking

---

## Model

**Architecture:** YOLOv8n-OBB  
**Input size:** 640 × 640  
**Classes:** 2  
**Deployment confidence threshold:** 0.35

The model predicts oriented bounding boxes around detected hands and classifies them as either `gloves` or `no-gloves`.

---

## Dataset

The project uses an OBB-formatted dataset containing:

- Training images
- Validation images
- Held-out test images

The final evaluation uses a separate test set containing:

- **109 images**
- **102 annotated instances**
- 64 glove instances
- 38 no-glove instances

Background images are also included in the evaluation set.

---

## Model Performance

### Official YOLO Test Evaluation

| Metric | Overall |
|---|---:|
| Precision | **92.0%** |
| Recall | **96.1%** |
| mAP@50 | **97.0%** |
| mAP@50–95 | **79.9%** |

### Per-Class Performance

| Class | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| Gloves | 94.2% | 100.0% | 99.5% | 90.2% |
| No-gloves | 89.8% | 92.2% | 94.6% | 69.6% |

The `no-gloves` class is the more challenging class, particularly at stricter IoU thresholds.

---

## Confidence Threshold Analysis

Several confidence thresholds were evaluated on the same held-out test set.

| Confidence | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.25 | 66.22% | 96.08% | 78.40% |
| 0.35 | 77.78% | **96.08%** | 85.96% |
| 0.50 | **88.35%** | 89.22% | **88.78%** |
| 0.60 | 92.05% | 79.41% | 85.26% |
| 0.70 | 92.50% | 72.55% | 81.32% |

A confidence threshold of **0.35** was selected for deployment to prioritize detection coverage and maintain high recall.

At this threshold:

- True positives: **98**
- False positives: **28**
- False negatives: **4**
- Recall: **96.08%**
- Precision: **77.78%**
- F1-score: **85.96%**

---

## Confusion Matrix

The final threshold analysis shows:

| Actual / Predicted | Gloves | No-gloves | Background |
|---|---:|---:|---:|
| Gloves | **64** | 0 | 0 |
| No-gloves | 0 | **34** | 4 |
| Background | 19 | 9 | 0 |

At the selected threshold, all 64 ground-truth glove instances were detected.

The main source of error is false-positive detection on background regions.

---

## Inference Performance

Benchmark performed on the 109-image test set using 640 × 640 inputs.

| Metric | Result |
|---|---:|
| Model size | **6.10 MB** |
| Parameters | **3,077,609** |
| Preprocessing | 4.72 ms |
| Inference | 17.74 ms |
| Postprocessing | 4.79 ms |
| Total latency | **39.94 ms/image** |
| Median latency | **28.10 ms/image** |
| Throughput | **25.04 FPS** |

The benchmark was performed using the Python inference pipeline with the deployment confidence threshold of 0.35.

---

## Project Structure

```text
Glove-Bare-Hand-Detection/
│
├── inference/
│   ├── predict.py
│   ├── benchmark.py
│   ├── error_analysis.py
│   ├── threshold_analysis.py
│   └── confusion_matrix.py
│
├── models/
│   └── best.pt
│
├── input/
│   └── test images
│
├── output/
│   └── annotated predictions
│
├── results/
│   ├── predictions.json
│   ├── benchmark.json
│   ├── threshold_analysis/
│   ├── confusion_matrix/
│   └── error_analysis/
│
├── requirements.txt
├── .gitignore
└── README.md