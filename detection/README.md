# Traffic Sign Detection System from Scratch (GTSDB)

A modular, single-stage, **anchor-free** traffic sign detection system built from scratch in **PyTorch** for the **German Traffic Sign Detection Benchmark (GTSDB)** (`TrainIJCNN2013`).

The detector outputs:
- **Bounding boxes** `(x1, y1, x2, y2)` in original image pixel coordinates (`1360 x 800`).
- **Class labels** across the 4 official GTSDB categories: `Prohibitory`, `Danger`, `Mandatory`, and `Other`.
- **Confidence scores** in `[0, 1]`.

---

## 1. Dataset Inspection & Findings (`data_gtsdb/`)

Before writing preprocessing code, we inspected the actual extracted GTSDB archive (`ReadMe.txt`, `gt.txt`, and `00000.ppm`–`00599.ppm`):

- **Images**: `600` natural road-scene images in uncompressed RGB `.ppm` format, all `1360 x 800` pixels (aspect ratio `1.70`).
  - `506` scenes contain `1–6` traffic signs; `94` scenes are pure background (no signs), useful for training low false-positive rates.
- **Annotations (`gt.txt`)**: Semicolon-separated format `#ImgNo#.ppm;#leftCol#;#topRow#;#rightCol#;#bottomRow#;#ClassID#`.
  - Contains `852` raw lines, including **1 exact duplicate row** (`00340.ppm;827;543;851;567;14`), leaving **`851` unique ground-truth boxes**.
- **Scale & Geometry**:
  - Box widths: `16 px` to `127 px` (median `38 px`).
  - Box heights: `16 px` to `128 px` (median `37 px`).
  - Under standard COCO scale thresholds, **37.0% are small (`< 32² px`)**, **59.0% are medium (`32²–96² px`)**, and only **4.0% are large (`>= 96² px`)**.
  - Nearly square aspect ratios (`median w/h = 1.00`, range `0.59–1.27`).
- **Category Distribution (851 unique signs)**:
  - `Prohibitory` (IDs `0–5, 7–10, 15, 16`): `396` boxes
  - `Other` (IDs `6, 12–14, 17, 32, 41, 42`): `185` boxes
  - `Danger` (IDs `11, 18–31`): `156` boxes
  - `Mandatory` (IDs `33–40`): `114` boxes

---

## 2. Selected Architecture: `TrafficSignCenterNet` (ResNet-18 + Stride-4 FPN + Decoupled Keypoint Heads)

### Why This Architecture Fits GTSDB
1. **High-Resolution Stride-4 Feature Map for Small Signs**: Classical single-scale detectors operating at stride 16 or 32 collapse a `16x16` traffic sign into `< 1` feature cell. By fusing multi-scale features up to **stride 4 (`P2`)**, even the smallest signs span multiple grid cells with sharp spatial localization and semantic context from deeper layers.
2. **Anchor-Free Simplicity & Data Efficiency**: With only `600` images (`480` train / `120` val), two-stage detectors (Faster R-CNN with RPN + RoIAlign) or multi-scale anchor grids (RetinaNet/YOLOv3 with tens of thousands of anchors and IoU-threshold tuning) add unnecessary hyperparameter fragility. Representing each sign by its **center point** eliminates anchor boxes altogether.
3. **Fast & Lightweight**: Total parameter count is **`11.46M`**, supporting automatic **CUDA + FP16 AMP** acceleration on GPUs as well as fast inference on CPU.

### Main Components
- **Backbone (`ResNet18Backbone` in `src/model.py`)**: Extracts pyramid stages `C2` (stride 4, 64ch), `C3` (stride 8, 128ch), `C4` (stride 16, 256ch), and `C5` (stride 32, 512ch), initialized with ImageNet weights to prevent overfitting on 480 training scenes.
- **Neck (`LightweightFPN` in `src/model.py`)**: Top-down Feature Pyramid Network with `1x1` lateral projections, bilinear upsampling, and `3x3` Conv-BN-ReLU smoothing layers (`P5 -> P4 -> P3 -> P2`), producing a `64`-channel stride-4 feature map.
- **Decoupled Detection Heads (`CenterNetHeads` in `src/model.py`)**:
  1. **Center Heatmap Head (`hm_logits`, `4` channels)**: Predicts per-class center probability `P = sigmoid(hm_logits)` in `(0, 1)`. Local `3x3` max-pooling peaks give both the **class label** and **confidence score**.
  2. **Box Size Head (`wh`, `2` channels)**: Regresses `(w, h)` in stride-4 grid units at each detected center.
  3. **Sub-Pixel Offset Head (`off`, `2` channels)**: Regresses `(dx, dy)` in `[0, 1)` to recover fractional coordinates lost when quantizing image coordinates by stride 4.

### Loss Functions (`src/loss.py`)
- **Heatmap Loss**: Penalty-reduced pixelwise logistic **Focal Loss** (`alpha=2, beta=4`) over 2D Gaussian-smoothed ground-truth center targets (with adaptive IoU-based Gaussian radius).
- **Size & Offset Losses**: Masked **L1 Regression Loss** evaluated strictly at ground-truth center indices (`L = 1.0 * L_hm + 0.1 * L_wh + 1.0 * L_off`).

---

## 3. Project Structure

```text
detection/
├── colab_train_detection.ipynb  # Standalone + modular Google Colab GPU training & evaluation notebook
├── requirements.txt
├── src/
│   ├── config.py        # Hyperparameters, Colab detection, paths, and GTSDB 43 -> 4 category mapping
│   ├── colab_utils.py   # Google Drive mount, GTSDB auto-download/extract to Colab SSD, Colab config
│   ├── preprocess.py    # Parses raw gt.txt, removes duplicates, creates stratified 80/20 JSON split
│   ├── dataset.py       # PyTorch Dataset, portable image resolution, sign-safe augmentations
│   ├── model.py         # ResNet18Backbone + LightweightFPN + CenterNetHeads
│   ├── loss.py          # FP32-safe Modified Focal Loss + Masked L1 regression losses under CUDA AMP
│   ├── metrics.py       # Peak decoding, class-aware NMS, IoU, COCO 101-pt mAP@0.5 & mAP@0.5:0.95
│   ├── train.py         # Training loop (CUDA + AMP, AdamW, warmup + cosine LR, checkpoint resume)
│   ├── evaluate.py      # Reloads saved weights, computes metrics, renders val predictions vs GT
│   ├── infer.py         # Runs detection on new images/folders, exports predictions.json + PNGs
│   └── visualize.py     # Bounding-box + confidence overlays and inline-compatible curve plots
├── data/processed/      # Generated train.json, val.json, dataset_stats.json
├── checkpoints/         # Saved model checkpoints (best_detector.pt, last_detector.pt)
└── outputs/             # Training curves, evaluation report, and annotated image visualizations
```

---

## 4. Training on Google Colab (Recommended)

### Option A: Upload `colab_train_detection.ipynb` directly (Standalone)
1. Open [Google Colab](https://colab.research.google.com/) and upload **`colab_train_detection.ipynb`** (you only need to upload this single `.ipynb` file — it automatically bootstraps `src/` if not already present).
2. Select **Runtime → Change runtime type → Hardware accelerator: `T4 GPU`**.
3. Run all cells (**Runtime → Run all**):
   - Mounts Google Drive (`MyDrive/IT4653_Traffic_Sign_Detection`) to persist `checkpoints/` (`best_detector.pt`, `last_detector.pt`) and `outputs/`, with automatic resume if a Colab session disconnects.
   - Automatically downloads & extracts `TrainIJCNN2013.zip` onto Colab's fast local SSD (`/content/gtsdb_workspace/data_gtsdb`) for maximum `DataLoader` speed (or reuses `TrainIJCNN2013.zip` from Google Drive if present).
   - Trains `TrafficSignCenterNet` at `816x480` (`batch_size=16`, `epochs=45`, CUDA FP16 AMP) in ~3–4 minutes on a T4 GPU, then evaluates `mAP@0.5` / `mAP@0.5:0.95` and renders visualizations inline.

### Option B: Run CLI directly inside Colab (via GitHub clone or Google Drive)
```bash
# Train on Colab GPU with raw data on fast /content SSD and checkpoints saved to Google Drive
!python -m src.train \
    --auto-download \
    --raw-data-dir /content/gtsdb_workspace/data_gtsdb \
    --processed-dir /content/gtsdb_workspace/data/processed \
    --checkpoint-dir /content/drive/MyDrive/IT4653_Traffic_Sign_Detection/checkpoints \
    --output-dir /content/drive/MyDrive/IT4653_Traffic_Sign_Detection/outputs \
    --epochs 45 --batch-size 16 --input-width 816 --input-height 480 --device cuda

# Resume after a Colab timeout
!python -m src.train \
    --raw-data-dir /content/gtsdb_workspace/data_gtsdb \
    --processed-dir /content/gtsdb_workspace/data/processed \
    --checkpoint-dir /content/drive/MyDrive/IT4653_Traffic_Sign_Detection/checkpoints \
    --output-dir /content/drive/MyDrive/IT4653_Traffic_Sign_Detection/outputs \
    --resume /content/drive/MyDrive/IT4653_Traffic_Sign_Detection/checkpoints/last_detector.pt
```

---

## 5. Local CLI Usage

Activate the workspace virtual environment (`.venv`):

```bash
# 1. Convert raw GTSDB annotations & generate stratified train/val manifests
.venv/bin/python -m src.preprocess

# 2. Train the detector (automatically uses CUDA + AMP if available, else CPU)
.venv/bin/python -m src.train --epochs 45 --batch-size 16 --lr 0.0005 --device auto

# 3. Evaluate saved checkpoint (Precision, Recall, mAP@0.5, mAP@0.5:0.95 + visualizations)
.venv/bin/python -m src.evaluate --checkpoint checkpoints/best_detector.pt --conf-threshold 0.30

# 4. Run inference on new images or a directory of images
.venv/bin/python -m src.infer \
    --checkpoint checkpoints/best_detector.pt \
    --input data_gtsdb/00001.ppm \
    --output-dir outputs/inference \
    --conf-threshold 0.30
```
