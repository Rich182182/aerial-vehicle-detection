# Aerial Vehicle Detection (<500k Parameters)

Lightweight single-class (`vehicle`) aerial object detector trained on drone footage under a strict **<500,000 parameter** constraint for onboard deployment, evaluated separately across **0–200 m** and **200–400 m** slant ranges.

---

## 1. Data

Frames were sampled at **2 FPS** (`extract_step = round(fps / 2)`) from the Pexels aerial clips using `src/extract_frames.py` (185 training/validation frames and 112 held-out evaluation frames in total):

| Role | Clip ID | Source | Scene Description | Resolution | Sampled Frames |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Train A** | `train_A` | `pexels.com/video/8968356` | High-altitude highway interchange, continuous traffic | 1920×1080 | 39 |
| **Train B** | `train_B` | `pexels.com/video/5382494` | Rural highway, light traffic, parked vehicles | 1920×1080 | 63 |
| **Train C** | `train_C` | `pexels.com/video/8457857` | Multi-lane highway, close oblique view | 1920×1080 | 34 |
| **Train D** | `train_D` | `pexels.com/video/3405804` | Urban intersection, ascending drone, dense two-wheelers | 1920×1080 | 49 |
| **Eval 1** | `eval_1` | `pexels.com/video/32179597` | Low-altitude nadir city road (covers **0–200 m** only) | 1080×1920 | 62 |
| **Eval 2** | `eval_2` | Supplementary highway interchange clip | High-altitude highway interchange (covers **0–200 m** & **200–400 m**) | 1920×1080 | 50 |

**Key dataset decisions:**
* **Additional eval clip (`eval_2`, Rule 4):** The default eval clip (`32179597`) is a low-altitude nadir sequence where every vehicle exceeds `140 px` (`<40 m`), leaving zero instances in the `200–400 m` band. A high-altitude highway interchange clip (`eval_2`) was added so both distance bands are evaluated.
* **Trimming `eval_2` to 25 s:** The original ~50 s `eval_2` video was trimmed to its first 25 seconds (50 sampled frames at 2 FPS) to keep manual verification within the ~8-hour budget while preserving dense vehicle traffic across both `0–200 m` and `200–400 m` (total `eval` duration: `0.933 min` / `56.0 s`).
* **No external aerial datasets (Rule 3):** VisDrone, AU-AIR, UAVDT, and similar aerial datasets were strictly excluded.

---

## 2. Labels

1. **Teacher auto-labeling (Rule 2):** Initial proposals were generated with COCO-pretrained `yolo11x` (`imgsz=1920`, `conf=0.20`, `iou=0.50`, merging COCO classes `car`, `motorcycle`, `bus`, `truck` into class `0: vehicle`) via `src/auto_label.py`.
2. **Manual verification:** Every frame in `train` (185 frames) and `eval` (112 frames) was manually verified and corrected in **X-AnyLabeling**—adding missed small/distant vehicles and two-wheelers, removing false positives on pedestrians and road markings, and tightening bounding boxes.
3. **Correction statistics (`src/label_diff.py`, IoU ≥ 0.50 matching):**

| Split | Auto Boxes | Final GT Boxes | Added | Removed | Fixed (Box/Class) | Unchanged |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` (`train_A`–`D`) | 2,737 | 7,381 | 5,000 | 356 | 396 | 1,985 |
| `eval` (`eval_1`–`2`) | 149 | 2,023 | 1,880 | 6 | 26 | 117 |

### Verified Ground-Truth Showcase Videos

### Verified Ground-Truth Showcase Videos

| `train_A` (Interchange) | `train_B` (Rural Highway) |
| :---: | :---: |
| <video src="https://github.com/user-attachments/assets/6349ea14-81d5-400a-b671-e27b39456ad0" controls="controls" width="100%"></video> | <video src="https://github.com/user-attachments/assets/eee5acf2-18b9-4f13-a5a8-78227e6d2b74" controls="controls" width="100%"></video> |

| `train_C` (Highway Oblique) | `train_D` (Urban Intersection) |
| :---: | :---: |
| <video src="https://github.com/user-attachments/assets/2bc1cb34-578f-4719-a4ef-39edbc7f5024" controls="controls" width="100%"></video> | <video src="https://github.com/user-attachments/assets/a684c31c-3b27-4a2d-86e2-488e98868715" controls="controls" width="100%"></video> |

| `eval_1` (Nadir City Road) | `eval_2` (Highway Interchange) |
| :---: | :---: |
| <video src="https://github.com/user-attachments/assets/827a20bf-12c0-46cd-bc3a-11db47d74f77" controls="controls" width="100%"></video> | <video src="https://github.com/user-attachments/assets/cf7fb4e7-cf51-45f0-84fa-69d9cdb5a51b" controls="controls" width="100%"></video> |

---

## 3. Training

* **Architecture (<500k parameters, Rule 5):** Starting from `yolo11.yaml` (`nc: 1`), channel width was scaled down (`depth=0.33`, `width=0.10`, `max_channels=512` in `configs/yolo11n_sub500k.yaml`), reducing the model from ~2.58M (`yolo11n`) to **446,973 parameters** (`< 500,000`). Because channel widths differ from pretrained checkpoints, the detector was trained from scratch.
* **Strict `eval` isolation (Rule 1):** `eval_1` and `eval_2` were completely excluded from training, checkpoint selection, and confidence threshold tuning. Each training video (`train_A`–`D`) was split chronologically (`80%` train / `20%` internal validation: 147 train frames, 38 internal val frames with 1,730 instances) via `src/dataset.py`.
* **Training setup (`src/train.py`):** Trained on an NVIDIA RTX 3060 Laptop GPU (6 GB VRAM) for `100` epochs at `imgsz=1920`, `batch=4`, `AdamW` (`lr0=0.002`), `amp=True`, `patience=25`, with mosaic disabled for the final 15 epochs (`close_mosaic=15`). On the internal validation split, the model reached `Box(P)=0.540`, `R=0.425`, `mAP@0.5=0.424` (`mAP@0.5:0.95=0.162`).
* **Operating threshold selection:** Maximizing F1-score strictly on the internal validation split (`src/evaluate.py`) yielded `conf = 0.15` (`val F1 = 0.5104`).
* **What was intentionally skipped:** Leave-one-video-out K-fold cross-validation was skipped to stay within the ~8-hour budget and ship a single deterministic checkpoint; TensorRT `.engine` binaries were excluded from Git because they are GPU-architecture-specific.

---

## 4. Eval Setup

Since Pexels videos do not include camera telemetry, slant range $d$ is estimated via a pinhole camera model referenced to the long frame edge (`1920 px`) so landscape (`1920×1080`) and portrait (`1080×1920`) clips share identical focal geometry:

$$f_{\text{px}} = \frac{1920}{2 \tan(\text{FOV}/2)} \approx 1104.3\text{ px}, \qquad d = \frac{L_{\text{car}} \cdot f_{\text{px}}}{\max(w_{\text{px}}, h_{\text{px}})}$$

* **Assumptions:** Standard wide-angle drone optics ($\text{FOV} = 82^\circ$ along the `1920 px` edge) and average vehicle length $L_{\text{car}} = 4.5\text{ m}$. This sets range cutoffs at `24.8 px` (`200 m`) and `12.4 px` (`400 m`).
* **Range bucketing & ignore zone:** Ground-truth boxes are bucketed into `0–200 m` ($d \le 200\text{ m}$, 413 GT boxes) and `200–400 m` ($200 < d \le 400\text{ m}$, 588 GT boxes). The remaining `1,022` GT boxes beyond `400 m` (`<12.4 px`) are treated as out-of-range ignore objects so they do not distort `200–400 m` recall or false-positive counts.
* **Matching & timing:** Greedy matching at $\text{IoU} \ge 0.50$. False alarms per minute are normalized by sampled `eval` duration (`112 frames / 2 FPS / 60 = 0.933 min`). Time to first detection (TTFD) measures seconds from the first frame a target appears in a band to the first true positive in that band.

---

## 5. Results

Evaluated once on the held-out `eval` split (`eval_1` + `eval_2`) using `weights/best.pt` at `imgsz=1920` and `conf=0.15`:

| Metric | 0–200 m | 200–400 m |
| :--- | :---: | :---: |
| **Detection rate** $TP / (TP + FN)$ | **0.199** (82 / 413) | **0.088** (52 / 588) |
| **Precision** $TP / (TP + FP)$ | **0.099** (82 / 825) | **0.224** (52 / 232) |
| **False alarms / min** | **796.07** (743 FP) | **192.86** (180 FP) |
| **Time to first detection (s)** | **0.50** | **0.00** |
| **AP@0.5 (per band)** | **0.058** | **0.042** |

* **Overall mAP@0.5 (0–400 m combined):** `0.040`
* **Model size:** `446,973` parameters

### Predictions vs. Ground Truth (`eval`)

*(Green: Ground Truth | Red: Model Prediction)*

| `eval_1` (Low-Altitude Nadir) | `eval_2` (High-Altitude Interchange) |
| :---: | :---: |
| ![eval_1 sample 1](outputs/eval_frames/vis_eval_1_00000.jpg) | ![eval_2 sample 1](outputs/eval_frames/vis_eval_2_00060.jpg) |
| ![eval_1 sample 2](outputs/eval_frames/vis_eval_1_00330.jpg) | ![eval_2 sample 2](outputs/eval_frames/vis_eval_2_00735.jpg) |

### Detector Demo Videos (`eval`)


| `eval_1` (Nadir City Road) | `eval_2` (Highway Interchange) |
| :---: | :---: |
| <video src="https://github.com/user-attachments/assets/3cca2553-dd65-433e-b708-d1a6d79d33cf" controls="controls" width="100%"></video> | <video src="https://github.com/user-attachments/assets/b25b8029-4219-4194-abcd-3d872ae95135" controls="controls" width="100%"></video> |

### Error Analysis
* **Domain & scale mismatch (`eval_1`):** Training data (`train_A`, `train_B`, `train_D`) is dominated by small oblique objects (`10–30 px`, including dense scooters in `train_D` and sub-12 px horizon targets), whereas `eval_1` is a low-altitude 90° nadir clip with large `150+ px` vehicles. Trained from scratch at `446,973` parameters without COCO pretraining, the detector over-specialized on small local contrast features—fragmenting large nadir cars into multiple overlapping boxes and firing repeatedly on rectangular drainage grates and red umbrellas (`743 FP` in `0–200 m`).
* **Low operating threshold (`conf = 0.15`):** Because the internal validation split (`train_A`–`D`) also consisted mostly of small distant targets, F1 optimization selected a low threshold (`0.15`) to preserve recall (`val R = 0.425`), which admitted substantial low-confidence background noise on the unseen `eval_1` domain.
* **Extreme small-object capacity limit (`200–400 m`):** At `200–400 m` (`12.4–24.8 px`), a sub-500k network trained from scratch lacks sufficient feature representation to separate tiny vehicles from road markings (`AP@0.5 = 0.042`), though precision (`0.224`) is higher than in `0–200 m` due to fewer large background distractors.

---

## 6. What Next

1. **Mask out `>400 m` (`<12 px`) targets during training:** Exclude sub-12 px horizon boxes from the training loss so the sub-500k network does not learn low-level contrast shortcuts on 6 px blobs.
2. **Feature distillation from `yolo11x`:** Distill multi-scale intermediate features from the `yolo11x` teacher into the `446k`-parameter student during training to compensate for training without COCO weights at zero inference cost.
3. **Nadir & scale-balanced sampling:** Oversample close-range frames and apply zoom-in crops and 90° rotation augmentations so the detector learns unified boxes for large top-down vehicles.
4. **Edge deployment:** Export `weights/best.pt` to ONNX and compile a TensorRT FP16/INT8 engine calibrated on `train_A`–`D` for onboard execution (e.g., NVIDIA Jetson Orin Nano).

---

## Reproduction & AI Disclosure

```bash
pip install -r requirements.txt
# Run notebooks/experiments.ipynb to extract frames, build splits, train, evaluate, and render outputs.
