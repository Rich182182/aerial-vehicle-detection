# Aerial Vehicle Detection 

Lightweight single-class (`vehicle`) aerial object detector constrained to <500k parameters for onboard deployment, evaluated separately across **0–200 m** and **200–400 m** slant ranges.

---

## 1. Data

Frames were sampled at **2 FPS** (`extract_step = round(fps / 2)`), 185 training/validation frames and 112 held-out evaluation frames in total:

| Role | Clip ID | Source | Scene Description | Resolution | Sampled Frames |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Train A** | `train_A` | `pexels.com/video/8968356` | High-altitude highway interchange, continuous traffic | 1920×1080 | 39 |
| **Train B** | `train_B` | `pexels.com/video/5382494` | Rural highway, light traffic, parked vehicles | 1920×1080 | 63 |
| **Train C** | `train_C` | `pexels.com/video/8457857` | Multi-lane highway, close oblique view | 1920×1080 | 34 |
| **Train D** | `train_D` | `pexels.com/video/3405804` | Urban intersection, ascending drone, dense two-wheelers | 1920×1080 | 49 |
| **Eval 1** | `eval_1` | `pexels.com/video/32179597` | Low-altitude nadir city road (covers **0–200 m** only) | 1080×1920 | 62 |
| **Eval 2** | `eval_2` | `pexels.com/video/31054991` | High-altitude highway interchange (covers **0–200 m** & **200–400 m**) | 1920×1080 | 50 |

*I added a second clip (`eval_2`) because the first one (`eval_1`) is shot low and close to the road-all cars there are large and nearby, so there are no vehicles at 200–400 m. I brought in this clip to actually have data for the farther range, and trimmed it roughly in half so I wouldn't get stuck labeling it for hours and could stay within the time limit.*

---

## 2. Labels

1. **Teacher auto-labeling :** Initial proposals were generated with COCO-pretrained `yolo11x` (`imgsz=1920`, `conf=0.20`, `iou=0.50`, merging COCO classes `car`, `motorcycle`, `bus`, `truck` into class `0: vehicle`).
2. **Manual verification:** Every frame in `train` (185 frames) and `eval` (112 frames) was manually verified and corrected in **X-AnyLabeling**—adding missed small/distant vehicles and two-wheelers, removing false positives on pedestrians and road markings, and tightening bounding boxes because of shadows. `yolo11x` wasn't very precise on long-range vehicles, so I spent over 6 hours on manual cleanup, especially on `train_A` (lots of 200+ m targets it missed) and `train_D` (dense, small objects clustered close together).
3. **Why yolo11x:** I stuck with `yolo11x` mainly for simplicity: there were only four training clips, so the initial pass felt quick enough to get started, and I didn't expect an alternative like Grounding DINO to solve small or tightly packed aerial targets without heavy manual review anyway. In hindsight, testing an open-vocabulary model or tiled inference (`SAHI`) could have saved some cleanup time, so I kept that for future improvements rather than spending extra hours switching labelers mid-task because of the time limit.
4. **Correction statistics:**

| Split | Auto Boxes | Final GT Boxes | Added | Removed | Fixed (Box/Class) | Unchanged |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` (`train_A`–`D`) | 2,737 | 7,381 | 5,000 | 356 | 396 | 1,985 |
| `eval` (`eval_1`–`2`) | 149 | 2,023 | 1,880 | 6 | 26 | 117 |

<details><summary>Show verified GT showcase videos</summary>
  
### Verified Ground-Truth Showcase Videos

Box colors indicate estimated range: **green** = `0–200 m`, **yellow** = `200–400 m`, **gray** = `>400 m` (ignored in scoring).

| `train_A` (Interchange) | `train_B` (Rural Highway) |
| :---: | :---: |
| <video src="https://github.com/user-attachments/assets/6349ea14-81d5-400a-b671-e27b39456ad0" controls="controls" width="100%"></video> | <video src="https://github.com/user-attachments/assets/eee5acf2-18b9-4f13-a5a8-78227e6d2b74" controls="controls" width="100%"></video> |

| `train_C` (Highway Oblique) | `train_D` (Urban Intersection) |
| :---: | :---: |
| <video src="https://github.com/user-attachments/assets/2bc1cb34-578f-4719-a4ef-39edbc7f5024" controls="controls" width="100%"></video> | <video src="https://github.com/user-attachments/assets/a684c31c-3b27-4a2d-86e2-488e98868715" controls="controls" width="100%"></video> |

| `eval_1` (Nadir City Road) | `eval_2` (Highway Interchange) |
| :---: | :---: |
| <video src="https://github.com/user-attachments/assets/827a20bf-12c0-46cd-bc3a-11db47d74f77" controls="controls" width="100%"></video> | <video src="https://github.com/user-attachments/assets/cf7fb4e7-cf51-45f0-84fa-69d9cdb5a51b" controls="controls" width="100%"></video> |

</details>
---


## 3. Training

* **Architecture (<500k parameters):** Starting from `yolo11.yaml` (`nc: 1`), channel width was scaled down (`depth=0.33`, `width=0.10`, `max_channels=512` in `configs/yolo11n_sub500k.yaml`), reducing the model from ~2.58M (`yolo11n`) to **446,973 parameters**. Because channel widths differ from pretrained checkpoints, the detector was trained from scratch.
* **Train/validation split:** Each training video (`train_A`–`D`) was split chronologically (`80%` train / `20%`), giving 147 training frames and 38 internal validation frames (1,730 instances) across all four scenes. Since all four clips cover completely different scenes and altitudes, holding out an entire video for validation wasn't viable, and random cross-validation across frames would cause even stronger leakage between adjacent shots. Keeping a chronological 80/20 split per clip still introduces some background leakage, so I treated it as the least bad option to let the model see all scene types while keeping `eval` untouched. Ideally, a cleaner setup would use separate validation clips covering the same variety of scenes and conditions as the training set.
* **Training setup:** Trained on an NVIDIA RTX 3060 Laptop GPU (6 GB VRAM) for `100` epochs at `imgsz=1920`, `batch=4`, `AdamW` (`lr0=0.002`), `amp=True`, `patience=25`, with mosaic disabled for the final 15 epochs (`close_mosaic=15`).
* **Operating threshold selection:** Maximizing F1-score strictly on the internal validation split yielded `conf = 0.15` (`val F1 = 0.5104`).

---

## 4. Eval Setup

Since Pexels videos do not include camera telemetry, slant range $d$ is estimated via a pinhole camera model referenced to the long frame edge (`1920 px`) so landscape (`1920×1080`) and portrait (`1080×1920`) clips share identical focal geometry:

$$f_{\text{px}} = \frac{1920}{2 \tan(\text{FOV}/2)} \approx 1104.3\text{ px}, \qquad d = \frac{L_{\text{car}} \cdot f_{\text{px}}}{\max(w_{\text{px}}, h_{\text{px}})}$$

* **How distance is estimated:** I estimate distance from box size on screen (`max(width, height)` in pixels) using a wide-angle lens (`82°` FOV across the `1920 px` side) and an average car length of `4.5 m`. Even though the `vehicle` class also includes motorcycles, buses, and trucks, I used a regular car size as the baseline because passenger cars make up most of the traffic. That puts `200 m` at roughly `24.8 px` and `400 m` at roughly `12.4 px`.
* **Distance zones & `>400 m` ignore:** Ground-truth boxes are split into `0–200 m` (413 boxes) and `200–400 m` (588 boxes). The other `1,022` boxes beyond `400 m` are excluded from scoring so tiny specks far down the road don't skew the `200–400 m` metrics.
* **Hits, false alarms/min, and reaction time (`TTFD`):** A box counts as a true detection (`TP`) if `IoU >= 0.50`. False alarms per minute divide false positives by the sampled `eval` duration (`112` frames at `2 FPS` = `0.933 min`). Time to first detection (`TTFD`) is how many seconds pass from a vehicle first appearing in a distance zone until the model detects it there.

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

*Note: False alarms/min divide FP by actual duration at 2 FPS (112 frames = 56 s = 0.933 min, i.e., `FP × 120 / N_frames`). Without tracking, TTFD is clip-level (`first TP − first GT` per band)—`eval_2` already has vehicles in `200–400 m` on frame 0 (`t = 0.0 s`), yielding `0.00 s`.*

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

---

### Error Analysis
* **Domain & scale mismatch (`eval_1`):** Training data (`train_A`, `train_B`, `train_D`) is dominated by small oblique objects (`10–30 px`, including dense scooters in `train_D` and sub-12 px horizon targets—labeling those tiny blobs for training was not really a good idea for a `446,973`-parameter model trained from scratch without COCO pretraining), whereas `eval_1` is a low-altitude 90° nadir clip with large `150+ px` vehicles; that's why large cars got split into parts and so many small background objects like grates, stones, and red umbrellas were detected as vehicles.
* **Low operating threshold (`conf = 0.15`):** Tuning F1 on the internal validation split (`train_A`–`D`), which was also full of small distant objects, pushed `conf` down to `0.15` to keep recall up (`val R = 0.425`). That let in plenty of low-confidence false positives on `eval_1`, yet even at `0.15` the model still missed most small targets on `eval_2` because a `446,973`-parameter network trained from scratch simply didn't have enough capacity and data to learn clean features for tiny distant cars.

---
## 6. What Next

1. **More data, scenes, and longer training:** Collect and label many more drone clips covering diverse environments, altitudes, lighting, and angles, and train for more than 100 epochs. Use separate validation videos with varied backgrounds matching the training distribution without overlapping clips, plus a larger test set for more reliable evaluation.
2. **Skip far tiny targets (`>400 m`):** Stop labeling tiny distant blobs (`<12 px`) and exclude them from training so a small model doesn't waste capacity or learn noisy contrast cues on faraway specks.
3. **Initialize kept layers from pretrained weights:** Even after cutting branches or shrinking the architecture, layers whose shapes still match can inherit pretrained weights (partial weight loading or pruning + fine-tuning) instead of starting completely from scratch—giving the `<500k` model much better low-level features on a small dataset.
4. **Onboard edge deployment and quantization:** Export the model (e.g., to ONNX) and quantize it (`FP16` / `INT8`) to run on an onboard edge computer (such as an NVIDIA Jetson board) with practical real-time speed.

---
## Reproduction & AI Disclosure

```bash
pip install -r requirements.txt
# Run notebooks/experiments.ipynb to extract frames, build splits, train, evaluate, and render outputs.
```

AI tools were used for initial code drafts, discussing ideas, and early documentation, while labeling, manual cleanup, training runs, evaluation, and final decisions were handled and verified manually.
