# Aerial Vehicle Detection

Lightweight single-class (`vehicle`) aerial object detector constrained to **<500k parameters** for onboard UAV deployment, evaluated across **0-200 m** and **200-400 m** slant ranges.

Detecting vehicles from a drone looks straightforward on close-up frames, but in real aerial monitoring most targets occupy only **12-25 px** at 200-400 m slant range while onboard compute and memory budgets rule out heavy multi-million-parameter backbones. Instead of fine-tuning a standard model on a pre-packaged benchmark, this project builds the full pipeline from raw aerial video: frame extraction, dual-model auto-labeling with frame-by-frame manual verification, a custom 2-scale **P3+P4 YOLO11** architecture initialized via **COCO channel-slicing weight transfer** (**456,055 parameters**).

---

## 1. Data

Frames were sampled at **2 FPS** (`extract_step = round(fps / 2)`), producing **185** training/validation frames and **112** held-out evaluation frames across six distinct aerial scenes (**9,404** verified vehicles in total):

| Role | Clip ID | Source | Scene Description | Resolution | Sampled Frames |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Train A** | `train_A` | `pexels.com/video/8968356` | High-altitude highway interchange, continuous traffic | 1920x1080 | 39 |
| **Train B** | `train_B` | `pexels.com/video/5382494` | Rural highway, light traffic, parked vehicles | 1920x1080 | 63 |
| **Train C** | `train_C` | `pexels.com/video/8457857` | Multi-lane highway, close oblique view | 1920x1080 | 34 |
| **Train D** | `train_D` | `pexels.com/video/3405804` | Urban intersection, ascending drone, dense two-wheelers | 1920x1080 | 49 |
| **Eval 1** | `eval_1` | `pexels.com/video/32179597` | Low-altitude nadir city road (covers **0-200 m** only) | 1080x1920 | 62 |
| **Eval 2** | `eval_2` | `pexels.com/video/31054991` | High-altitude highway interchange (covers **0-200 m** & **200-400 m**) | 1920x1080 | 50 |

The dataset is intentionally scoped to six curated clips with strict scene separation so every single frame could be manually verified at full `1920x1080` resolution without unverified auto-label noise.

---

## 2. Labels

1. **Teacher auto-labeling & secondary model audit:** Initial proposals were generated with COCO-pretrained `yolo11x` (`imgsz=1920`, `conf=0.20`, `iou=0.50`, merging COCO classes `2: car`, `3: motorcycle`, `5: bus`, `7: truck` into class `0: vehicle`). To flag missed distant targets and annotation discrepancies, `src/auto_label.py` also runs a cross-check audit with `rtdetr-l`.
2. **Manual verification:** Every frame in `train` (185 frames) and `eval` (112 frames) was manually verified and corrected in **X-AnyLabeling**: adding missed distant vehicles and dense two-wheelers, removing false positives on pedestrians and road markings, and tightening boxes around vehicle shadows. Exploring tiled inference (`SAHI`) or open-vocabulary detectors to speed up initial proposal generation is left for future dataset expansion.
3. **Correction statistics:**

| Split | Auto Boxes | Final GT Boxes | Added | Removed | Fixed (Box/Class) | Unchanged |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` (`train_A` to `train_D`) | 2,737 | 7,381 | 5,000 | 356 | 396 | 1,985 |
| `eval` (`eval_1` and `eval_2`) | 149 | 2,023 | 1,880 | 6 | 26 | 117 |

<details><summary>Show verified GT showcase videos</summary>

### Verified Ground-Truth Showcase Videos

Box colors indicate estimated range: **green** = `0-200 m`, **yellow** = `200-400 m`, **gray** = `>400 m` (ignored in scoring).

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

## 3. Architecture & Training

- **2-Scale `P3+P4` Architecture (`456,055` parameters):** Standard YOLO detectors spend a large portion of their parameter budget on the coarse `P5/32` branch intended for large close-up objects. To stay strictly below 500k parameters while preserving spatial detail for `12-25 px` aerial vehicles, `src/model.py` builds a custom 2-scale **YOLO11 (`P3/8` + `P4/16`)** topology (`configs/yolo11n_sub500k.yaml`, `nc: 1`). Dropping `P5/32` frees parameter budget to widen the `P3` and `P4` feature channels to `[16, 24, 48, 80]` (`depth=0.50`, `width=0.25`), yielding **456,055 parameters**.
- **COCO Channel-Slicing Weight Transfer:** Instead of training a compact network from random weights on 147 training frames, `_transfer_sliced_coco_weights()` initializes the `P3+P4` student by slicing matching channel prefixes from COCO-pretrained `yolo11n.pt` across 13 backbone/neck blocks and the detection head, and initializes the single-class classification layer by averaging the pretrained weights of COCO vehicle classes `[2: car, 3: motorcycle, 5: bus, 7: truck]`.
- **Train/validation split with buffer gap:** Each training video (`train_A` to `train_D`) was split chronologically (`80%` train / `20%` val) with a **3-frame (`1.5 s`) buffer gap** (`gap_frames = 3`) dropped between train and validation segments so adjacent frames never leak across the split boundary while all four scenes remain represented.
- **Target filtering & training setup:** Before building the training split, `filter_distant_labels(max_distance_m=500.0)` archives the full raw annotations (`labels_raw_backup`) and removes distant horizon targets beyond **500 m** (`<10 px`) from the training labels so the detector does not fit to sub-10 px contrast noise. Trained on an NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM) at `imgsz=1920` with `AdamW`, `amp=True`, `close_mosaic=15`, and aerial orientation augmentations (`flipud=0.5`, `degrees=90.0`).
- **Operating threshold selection:** Maximizing F1-score strictly on the internal validation split (`IoU = 0.40`, `NMS IoU = 0.35`) selected **`conf = 0.14`**.

---

## 4. Eval Setup

Since Pexels videos do not include camera telemetry, slant range $d$ is estimated via a pinhole camera model referenced to the long frame edge (`1920 px`) so landscape (`1920x1080`) and portrait (`1080x1920`) clips share identical focal geometry:

$$f_{\text{px}} = \frac{1920}{2 \tan(\text{FOV}/2)} \approx 1104.3\text{ px}, \qquad d = \frac{L_{\text{car}} \cdot f_{\text{px}}}{\max(w_{\text{px}}, h_{\text{px}})}$$

- **Distance estimation:** Range is estimated from the longer box side (`max(width, height)` in pixels) assuming a wide-angle drone lens (`82°` FOV across the `1920 px` side) and an average passenger car length of `4.5 m`. At `82°` FOV, `200 m` corresponds to **24.8 px** and `400 m` corresponds to **12.4 px**.
- **Distance bands & `>400 m` ignore region:** Unlike training (which uses `<=500 m` filtered labels), evaluation runs against the full, unfiltered manual ground-truth labels (`2,023` boxes). Ground-truth boxes are split into **0-200 m** (413 boxes) and **200-400 m** (588 boxes), while the remaining `1,022` annotations beyond `400 m` are preserved and marked as `ignore` (`ignore_iou >= 0.15`) so detections on vehicles past the 400 m cutoff are excluded from false-positive counts rather than penalized as background alarms.
- **Matching, false alarms/min, and track-level `TTFD`:** Predictions match ground truth at **`IoU >= 0.40`** (suited for `12-25 px` targets where a 1-2 px offset shifts IoU below `0.50`). False alarms per minute divide false positives by the sampled `eval` duration (`112` frames at `2 FPS` = `0.933 min`). Consecutive ground-truth boxes are linked into unique vehicle tracks via greedy IoU and normalized centroid-distance association (`max_frame_gap = 1`) to measure **Vehicle Track Recall** and **Time to First Detection (`TTFD`)** per unique vehicle entering each range band.

---

## 5. Results

Evaluated on the held-out `eval` split (`112` frames at `2 FPS` = `0.933 min`) at `imgsz=1920`, `conf=0.14`, and `IoU=0.40`:

### Per-Clip & Combined Performance

Because `eval_2` (high-altitude oblique highway interchange, `0-400 m`) matches the elevated flight geometry of `train_A` to `train_D`, whereas `eval_1` (low-altitude 90° nadir city road, `0-200 m` only) introduces an out-of-domain top-down viewpoint, metrics are reported both per clip and combined:

| Split / Clip | Range Band | GT Boxes | Detection Rate (`Recall`) | Precision | False Alarms / min | Vehicle Track Recall | TTFD Mean / Median | `AP@0.40` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`eval_2`** *(High-Altitude Highway)* | **0-200 m** | 239 | **0.393** (94/239) | **0.603** (94/156) | **148.80** (62 FP) | **0.590** (23/39) | **0.48 s** / **0.00 s** | **0.429** |
| **`eval_2`** *(High-Altitude Highway)* | **200-400 m** | 588 | **0.160** (94/588) | **0.631** (94/149) | **132.00** (55 FP) | **0.519** (40/77) | **2.31 s** / **0.25 s** | **0.205** |
| **`eval_1`** *(Low-Altitude Nadir)* | **0-200 m** | 174 | **0.397** (69/174) | **0.111** (69/619) | **1,064.52** (550 FP) | **0.720** (18/25) | N/A | N/A |
| **`eval_1`** *(Low-Altitude Nadir)* | **200-400 m** | 0 | N/A | N/A | **367.74** (190 FP) | N/A | N/A | N/A |
| **`ALL_EVAL`** *(Combined)* | **0-200 m** | 413 | **0.395** (163/413) | **0.210** (163/775) | **655.71** (612 FP) | **0.641** (41/64) | **0.43 s** / **0.00 s** | **0.129** |
| **`ALL_EVAL`** *(Combined)* | **200-400 m** | 588 | **0.160** (94/588) | **0.277** (94/339) | **262.50** (245 FP) | **0.519** (40/77) | **2.31 s** / **0.25 s** | **0.095** |

- **Overall `mAP@0.40` (0-400 m):** **`0.265`** on `eval_2` | **`0.102`** on `ALL_EVAL`

### FOV Sensitivity Check (`70°` / `82°` / `94°`)

To verify that range-band conclusions are stable with respect to the assumed `82°` camera FOV, `analyze_fov_sensitivity()` re-evaluates the exact same raw detections under narrower (`70°`) and wider (`94°`) lens assumptions (`outputs/fov_sensitivity.json`):

| Assumed Long-Edge FOV | Focal Length $f_{\text{px}}$ | `200 m` / `400 m` Thresholds | `eval_2` `AP@0.40` (`0-200` / `200-400 m`) | `eval_2` `mAP@0.40` | `ALL_EVAL` `mAP@0.40` | Band Re-bucketing Effect |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`70°`** *(Narrower)* | `1371.0 px` | `30.8 px` / `15.4 px` | `0.488` / `0.323` | **`0.376`** | **`0.114`** | Shifts `24.8-30.8 px` cars into `200-400 m` and moves `12.4-15.4 px` distant hits into the `>400 m` ignore region |
| **`82°`** *(Baseline)* | `1104.3 px` | `24.8 px` / `12.4 px` | `0.436` / `0.211` | **`0.269`** | **`0.100`** | Primary geometry used across all evaluation tables |
| **`94°`** *(Wider)* | `895.2 px` | `20.1 px` / `10.1 px` | `0.353` / `0.224` | **`0.254`** | **`0.102`** | Pulls `20.1-24.8 px` boxes into `0-200 m` and includes `10.1-12.4 px` targets inside `200-400 m` |

### Detector Demo Videos (`eval`)

Box colors indicate estimated range: **green** = `0-200 m`, **yellow** = `>200 m`.

| `eval_1` (Nadir City Road) | `eval_2` (Highway Interchange) |
| :---: | :---: |
| <video src="https://github.com/user-attachments/assets/3aea6144-73b2-4820-b7bb-c703cffb4677" controls="controls" width="100%"></video> | <video src="https://github.com/user-attachments/assets/9d483f69-61c3-49d6-b621-4f0ee6919cab" controls="controls" width="100%"></video> |

---

### Error Analysis

- **In-domain oblique highway (`eval_2`) vs. out-of-domain nadir (`eval_1`):** On `eval_2`, which matches the elevated oblique highway geometry of `train_A` to `train_D`, the detector reaches **`mAP@0.40 = 0.265`**, **`60.3%-63.1%` Precision**, and detects **`59.0%`** of unique vehicles in `0-200 m` (`0.00 s` median TTFD) and **`51.9%`** in `200-400 m` (`0.25 s` median TTFD). In contrast, `eval_1` is a low-altitude 90° top-down clip with `150+ px` cars and high-contrast urban street features (storm drain grates, red umbrellas, crosswalk markings). Because the training set (`train_A` to `train_D`) consists predominantly of small `10-30 px` oblique vehicles on roads and `P5/32` was removed to stay under 500k parameters, the detector learned a strong prior for small compact shapes along road surfaces: on close-up nadir frames (`eval_1`), it splits large `150+ px` vehicles into smaller sub-parts (cab, roof, windshield) and triggers `740` false positives on small road and roadside objects (`550` in `0-200 m` and `190` smaller `12-25 px` artifacts landing in `200-400 m`), pulling combined `ALL_EVAL` precision down.
- **Operating threshold (`conf = 0.14`) and `200-400 m` recall trade-off:** Tuning `conf` on the small-object validation split selected `0.14`, allowing the network to detect over half of all unique vehicles (`51.9%`) in the `200-400 m` zone despite their `12-24 px` size, while frame-level recall (`16.0%`) remains bounded by the capacity of a `456k`-parameter detector trained on 147 frames.

---

## 6. What Next

1. **Nadir domain coverage & hard-negative mining:** Add low-altitude top-down aerial clips and urban background negatives (storm grates, umbrellas, road markings) to suppress the `eval_1` false-positive spike without raising `conf` and losing long-range recall.
2. **Temporal multi-frame filtering (`ByteTrack` / `BoT-SORT`):** Require 2-3 consecutive frame hits before confirming a detection to filter out single-frame background alarms while preserving the `0.00-0.25 s` median TTFD.
3. **Larger dataset and dedicated validation videos:** Substantially increase the number of labeled clips across varied weather, lighting, and flight altitudes, and replace the chronological 20% within-clip split with separate, standalone validation videos so hyperparameter and threshold tuning are evaluated on completely unseen scenes.
4. **Embedded edge deployment:** Export the model to TensorRT on an onboard Jetson-class module with GPU-native preprocessing to maintain real-time throughput on embedded hardware.

---

## Reproduction

```bash
pip install -r requirements.txt
# Run notebooks/experiments.ipynb to extract frames, build the COCO-sliced P3+P4 weights, train, evaluate, and render outputs.
```
