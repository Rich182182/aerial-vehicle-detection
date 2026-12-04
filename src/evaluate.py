import math
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

from src.config import FRAMES_DIR, LABELS_DIR, YOLO_DATASET_DIR


def xywhn_to_xyxy(boxes_xywhn: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Convert normalized [xc, yc, w, h] boxes to pixel [x1, y1, x2, y2]."""
    if len(boxes_xywhn) == 0:
        return np.empty((0, 4), dtype=np.float32)
    xc = boxes_xywhn[:, 0] * img_w
    yc = boxes_xywhn[:, 1] * img_h
    w = boxes_xywhn[:, 2] * img_w
    h = boxes_xywhn[:, 3] * img_h
    return np.stack([xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0], axis=1)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two [N, 4] and [M, 4] xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])

    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_area = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
    union_area = area_a[:, None] + area_b[None, :] - inter_area
    return np.where(union_area > 0.0, inter_area / union_area, 0.0)


def estimate_distance_m(
    boxes_xyxy: np.ndarray,
    img_w: int,
    img_h: int,
    car_length_m: float = 4.5,
    fov_long_edge_deg: float = 82.0,
) -> np.ndarray:
    """Estimate target slant range in meters using pinhole projection along the long frame edge."""
    if len(boxes_xyxy) == 0:
        return np.empty((0,), dtype=np.float32)
    long_edge_px = max(img_w, img_h)
    focal_px = long_edge_px / (2.0 * math.tan(math.radians(fov_long_edge_deg / 2.0)))
    widths = np.maximum(1.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0])
    heights = np.maximum(1.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
    max_dim_px = np.maximum(widths, heights)
    return (car_length_m * focal_px) / max_dim_px


def load_gt_boxes(txt_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Load ground-truth YOLO boxes as pixel xyxy."""
    if not txt_path.exists():
        return np.empty((0, 4), dtype=np.float32)
    rows = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            rows.append([float(v) for v in parts[1:5]])
    if not rows:
        return np.empty((0, 4), dtype=np.float32)
    return xywhn_to_xyxy(np.array(rows, dtype=np.float32), img_w, img_h)


def _compute_ap50(scores: np.ndarray, is_tp: np.ndarray, total_gt: int) -> float:
    """Compute Average Precision at IoU=0.5 using all-point interpolation."""
    if total_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores)
    tp_cum = np.cumsum(is_tp[order])
    fp_cum = np.cumsum(1 - is_tp[order])

    recalls = tp_cum / total_gt
    precisions = tp_cum / np.maximum(1, tp_cum + fp_cum)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def find_optimal_conf_threshold(
    weights_path: Path,
    imgsz: int = 1920,
    iou_thresh: float = 0.50,
) -> tuple[float, float]:
    """
    Tune confidence threshold strictly on the internal validation split (from train_A..D)
    by maximizing F1-score, keeping the eval split completely out of model selection.
    """
    val_imgs_dir = YOLO_DATASET_DIR / "images" / "val"
    val_lbls_dir = YOLO_DATASET_DIR / "labels" / "val"
    val_imgs = sorted(val_imgs_dir.glob("*.jpg"))

    model = YOLO(str(weights_path))
    cached_frames = []

    for img_path in val_imgs:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt_xyxy = load_gt_boxes(val_lbls_dir / f"{img_path.stem}.txt", w, h)

        res = model.predict(source=str(img_path), imgsz=imgsz, conf=0.05, iou=0.50, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred_xyxy = res.boxes.xyxy.cpu().numpy()
            pred_conf = res.boxes.conf.cpu().numpy()
        else:
            pred_xyxy = np.empty((0, 4), dtype=np.float32)
            pred_conf = np.empty((0,), dtype=np.float32)

        cached_frames.append((gt_xyxy, pred_xyxy, pred_conf))

    best_conf = 0.25
    best_f1 = -1.0

    for conf_th in np.arange(0.10, 0.75, 0.05):
        tp = fp = fn = 0
        for gt_xyxy, pred_xyxy, pred_conf in cached_frames:
            keep = pred_conf >= conf_th
            p_boxes = pred_xyxy[keep]
            p_scores = pred_conf[keep]

            if len(p_boxes) > 0:
                order = np.argsort(-p_scores)
                p_boxes = p_boxes[order]

            iou_mat = compute_iou_matrix(p_boxes, gt_xyxy)
            matched_gt = set()

            for i in range(len(p_boxes)):
                if len(gt_xyxy) == 0:
                    fp += 1
                    continue
                best_j = int(np.argmax(iou_mat[i]))
                if iou_mat[i, best_j] >= iou_thresh and best_j not in matched_gt:
                    matched_gt.add(best_j)
                    tp += 1
                else:
                    fp += 1
            fn += len(gt_xyxy) - len(matched_gt)

        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_conf = round(float(conf_th), 2)

    print(f"Internal val threshold selection -> best_conf={best_conf:.2f} (F1={best_f1:.4f})")
    return best_conf, best_f1


def evaluate_on_eval_split(
    weights_path: Path,
    conf_thresh: float,
    imgsz: int = 1920,
    iou_thresh: float = 0.50,
    sample_fps: float = 2.0,
    car_length_m: float = 4.5,
    fov_long_edge_deg: float = 82.0,
) -> dict:
    """
    Evaluate final detector on the held-out eval split separately for 0-200 m and 200-400 m.
    Ground-truth targets beyond 400 m are treated as out-of-range ignore objects.
    """
    eval_imgs_dir = FRAMES_DIR / "eval"
    eval_lbls_dir = LABELS_DIR / "eval"
    eval_imgs = sorted(eval_imgs_dir.glob("*.jpg"))

    model = YOLO(str(weights_path))
    bands = ("0-200m", "200-400m")

    stats = {b: {"tp": 0, "fp": 0, "fn": 0} for b in bands}
    ignored_over_400m = 0

    ap_scores = {b: [] for b in bands}
    ap_tp_flags = {b: [] for b in bands}
    ap_all_scores: list[float] = []
    ap_all_tp: list[int] = []

    clip_frames: dict[str, list[Path]] = defaultdict(list)
    for img_path in eval_imgs:
        clip_id = "_".join(img_path.stem.split("_")[:2])
        clip_frames[clip_id].append(img_path)

    ttfd_records: dict[str, list[float]] = {b: [] for b in bands}

    for clip_id, imgs in sorted(clip_frames.items()):
        first_gt_idx: dict[str, int | None] = {b: None for b in bands}
        first_tp_idx: dict[str, int | None] = {b: None for b in bands}

        for frame_idx, img_path in enumerate(imgs):
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            gt_xyxy = load_gt_boxes(eval_lbls_dir / f"{img_path.stem}.txt", w, h)
            gt_dists = estimate_distance_m(gt_xyxy, w, h, car_length_m, fov_long_edge_deg)

            gt_bands = []
            for d in gt_dists:
                if d <= 200.0:
                    gt_bands.append("0-200m")
                elif d <= 400.0:
                    gt_bands.append("200-400m")
                else:
                    gt_bands.append("out_of_range")
                    ignored_over_400m += 1

            for b in bands:
                if first_gt_idx[b] is None and b in gt_bands:
                    first_gt_idx[b] = frame_idx

            res = model.predict(source=str(img_path), imgsz=imgsz, conf=0.01, iou=0.50, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                pred_xyxy = res.boxes.xyxy.cpu().numpy()
                pred_conf = res.boxes.conf.cpu().numpy()
                order = np.argsort(-pred_conf)
                pred_xyxy = pred_xyxy[order]
                pred_conf = pred_conf[order]
            else:
                pred_xyxy = np.empty((0, 4), dtype=np.float32)
                pred_conf = np.empty((0,), dtype=np.float32)

            pred_dists = estimate_distance_m(pred_xyxy, w, h, car_length_m, fov_long_edge_deg)
            iou_mat = compute_iou_matrix(pred_xyxy, gt_xyxy)

            # 1) Full PR-curve matching for mAP@0.5
            matched_gt_ap = set()
            for i in range(len(pred_xyxy)):
                p_band = "0-200m" if pred_dists[i] <= 200.0 else ("200-400m" if pred_dists[i] <= 400.0 else None)
                is_match = 0
                assigned_band = p_band

                if len(gt_xyxy) > 0:
                    best_j = int(np.argmax(iou_mat[i]))
                    if iou_mat[i, best_j] >= iou_thresh and best_j not in matched_gt_ap:
                        matched_gt_ap.add(best_j)
                        is_match = 1
                        assigned_band = gt_bands[best_j]

                if assigned_band in bands:
                    ap_scores[assigned_band].append(float(pred_conf[i]))
                    ap_tp_flags[assigned_band].append(is_match)
                    ap_all_scores.append(float(pred_conf[i]))
                    ap_all_tp.append(is_match)

            # 2) Operating-point matching at selected conf_thresh
            keep = pred_conf >= conf_thresh
            op_boxes = pred_xyxy[keep]
            op_dists = pred_dists[keep]
            op_iou = compute_iou_matrix(op_boxes, gt_xyxy)
            matched_gt_op = set()

            for i in range(len(op_boxes)):
                if len(gt_xyxy) > 0:
                    best_j = int(np.argmax(op_iou[i]))
                    if op_iou[i, best_j] >= iou_thresh and best_j not in matched_gt_op:
                        matched_gt_op.add(best_j)
                        b = gt_bands[best_j]
                        if b in bands:
                            stats[b]["tp"] += 1
                            if first_tp_idx[b] is None:
                                first_tp_idx[b] = frame_idx
                        continue

                p_band = "0-200m" if op_dists[i] <= 200.0 else ("200-400m" if op_dists[i] <= 400.0 else None)
                if p_band in bands:
                    stats[p_band]["fp"] += 1

            for j, b in enumerate(gt_bands):
                if j not in matched_gt_op and b in bands:
                    stats[b]["fn"] += 1

        for b in bands:
            if first_gt_idx[b] is not None and first_tp_idx[b] is not None:
                ttfd_sec = max(0.0, (first_tp_idx[b] - first_gt_idx[b]) / sample_fps)
                ttfd_records[b].append(ttfd_sec)

    n_frames = len(eval_imgs)
    duration_min = (n_frames / sample_fps) / 60.0

    results = {}
    total_gt_both = 0
    for b in bands:
        tp = stats[b]["tp"]
        fp = stats[b]["fp"]
        fn = stats[b]["fn"]
        gt_count = tp + fn
        total_gt_both += gt_count

        det_rate = tp / gt_count if gt_count > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        fa_per_min = fp / duration_min if duration_min > 0 else 0.0
        ttfd = float(np.mean(ttfd_records[b])) if ttfd_records[b] else float("nan")
        ap50 = _compute_ap50(np.array(ap_scores[b]), np.array(ap_tp_flags[b]), gt_count)

        results[b] = {
            "GT_boxes": gt_count,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Detection_rate": round(det_rate, 3),
            "Precision": round(precision, 3),
            "False_alarms_per_min": round(fa_per_min, 2),
            "Time_to_first_detection_s": round(ttfd, 2) if not math.isnan(ttfd) else None,
            "AP50": round(ap50, 3),
        }

    results["overall_mAP50"] = round(
        _compute_ap50(np.array(ap_all_scores), np.array(ap_all_tp), total_gt_both), 3
    )
    results["ignored_gt_over_400m"] = ignored_over_400m
    results["eval_frames"] = n_frames
    results["eval_duration_min"] = round(duration_min, 3)
    return results