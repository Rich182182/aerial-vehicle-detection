import json
import math
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

from src.config import (
    BEST_PT_PATH,
    EVAL_REPORT_PATH,
    FINAL_LABELS_DIR,
    FOV_REPORT_PATH,
    FRAMES_DIR,
    LABELS_DIR,
    YOLO_DATASET_DIR,
)


def _extract_clip_id(stem: str) -> str:
    parts = stem.split("_")
    if len(parts) >= 3 and parts[0] in {"eval", "train", "val"}:
        return f"{parts[0]}_{parts[1]}"
    if len(parts) >= 2:
        return parts[0]
    return stem


def xywhn_to_xyxy(boxes_xywhn: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    if len(boxes_xywhn) == 0:
        return np.empty((0, 4), dtype=np.float32)
    xc = boxes_xywhn[:, 0] * img_w
    yc = boxes_xywhn[:, 1] * img_h
    w = boxes_xywhn[:, 2] * img_w
    h = boxes_xywhn[:, 3] * img_h
    return np.stack([xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0], axis=1)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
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
    if len(boxes_xyxy) == 0:
        return np.empty((0,), dtype=np.float32)
    long_edge_px = max(img_w, img_h)
    focal_px = long_edge_px / (2.0 * math.tan(math.radians(fov_long_edge_deg / 2.0)))
    widths = np.maximum(1.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0])
    heights = np.maximum(1.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
    max_dim_px = np.maximum(widths, heights)
    return (car_length_m * focal_px) / max_dim_px


def distance_to_px_threshold(
    distance_m: float,
    long_edge_px: int = 1920,
    car_length_m: float = 4.5,
    fov_long_edge_deg: float = 82.0,
) -> float:
    focal_px = long_edge_px / (2.0 * math.tan(math.radians(fov_long_edge_deg / 2.0)))
    return (car_length_m * focal_px) / distance_m


def load_gt_boxes(txt_path: Path, img_w: int, img_h: int) -> np.ndarray:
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


def _assign_gt_track_ids(
    frames_gt_boxes: list[np.ndarray],
    max_frame_gap: int = 1,
) -> list[np.ndarray]:
    next_track_id = 0
    active_tracks: list[dict] = []
    per_frame_ids: list[np.ndarray] = []

    for frame_idx, boxes in enumerate(frames_gt_boxes):
        n = len(boxes)
        if n == 0:
            per_frame_ids.append(np.empty((0,), dtype=np.int32))
            continue

        assigned_ids = np.full((n,), -1, dtype=np.int32)
        valid_tracks = [
            tr for tr in active_tracks
            if (frame_idx - tr["last_frame"]) <= (max_frame_gap + 1)
        ]

        if valid_tracks:
            prev_boxes = np.stack([tr["last_box"] for tr in valid_tracks], axis=0)
            iou_mat = compute_iou_matrix(prev_boxes, boxes)

            candidates: list[tuple[float, int, int]] = []
            for t_idx, tr in enumerate(valid_tracks):
                dt = frame_idx - tr["last_frame"]
                p_box = tr["last_box"]
                c_prev = 0.5 * (p_box[:2] + p_box[2:])
                s_prev = max(float(p_box[2] - p_box[0]), float(p_box[3] - p_box[1]), 1.0)

                for b_idx in range(n):
                    c_box = boxes[b_idx]
                    c_curr = 0.5 * (c_box[:2] + c_box[2:])
                    s_curr = max(float(c_box[2] - c_box[0]), float(c_box[3] - c_box[1]), 1.0)

                    size_ratio = max(s_prev, s_curr) / min(s_prev, s_curr)
                    if size_ratio > 1.65:
                        continue

                    iou_val = float(iou_mat[t_idx, b_idx])
                    norm_dist = float(np.linalg.norm(c_curr - c_prev)) / (max(s_prev, s_curr) * dt)

                    if iou_val >= 0.05 or norm_dist <= 2.5:
                        score = iou_val - 0.10 * norm_dist
                        candidates.append((score, t_idx, b_idx))

            candidates.sort(key=lambda x: x[0], reverse=True)
            used_t: set[int] = set()
            used_b: set[int] = set()

            for _, t_idx, b_idx in candidates:
                if t_idx in used_t or b_idx in used_b:
                    continue
                used_t.add(t_idx)
                used_b.add(b_idx)
                tr = valid_tracks[t_idx]
                assigned_ids[b_idx] = tr["track_id"]
                tr["last_box"] = boxes[b_idx].copy()
                tr["last_frame"] = frame_idx

        for b_idx in range(n):
            if assigned_ids[b_idx] == -1:
                assigned_ids[b_idx] = next_track_id
                active_tracks.append({
                    "track_id": next_track_id,
                    "last_box": boxes[b_idx].copy(),
                    "last_frame": frame_idx,
                })
                next_track_id += 1

        per_frame_ids.append(assigned_ids)

    return per_frame_ids


def _compute_ap(scores: np.ndarray, is_tp: np.ndarray, total_gt: int) -> float:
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


def _match_predictions_to_gt(
    p_boxes: np.ndarray,
    gt_xyxy: np.ndarray,
    gt_bands: list[str],
    iou_thresh: float,
    ignore_iou_thresh: float = 0.15,
) -> tuple[list[tuple[bool, int | None, bool, float]], set[int]]:
    iou_mat = compute_iou_matrix(p_boxes, gt_xyxy)
    matched_gt: set[int] = set()
    outcomes: list[tuple[bool, int | None, bool, float]] = []

    valid_indices = [j for j, b in enumerate(gt_bands) if b != "out_of_range"]
    ignore_indices = [j for j, b in enumerate(gt_bands) if b == "out_of_range"]

    for i in range(len(p_boxes)):
        if len(gt_xyxy) == 0:
            outcomes.append((False, None, False, 0.0))
            continue

        max_raw_iou = float(np.max(iou_mat[i]))

        best_valid_j = None
        best_valid_iou = -1.0
        for j in valid_indices:
            if j not in matched_gt and iou_mat[i, j] > best_valid_iou:
                best_valid_iou = float(iou_mat[i, j])
                best_valid_j = j

        if best_valid_j is not None and best_valid_iou >= iou_thresh:
            matched_gt.add(best_valid_j)
            outcomes.append((True, best_valid_j, False, max_raw_iou))
            continue

        best_ign_j = None
        best_ign_iou = -1.0
        for j in ignore_indices:
            if j not in matched_gt and iou_mat[i, j] > best_ign_iou:
                best_ign_iou = float(iou_mat[i, j])
                best_ign_j = j

        if best_ign_j is not None and best_ign_iou >= ignore_iou_thresh:
            matched_gt.add(best_ign_j)
            outcomes.append((False, best_ign_j, True, max_raw_iou))
        else:
            outcomes.append((False, None, False, max_raw_iou))

    return outcomes, matched_gt


def _resolve_eval_labels_dir(eval_labels_dir: Path | None) -> Path:
    if eval_labels_dir is not None:
        return eval_labels_dir
    final_eval = FINAL_LABELS_DIR / "eval"
    return final_eval if final_eval.exists() else (LABELS_DIR / "eval")


def find_optimal_conf_threshold(
    weights_path: Path = BEST_PT_PATH,
    imgsz: int = 1920,
    iou_thresh: float = 0.40,
    nms_iou: float = 0.35,
) -> tuple[float, float]:
    """Tune confidence threshold strictly on internal validation split by maximizing F1."""
    val_imgs_dir = YOLO_DATASET_DIR / "images" / "val"
    val_lbls_dir = YOLO_DATASET_DIR / "labels" / "val"
    val_imgs = sorted(val_imgs_dir.glob("*.jpg"))

    model = YOLO(str(weights_path), task="detect")
    cached_frames = []

    for img_path in val_imgs:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt_xyxy = load_gt_boxes(val_lbls_dir / f"{img_path.stem}.txt", w, h)

        res = model.predict(source=str(img_path), imgsz=imgsz, conf=0.01, iou=nms_iou, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred_xyxy = res.boxes.xyxy.cpu().numpy()
            pred_conf = res.boxes.conf.cpu().numpy()
            order = np.argsort(-pred_conf)
            pred_xyxy = pred_xyxy[order]
            pred_conf = pred_conf[order]
        else:
            pred_xyxy = np.empty((0, 4), dtype=np.float32)
            pred_conf = np.empty((0,), dtype=np.float32)

        cached_frames.append((gt_xyxy, pred_xyxy, pred_conf))

    best_conf = 0.25
    best_f1 = -1.0

    for conf_th in np.arange(0.05, 0.80, 0.01):
        tp = fp = fn = 0
        for gt_xyxy, pred_xyxy, pred_conf in cached_frames:
            keep = pred_conf >= conf_th
            p_boxes = pred_xyxy[keep]
            gt_bands = ["valid"] * len(gt_xyxy)

            outcomes, matched_gt = _match_predictions_to_gt(p_boxes, gt_xyxy, gt_bands, iou_thresh)
            for is_tp, _, _, _ in outcomes:
                if is_tp:
                    tp += 1
                else:
                    fp += 1
            fn += len(gt_xyxy) - len(matched_gt)

        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_conf = round(float(conf_th), 2)

    print(f"Internal val threshold selection (IoU={iou_thresh:.2f}) -> best_conf={best_conf:.2f} (F1={best_f1:.4f})")
    return best_conf, best_f1


def _compute_subset_metrics(
    clips_subset: dict[str, list[tuple]],
    conf_thresh: float,
    iou_thresh: float,
    ignore_iou_thresh: float,
    sample_fps: float,
) -> dict:
    bands = ("0-200m", "200-400m")
    ap_scores = {b: [] for b in bands}
    ap_tp_flags = {b: [] for b in bands}
    ap_all_scores: list[float] = []
    ap_all_tp: list[int] = []

    stats = {b: {"tp": 0, "fp": 0, "fn": 0} for b in bands}
    ttfd_per_vehicle: dict[str, list[float]] = {b: [] for b in bands}
    vehicles_total: dict[str, int] = {b: 0 for b in bands}
    vehicles_detected: dict[str, int] = {b: 0 for b in bands}
    vehicles_missed: dict[str, int] = {b: 0 for b in bands}

    n_frames = 0
    ignored_over_400m = 0
    iou_tag = int(round(iou_thresh * 100))

    for clip_data in clips_subset.values():
        track_first_gt: dict[str, dict[int, int]] = {b: {} for b in bands}
        track_first_tp: dict[str, dict[int, int]] = {b: {} for b in bands}

        for frame_idx, (_, gt_xyxy, gt_bands, gt_track_ids, pred_xyxy, pred_conf, pred_dists) in enumerate(clip_data):
            n_frames += 1
            ignored_over_400m += sum(1 for b in gt_bands if b == "out_of_range")

            for j, b in enumerate(gt_bands):
                if b in bands:
                    tid = int(gt_track_ids[j])
                    if tid not in track_first_gt[b]:
                        track_first_gt[b][tid] = frame_idx

            all_outcomes, _ = _match_predictions_to_gt(
                pred_xyxy, gt_xyxy, gt_bands, iou_thresh, ignore_iou_thresh
            )
            for i, (is_tp, matched_j, is_ignored, _) in enumerate(all_outcomes):
                if is_ignored or pred_dists[i] > 400.0:
                    continue
                if is_tp and matched_j is not None:
                    b = gt_bands[matched_j]
                    if b in bands:
                        ap_scores[b].append(float(pred_conf[i]))
                        ap_tp_flags[b].append(1)
                        ap_all_scores.append(float(pred_conf[i]))
                        ap_all_tp.append(1)
                else:
                    p_band = "0-200m" if pred_dists[i] <= 200.0 else "200-400m"
                    ap_scores[p_band].append(float(pred_conf[i]))
                    ap_tp_flags[p_band].append(0)
                    ap_all_scores.append(float(pred_conf[i]))
                    ap_all_tp.append(0)

            keep = pred_conf >= conf_thresh
            op_boxes = pred_xyxy[keep]
            op_dists = pred_dists[keep]
            op_outcomes, matched_gt = _match_predictions_to_gt(
                op_boxes, gt_xyxy, gt_bands, iou_thresh, ignore_iou_thresh
            )

            for i, (is_tp, matched_j, is_ignored, _) in enumerate(op_outcomes):
                if is_ignored or op_dists[i] > 400.0:
                    continue
                if is_tp and matched_j is not None:
                    b = gt_bands[matched_j]
                    if b in bands:
                        stats[b]["tp"] += 1
                        tid = int(gt_track_ids[matched_j])
                        if tid not in track_first_tp[b]:
                            track_first_tp[b][tid] = frame_idx
                else:
                    p_band = "0-200m" if op_dists[i] <= 200.0 else "200-400m"
                    stats[p_band]["fp"] += 1

            for j, b in enumerate(gt_bands):
                if j not in matched_gt and b in bands:
                    stats[b]["fn"] += 1

        for b in bands:
            for tid, enter_idx in track_first_gt[b].items():
                vehicles_total[b] += 1
                if tid in track_first_tp[b]:
                    vehicles_detected[b] += 1
                    ttfd_s = max(0.0, (track_first_tp[b][tid] - enter_idx) / sample_fps)
                    ttfd_per_vehicle[b].append(ttfd_s)
                else:
                    vehicles_missed[b] += 1

    duration_min = (n_frames / sample_fps) / 60.0
    out = {}
    total_gt_both = 0

    for b in bands:
        tp, fp, fn = stats[b]["tp"], stats[b]["fp"], stats[b]["fn"]
        gt_count = tp + fn
        total_gt_both += gt_count

        det_rate = tp / gt_count if gt_count > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        fa_per_min = fp / duration_min if duration_min > 0 else 0.0
        ap = _compute_ap(np.array(ap_scores[b]), np.array(ap_tp_flags[b]), gt_count)

        v_tot = vehicles_total[b]
        v_det = vehicles_detected[b]
        v_miss = vehicles_missed[b]
        track_recall = v_det / v_tot if v_tot > 0 else 0.0
        ttfd_mean = float(np.mean(ttfd_per_vehicle[b])) if ttfd_per_vehicle[b] else None
        ttfd_median = float(np.median(ttfd_per_vehicle[b])) if ttfd_per_vehicle[b] else None

        out[b] = {
            "GT_boxes": gt_count,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Detection_rate": round(det_rate, 3),
            "Precision": round(precision, 3),
            "False_alarms_per_min": round(fa_per_min, 2),
            "Vehicles_total": v_tot,
            "Vehicles_detected": v_det,
            "Vehicles_missed": v_miss,
            "Vehicle_track_recall": round(track_recall, 3),
            "TTFD_mean_s": round(ttfd_mean, 2) if ttfd_mean is not None else None,
            "TTFD_median_s": round(ttfd_median, 2) if ttfd_median is not None else None,
            f"AP@{iou_tag}": round(ap, 3),
        }

    out[f"overall_mAP@{iou_tag}"] = round(
        _compute_ap(np.array(ap_all_scores), np.array(ap_all_tp), total_gt_both), 3
    )
    out["ignored_gt_over_400m"] = ignored_over_400m
    out["frames"] = n_frames
    out["duration_min"] = round(duration_min, 3)
    return out


def _save_worst_fp_frames(
    cached_clips: dict[str, list[tuple]],
    conf_thresh: float,
    iou_thresh: float,
    ignore_iou_thresh: float,
    out_dir: Path,
    top_k_per_clip: int = 5,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for clip_id, clip_data in cached_clips.items():
        scored_frames = []
        for img_path, gt_xyxy, gt_bands, _, pred_xyxy, pred_conf, pred_dists in clip_data:
            keep = pred_conf >= conf_thresh
            op_boxes = pred_xyxy[keep]
            op_confs = pred_conf[keep]
            op_dists = pred_dists[keep]
            outcomes, matched_gt = _match_predictions_to_gt(
                op_boxes, gt_xyxy, gt_bands, iou_thresh, ignore_iou_thresh
            )
            fp_count = sum(
                1 for i, (is_tp, _, is_ignored, _) in enumerate(outcomes)
                if not is_tp and not is_ignored and op_dists[i] <= 400.0
            )
            scored_frames.append((fp_count, img_path, gt_xyxy, gt_bands, op_boxes, op_confs, op_dists, outcomes, matched_gt))

        scored_frames.sort(key=lambda x: x[0], reverse=True)
        for rank, (fp_cnt, img_path, gt_xyxy, gt_bands, op_boxes, op_confs, op_dists, outcomes, matched_gt) in enumerate(
            scored_frames[:top_k_per_clip], start=1
        ):
            img = cv2.imread(str(img_path))

            for j, (box, band) in enumerate(zip(gt_xyxy, gt_bands)):
                x1, y1, x2, y2 = map(int, box)
                if band == "out_of_range":
                    color = (160, 160, 160)
                elif j in matched_gt:
                    color = (0, 220, 0)
                else:
                    color = (0, 165, 255)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            for i, (is_tp, _, is_ignored, max_iou) in enumerate(outcomes):
                x1, y1, x2, y2 = map(int, op_boxes[i])
                if is_ignored or op_dists[i] > 400.0:
                    cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 100), 1)
                    cv2.putText(
                        img,
                        f"IGN {op_confs[i]:.2f} ({op_dists[i]:.0f}m)",
                        (x1, max(15, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.40,
                        (200, 200, 100),
                        1,
                    )
                elif is_tp:
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 140, 0), 2)
                    cv2.putText(
                        img,
                        f"TP {op_confs[i]:.2f}",
                        (x1, min(img.shape[0] - 5, y2 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 140, 0),
                        1,
                    )
                else:
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        img,
                        f"FP {op_confs[i]:.2f} ({op_dists[i]:.0f}m) iou={max_iou:.2f}",
                        (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 0, 255),
                        1,
                    )

            cv2.rectangle(img, (10, 10), (880, 38), (20, 20, 20), -1)
            cv2.putText(
                img,
                f"IoU>={iou_thresh:.2f} (Ign>={ignore_iou_thresh:.2f}) | Green=GT Orange=FN Blue=TP Red=FP Gray=GT>400m",
                (18, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
            )

            save_path = out_dir / f"{clip_id}_rank{rank}_fp{fp_cnt}_{img_path.name}"
            cv2.imwrite(str(save_path), img)


def _run_raw_inference_cache(
    weights_path: Path,
    imgsz: int,
    nms_iou: float,
    eval_labels_dir: Path,
) -> dict[str, list[tuple]]:
    eval_imgs_dir = FRAMES_DIR / "eval"
    eval_imgs = sorted(eval_imgs_dir.glob("*.jpg"))

    model = YOLO(str(weights_path), task="detect")
    clip_frames: dict[str, list[Path]] = defaultdict(list)
    for img_path in eval_imgs:
        clip_frames[_extract_clip_id(img_path.stem)].append(img_path)

    raw_cache: dict[str, list[tuple]] = {}
    for clip_id, imgs in sorted(clip_frames.items()):
        frames_gt = []
        raw_items = []
        for img_path in imgs:
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            gt_xyxy = load_gt_boxes(eval_labels_dir / f"{img_path.stem}.txt", w, h)
            frames_gt.append(gt_xyxy)

            res = model.predict(source=str(img_path), imgsz=imgsz, conf=0.01, iou=nms_iou, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                pred_xyxy = res.boxes.xyxy.cpu().numpy()
                pred_conf = res.boxes.conf.cpu().numpy()
                order = np.argsort(-pred_conf)
                pred_xyxy = pred_xyxy[order]
                pred_conf = pred_conf[order]
            else:
                pred_xyxy = np.empty((0, 4), dtype=np.float32)
                pred_conf = np.empty((0,), dtype=np.float32)

            raw_items.append((img_path, w, h, gt_xyxy, pred_xyxy, pred_conf))

        track_ids_per_frame = _assign_gt_track_ids(frames_gt, max_frame_gap=1)
        raw_cache[clip_id] = [
            (img_path, w, h, gt_xyxy, tids, pred_xyxy, pred_conf)
            for (img_path, w, h, gt_xyxy, pred_xyxy, pred_conf), tids in zip(raw_items, track_ids_per_frame)
        ]

    return raw_cache


def _apply_fov_geometry(
    raw_cache: dict[str, list[tuple]],
    car_length_m: float,
    fov_long_edge_deg: float,
) -> dict[str, list[tuple]]:
    cached_clips: dict[str, list[tuple]] = {}
    for clip_id, items in raw_cache.items():
        clip_data = []
        for img_path, w, h, gt_xyxy, gt_track_ids, pred_xyxy, pred_conf in items:
            gt_dists = estimate_distance_m(gt_xyxy, w, h, car_length_m, fov_long_edge_deg)
            gt_bands = [
                "0-200m" if d <= 200.0 else ("200-400m" if d <= 400.0 else "out_of_range")
                for d in gt_dists
            ]
            pred_dists = estimate_distance_m(pred_xyxy, w, h, car_length_m, fov_long_edge_deg)
            clip_data.append((img_path, gt_xyxy, gt_bands, gt_track_ids, pred_xyxy, pred_conf, pred_dists))
        cached_clips[clip_id] = clip_data
    return cached_clips


def evaluate_on_eval_split(
    weights_path: Path = BEST_PT_PATH,
    conf_thresh: float = 0.14,
    imgsz: int = 1920,
    iou_thresh: float = 0.40,
    ignore_iou_thresh: float = 0.15,
    nms_iou: float = 0.35,
    sample_fps: float = 2.0,
    car_length_m: float = 4.5,
    fov_long_edge_deg: float = 82.0,
    eval_labels_dir: Path | None = None,
    save_fp_vis_dir: Path | None = None,
    save_report_path: Path | None = EVAL_REPORT_PATH,
) -> dict:
    resolved_labels_dir = _resolve_eval_labels_dir(eval_labels_dir)
    print(f"Evaluating {weights_path.name} against labels dir: {resolved_labels_dir.resolve()}")

    raw_cache = _run_raw_inference_cache(weights_path, imgsz, nms_iou, resolved_labels_dir)
    cached_clips = _apply_fov_geometry(raw_cache, car_length_m, fov_long_edge_deg)

    by_video = {}
    for clip_id, clip_data in cached_clips.items():
        by_video[clip_id] = _compute_subset_metrics(
            {clip_id: clip_data}, conf_thresh, iou_thresh, ignore_iou_thresh, sample_fps
        )

    results = {
        "weights_used": str(weights_path),
        "labels_dir_used": str(resolved_labels_dir),
        "conf_thresh_used": conf_thresh,
        "iou_thresh_used": iou_thresh,
        "ignore_iou_thresh_used": ignore_iou_thresh,
        "nms_iou_used": nms_iou,
        "fov_deg_used": fov_long_edge_deg,
        "by_video": by_video,
        "ALL_EVAL": _compute_subset_metrics(
            cached_clips, conf_thresh, iou_thresh, ignore_iou_thresh, sample_fps
        ),
    }

    if save_report_path is not None:
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        save_report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved evaluation report to: {save_report_path.resolve()}")

    if save_fp_vis_dir is not None:
        _save_worst_fp_frames(
            cached_clips, conf_thresh, iou_thresh, ignore_iou_thresh, save_fp_vis_dir, top_k_per_clip=5
        )
        print(f"Saved worst FP debug frames to: {save_fp_vis_dir.resolve()}")

    return results


def analyze_fov_sensitivity(
    weights_path: Path = BEST_PT_PATH,
    conf_thresh: float = 0.14,
    imgsz: int = 1920,
    fov_values_deg: tuple[float, ...] = (70.0, 82.0, 94.0),
    iou_thresh: float = 0.40,
    ignore_iou_thresh: float = 0.15,
    nms_iou: float = 0.35,
    sample_fps: float = 2.0,
    car_length_m: float = 4.5,
    eval_labels_dir: Path | None = None,
    save_report_path: Path | None = FOV_REPORT_PATH,
) -> dict:
    resolved_labels_dir = _resolve_eval_labels_dir(eval_labels_dir)
    raw_cache = _run_raw_inference_cache(weights_path, imgsz, nms_iou, resolved_labels_dir)
    sensitivity_report = {}

    for fov in fov_values_deg:
        cached_clips = _apply_fov_geometry(raw_cache, car_length_m, fov)
        all_eval = _compute_subset_metrics(
            cached_clips, conf_thresh, iou_thresh, ignore_iou_thresh, sample_fps
        )
        eval2 = _compute_subset_metrics(
            {"eval_2": cached_clips["eval_2"]}, conf_thresh, iou_thresh, ignore_iou_thresh, sample_fps
        ) if "eval_2" in cached_clips else None

        px_200 = round(distance_to_px_threshold(200.0, imgsz, car_length_m, fov), 1)
        px_400 = round(distance_to_px_threshold(400.0, imgsz, car_length_m, fov), 1)

        sensitivity_report[f"FOV_{int(fov)}deg"] = {
            "px_threshold_200m": px_200,
            "px_threshold_400m": px_400,
            "ALL_EVAL": all_eval,
            "eval_2_only": eval2,
        }

    if save_report_path is not None:
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        save_report_path.write_text(json.dumps(sensitivity_report, indent=2), encoding="utf-8")
        print(f"Saved FOV sensitivity report to: {save_report_path.resolve()}")

    return sensitivity_report