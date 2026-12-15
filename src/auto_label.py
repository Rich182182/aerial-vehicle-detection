import gc
import shutil
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

from src.config import FRAMES_DIR, LABELS_AUTO_DIR, LABELS_DIR, TEACHER_WEIGHTS_PATH
from src.evaluate import xywhn_to_xyxy
from src.label_diff import compute_iou_matrix

# COCO class IDs merged into single class 0 ('vehicle'):
# 2: car, 3: motorcycle, 5: bus, 7: truck
VEHICLE_COCO_CLASSES = [2, 3, 5, 7]


def _resolve_weights_path(weights_path: str | Path) -> Path:
    """Resolve model filename into weights/teacher/ directory if no parent folder is given."""
    path = Path(weights_path)
    if path.parent == Path("."):
        path = TEACHER_WEIGHTS_PATH.parent / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _compute_ios_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise Intersection-over-Smaller (IoS) matrix to catch nested boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])

    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_area = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
    min_area = np.minimum(area_a[:, None], area_b[None, :])
    return np.where(min_area > 0.0, inter_area / min_area, 0.0)


def _suppress_duplicates(
    boxes_xywhn: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.45,
    ios_thresh: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove duplicate and nested bounding boxes via greedy IoU + IoS suppression."""
    if len(boxes_xywhn) <= 1:
        return boxes_xywhn, scores

    order = np.argsort(-scores)
    boxes_sorted = boxes_xywhn[order]
    scores_sorted = scores[order]

    xyxy = xywhn_to_xyxy(boxes_sorted, 1, 1)
    areas = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0]) * np.maximum(0.0, xyxy[:, 3] - xyxy[:, 1])

    keep_indices: list[int] = []
    suppressed = np.zeros(len(boxes_sorted), dtype=bool)

    for i in range(len(boxes_sorted)):
        if suppressed[i]:
            continue
        keep_indices.append(i)

        if i + 1 >= len(boxes_sorted):
            break

        rest_xyxy = xyxy[i + 1 :]
        inter_x1 = np.maximum(xyxy[i, 0], rest_xyxy[:, 0])
        inter_y1 = np.maximum(xyxy[i, 1], rest_xyxy[:, 1])
        inter_x2 = np.minimum(xyxy[i, 2], rest_xyxy[:, 2])
        inter_y2 = np.minimum(xyxy[i, 3], rest_xyxy[:, 3])

        inter_area = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
        union_area = areas[i] + areas[i + 1 :] - inter_area
        iou = np.where(union_area > 0.0, inter_area / union_area, 0.0)

        min_area = np.minimum(areas[i], areas[i + 1 :])
        ios = np.where(min_area > 0.0, inter_area / min_area, 0.0)

        suppressed[i + 1 :][(iou >= iou_thresh) | (ios >= ios_thresh)] = True

    return boxes_sorted[keep_indices], scores_sorted[keep_indices]


def _predict_split_boxes(
    weights_path: str | Path,
    image_paths: list[Path],
    imgsz: int,
    conf: float,
    iou: float,
    use_half: bool,
    desc: str,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run a single teacher detector and return deduplicated (xywhn, conf) per frame stem."""
    model = YOLO(str(_resolve_weights_path(weights_path)))
    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for img_path in tqdm(image_paths, desc=desc):
        results = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            classes=VEHICLE_COCO_CLASSES,
            half=use_half,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xywhn = boxes.xywhn.cpu().numpy().astype(np.float32)
            scores = boxes.conf.cpu().numpy().astype(np.float32)
            predictions[img_path.stem] = _suppress_duplicates(xywhn, scores, iou_thresh=0.45, ios_thresh=0.75)
        else:
            predictions[img_path.stem] = (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return predictions


def auto_label_dataset(
    primary_weights: str | Path = TEACHER_WEIGHTS_PATH,
    secondary_weights: str | Path | None = "rtdetr-x.pt",
    primary_imgsz: int = 1920,
    secondary_imgsz: int = 1280,
    primary_conf: float = 0.20,
    secondary_conf: float = 0.30,
    iou: float = 0.50,
    merge_iou: float = 0.40,
    merge_ios: float = 0.70,
    splits: tuple[str, ...] = ("train", "eval"),
    copy_to_work: bool = False,
) -> dict:
    """
    Generate deduplicated two-teacher auto-labels in data/labels_auto/<split>/.
    Never overwrites existing manual annotations in data/labels/<split>/.
    """
    summary = {}
    empty_boxes = np.empty((0, 4), dtype=np.float32)
    empty_scores = np.empty((0,), dtype=np.float32)

    for split in splits:
        img_dir = FRAMES_DIR / split
        if not img_dir.exists():
            continue

        image_paths = sorted(img_dir.glob("*.jpg"))
        if not image_paths:
            continue

        primary_preds = _predict_split_boxes(
            weights_path=primary_weights,
            image_paths=image_paths,
            imgsz=primary_imgsz,
            conf=primary_conf,
            iou=iou,
            use_half=True,
            desc=f"Teacher 1 (YOLO11x) [{split}]",
        )

        secondary_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if secondary_weights is not None:
            secondary_preds = _predict_split_boxes(
                weights_path=secondary_weights,
                image_paths=image_paths,
                imgsz=secondary_imgsz,
                conf=secondary_conf,
                iou=iou,
                use_half=False,
                desc=f"Teacher 2 (RT-DETR) [{split}]",
            )

        auto_split_dir = LABELS_AUTO_DIR / split
        auto_split_dir.mkdir(parents=True, exist_ok=True)
        (auto_split_dir / "classes.txt").write_text("vehicle\n", encoding="utf-8")

        if copy_to_work:
            work_split_dir = LABELS_DIR / split
            work_split_dir.mkdir(parents=True, exist_ok=True)
            if not (work_split_dir / "classes.txt").exists():
                (work_split_dir / "classes.txt").write_text("vehicle\n", encoding="utf-8")

        total_boxes = 0
        for img_path in image_paths:
            stem = img_path.stem
            b1, s1 = primary_preds.get(stem, (empty_boxes, empty_scores))
            b2, s2 = secondary_preds.get(stem, (empty_boxes, empty_scores))

            if len(b2) == 0:
                merged = b1
            elif len(b1) == 0:
                merged = b2
            else:
                xyxy1 = xywhn_to_xyxy(b1, 1, 1)
                xyxy2 = xywhn_to_xyxy(b2, 1, 1)
                iou_mat = compute_iou_matrix(xyxy2, xyxy1)
                ios_mat = _compute_ios_matrix(xyxy2, xyxy1)

                novel_mask = (iou_mat.max(axis=1) < merge_iou) & (ios_mat.max(axis=1) < merge_ios)
                if novel_mask.any():
                    combined_boxes = np.vstack([b1, b2[novel_mask]])
                    combined_scores = np.concatenate([s1 + 1.0, s2[novel_mask]])
                    merged, _ = _suppress_duplicates(
                        combined_boxes,
                        combined_scores,
                        iou_thresh=merge_iou,
                        ios_thresh=merge_ios,
                    )
                else:
                    merged = b1

            total_boxes += len(merged)
            lines = [f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for xc, yc, w, h in merged]
            auto_label_path = auto_split_dir / f"{stem}.txt"
            auto_label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            if copy_to_work:
                work_label_path = LABELS_DIR / split / f"{stem}.txt"
                if not work_label_path.exists():
                    shutil.copy2(auto_label_path, work_label_path)

        summary[split] = {
            "images": len(image_paths),
            "auto_boxes": total_boxes,
            "avg_boxes_per_img": round(total_boxes / len(image_paths), 2),
        }
        print(
            f"[{split}] Processed {len(image_paths)} images | "
            f"Merged auto boxes: {total_boxes} ({summary[split]['avg_boxes_per_img']} / frame)"
        )

    return summary


if __name__ == "__main__":
    auto_label_dataset()