from pathlib import Path
import numpy as np

from src.config import LABELS_AUTO_DIR, LABELS_DIR


def load_yolo_boxes(txt_path: Path) -> np.ndarray:
    """Load YOLO normalized boxes and convert to [x1, y1, x2, y2] array."""
    if not txt_path.exists():
        return np.empty((0, 4), dtype=np.float32)

    boxes = []
    for line in txt_path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, xc, yc, w, h = map(float, parts[:5])
        boxes.append([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2])

    return np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 4), dtype=np.float32)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two sets of [x1, y1, x2, y2] boxes."""
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = area_a[:, None] + area_b[None, :] - inter_area
    return np.where(union_area > 0, inter_area / union_area, 0.0)


def compare_labels(splits: tuple[str, ...] = ("train", "eval")) -> dict:
    """Compare raw auto-labels against manually corrected labels."""
    report = {}

    for split in splits:
        auto_dir = LABELS_AUTO_DIR / split
        clean_dir = LABELS_DIR / split
        if not auto_dir.exists() or not clean_dir.exists():
            continue

        all_files = sorted(set(p.name for p in auto_dir.glob("*.txt") if p.name != "classes.txt"))
        stats = {"auto_total": 0, "final_total": 0, "unchanged": 0, "fixed": 0, "added": 0, "removed": 0}

        for fname in all_files:
            auto_boxes = load_yolo_boxes(auto_dir / fname)
            clean_boxes = load_yolo_boxes(clean_dir / fname)

            stats["auto_total"] += len(auto_boxes)
            stats["final_total"] += len(clean_boxes)

            if len(auto_boxes) == 0:
                stats["added"] += len(clean_boxes)
                continue
            if len(clean_boxes) == 0:
                stats["removed"] += len(auto_boxes)
                continue

            iou_mat = compute_iou_matrix(auto_boxes, clean_boxes)
            matched_auto = set()
            matched_clean = set()

            # Greedy matching from highest IoU down to 0.5 threshold
            while True:
                max_idx = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
                max_iou = iou_mat[max_idx]
                if max_iou < 0.5:
                    break

                i, j = int(max_idx[0]), int(max_idx[1])
                matched_auto.add(i)
                matched_clean.add(j)

                if max_iou >= 0.90:
                    stats["unchanged"] += 1
                else:
                    stats["fixed"] += 1

                iou_mat[i, :] = -1.0
                iou_mat[:, j] = -1.0

            stats["removed"] += len(auto_boxes) - len(matched_auto)
            stats["added"] += len(clean_boxes) - len(matched_clean)

        report[split] = stats
        print(
            f"[{split}] Auto: {stats['auto_total']} -> Final: {stats['final_total']} | "
            f"Added: {stats['added']}, Removed: {stats['removed']}, "
            f"Fixed: {stats['fixed']}, Unchanged: {stats['unchanged']}"
        )

    return report


if __name__ == "__main__":
    compare_labels()