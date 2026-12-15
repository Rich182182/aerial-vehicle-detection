import shutil
from pathlib import Path
import numpy as np
from PIL import Image

from src.config import DATA_DIR, FRAMES_DIR, LABELS_DIR
from src.evaluate import estimate_distance_m, xywhn_to_xyxy

BACKUP_LABELS_DIR = DATA_DIR / "train_labels"


def filter_distant_labels(
    max_distance_m: float = 500.0,
    car_length_m: float = 4.5,
    fov_long_edge_deg: float = 82.0,
    splits: tuple[str, ...] = ("train", "eval"),
    create_backup: bool = True,
) -> dict:
    """
    Remove ground-truth annotations beyond `max_distance_m` from data/labels/<split>/
    before running label_diff comparisons and dataset splits.
    """
    if create_backup and LABELS_DIR.exists() and not BACKUP_LABELS_DIR.exists():
        shutil.copytree(LABELS_DIR, BACKUP_LABELS_DIR)
        print(f"Created safety backup of raw manual labels at {BACKUP_LABELS_DIR}")

    summary = {}

    for split in splits:
        frames_dir = FRAMES_DIR / split
        labels_dir = LABELS_DIR / split
        if not frames_dir.exists() or not labels_dir.exists():
            continue

        total_before = 0
        total_kept = 0
        total_removed = 0

        for txt_path in sorted(labels_dir.glob("*.txt")):
            if txt_path.name == "classes.txt":
                continue

            img_path = frames_dir / f"{txt_path.stem}.jpg"
            if not img_path.exists():
                continue

            with Image.open(img_path) as im:
                img_w, img_h = im.size

            raw_lines = [line.strip() for line in txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not raw_lines:
                continue

            boxes_xywhn = []
            valid_lines = []
            for line in raw_lines:
                parts = line.split()
                if len(parts) >= 5:
                    boxes_xywhn.append([float(v) for v in parts[1:5]])
                    valid_lines.append(line)

            if not boxes_xywhn:
                continue

            boxes_xyxy = xywhn_to_xyxy(np.array(boxes_xywhn, dtype=np.float32), img_w, img_h)
            distances = estimate_distance_m(boxes_xyxy, img_w, img_h, car_length_m, fov_long_edge_deg)

            kept_lines = [line for line, dist in zip(valid_lines, distances) if dist <= max_distance_m]

            total_before += len(valid_lines)
            total_kept += len(kept_lines)
            total_removed += len(valid_lines) - len(kept_lines)

            txt_path.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")

        summary[split] = {
            "before": total_before,
            "kept": total_kept,
            "removed": total_removed,
        }
        print(
            f"[{split}] Range filter <= {max_distance_m:.0f}m | "
            f"Before: {total_before} -> Kept: {total_kept} (Removed >{max_distance_m:.0f}m: {total_removed})"
        )

    return summary


if __name__ == "__main__":
    filter_distant_labels(max_distance_m=500.0)