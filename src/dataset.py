import shutil
from collections import defaultdict
from pathlib import Path
import yaml

from src.config import (
    CONFIGS_DIR,
    DATASET_YAML_PATH,
    FRAMES_DIR,
    LABELS_DIR,
    YOLO_DATASET_DIR,
)


def _copy_samples(img_paths: list[Path], subset_name: str, labels_src_dir: Path) -> int:
    """Copy images and normalized single-class YOLO labels into target subset."""
    img_dst_dir = YOLO_DATASET_DIR / "images" / subset_name
    lbl_dst_dir = YOLO_DATASET_DIR / "labels" / subset_name

    for img_path in img_paths:
        shutil.copy2(img_path, img_dst_dir / img_path.name)

        src_txt = labels_src_dir / f"{img_path.stem}.txt"
        dst_txt = lbl_dst_dir / f"{img_path.stem}.txt"

        clean_lines = []
        if src_txt.exists():
            for raw_line in src_txt.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if len(parts) >= 5:
                    parts[0] = "0"
                    clean_lines.append(" ".join(parts[:5]))

        dst_txt.write_text("\n".join(clean_lines) + ("\n" if clean_lines else ""), encoding="utf-8")

    return len(img_paths)


def build_dataset(
    val_ratio: float = 0.20,
    gap_frames: int = 3,
    val_video: str | None = None,
) -> Path:
    """
    Build YOLO train/val dataset strictly from data/frames/train (eval stays untouched)
    and write configs/dataset.yaml.

    If val_video is specified (e.g., 'train_A'), uses Leave-One-Video-Out split.
    Otherwise, uses chronological per-video split with an embargo gap of `gap_frames`.
    """
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    if YOLO_DATASET_DIR.exists():
        shutil.rmtree(YOLO_DATASET_DIR)

    for subset in ("train", "val"):
        (YOLO_DATASET_DIR / "images" / subset).mkdir(parents=True, exist_ok=True)
        (YOLO_DATASET_DIR / "labels" / subset).mkdir(parents=True, exist_ok=True)

    frames_train_dir = FRAMES_DIR / "train"
    labels_train_dir = LABELS_DIR / "train"

    grouped_imgs: dict[str, list[Path]] = defaultdict(list)
    for img_path in sorted(frames_train_dir.glob("*.jpg")):
        video_prefix = "_".join(img_path.stem.split("_")[:2])
        grouped_imgs[video_prefix].append(img_path)

    totals = {"train": 0, "val": 0, "dropped_gap": 0}

    for video_prefix, imgs in sorted(grouped_imgs.items()):
        if val_video is not None:
            if video_prefix == val_video:
                train_imgs, val_imgs, dropped = [], imgs, 0
            else:
                train_imgs, val_imgs, dropped = imgs, [], 0
        else:
            split_idx = max(1, int(round(len(imgs) * (1.0 - val_ratio))))
            val_start = min(len(imgs), split_idx + gap_frames)
            train_imgs = imgs[:split_idx]
            val_imgs = imgs[val_start:]
            dropped = val_start - split_idx

        totals["train"] += _copy_samples(train_imgs, "train", labels_train_dir)
        totals["val"] += _copy_samples(val_imgs, "val", labels_train_dir)
        totals["dropped_gap"] += dropped

        print(
            f"[{video_prefix}] train={len(train_imgs)} | "
            f"val={len(val_imgs)} | gap_dropped={dropped}"
        )

    dataset_cfg = {
        "path": YOLO_DATASET_DIR.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": {0: "vehicle"},
    }
    DATASET_YAML_PATH.write_text(yaml.safe_dump(dataset_cfg, sort_keys=False), encoding="utf-8")
    print(
        f"Dataset ready -> train={totals['train']}, val={totals['val']}, "
        f"gap_dropped={totals['dropped_gap']} | config={DATASET_YAML_PATH}"
    )
    return DATASET_YAML_PATH