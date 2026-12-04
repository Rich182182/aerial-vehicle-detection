import shutil
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

from src.config import FRAMES_DIR, LABELS_AUTO_DIR, LABELS_DIR, TEACHER_WEIGHTS_PATH

# COCO class IDs to merge into single class 0 ('vehicle'):
# 2: car, 3: motorcycle, 5: bus, 7: truck
VEHICLE_COCO_CLASSES = [2, 3, 5, 7]


def auto_label_dataset(
    weights_path: Path = TEACHER_WEIGHTS_PATH,
    imgsz: int = 1920,
    conf: float = 0.20,
    iou: float = 0.50,
    splits: tuple[str, ...] = ("train", "eval"),
) -> dict:
    """Run pretrained teacher detector on extracted frames and save YOLO labels."""
    weights_path = Path(weights_path)
    if weights_path.parent == Path("."):
        weights_path = TEACHER_WEIGHTS_PATH.parent / weights_path.name
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    summary = {}

    for split in splits:
        img_dir = FRAMES_DIR / split
        if not img_dir.exists():
            print(f"Skipping '{split}': directory {img_dir} does not exist.")
            continue

        image_paths = sorted(img_dir.glob("*.jpg"))
        if not image_paths:
            print(f"Skipping '{split}': no images found in {img_dir}.")
            continue

        auto_split_dir = LABELS_AUTO_DIR / split
        work_split_dir = LABELS_DIR / split
        auto_split_dir.mkdir(parents=True, exist_ok=True)
        work_split_dir.mkdir(parents=True, exist_ok=True)

        # Write classes.txt for annotation tools
        for target_dir in (auto_split_dir, work_split_dir):
            with open(target_dir / "classes.txt", "w", encoding="utf-8") as f:
                f.write("vehicle\n")

        total_boxes = 0

        for img_path in tqdm(image_paths, desc=f"Auto-labeling [{split}]"):
            results = model.predict(
                source=str(img_path),
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                classes=VEHICLE_COCO_CLASSES,
                half=True,
                verbose=False,
            )

            lines = []
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for xywhn in boxes.xywhn.cpu().numpy():
                    x_c, y_c, w, h = xywhn
                    lines.append(f"0 {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")

            label_filename = f"{img_path.stem}.txt"
            auto_label_path = auto_split_dir / label_filename
            work_label_path = work_split_dir / label_filename

            with open(auto_label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))

            # Copy raw auto-labels to working labels/ directory for manual review
            shutil.copy2(auto_label_path, work_label_path)
            total_boxes += len(lines)

        summary[split] = {
            "images": len(image_paths),
            "auto_boxes": total_boxes,
            "avg_boxes_per_img": round(total_boxes / len(image_paths), 2),
        }
        print(
            f"[{split}] Processed {len(image_paths)} images | "
            f"Detected {total_boxes} boxes ({summary[split]['avg_boxes_per_img']} / frame)"
        )

    return summary


if __name__ == "__main__":
    auto_label_dataset()