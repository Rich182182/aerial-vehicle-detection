from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

from src.config import FRAMES_DIR, LABELS_DIR, OUTPUTS_DIR, RAW_VIDEOS_DIR
from src.evaluate import estimate_distance_m, load_gt_boxes


def export_eval_comparison_frames(
    weights_path: Path,
    conf_thresh: float,
    imgsz: int = 1920,
    max_samples: int = 6,
    car_length_m: float = 4.5,
    fov_long_edge_deg: float = 82.0,
) -> Path:
    """Save GT (green) vs Prediction (red) comparison frames on the eval split."""
    out_dir = OUTPUTS_DIR / "eval_frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_imgs = sorted((FRAMES_DIR / "eval").glob("*.jpg"))
    if not eval_imgs:
        raise FileNotFoundError("No eval frames found in data/frames/eval.")

    indices = np.linspace(0, len(eval_imgs) - 1, min(max_samples, len(eval_imgs)), dtype=int)
    model = YOLO(str(weights_path))

    for idx in indices:
        img_path = eval_imgs[int(idx)]
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        gt_xyxy = load_gt_boxes(LABELS_DIR / "eval" / f"{img_path.stem}.txt", w, h)
        for x1, y1, x2, y2 in gt_xyxy.astype(int):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)

        res = model.predict(source=str(img_path), imgsz=imgsz, conf=conf_thresh, iou=0.50, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred_xyxy = res.boxes.xyxy.cpu().numpy()
            pred_conf = res.boxes.conf.cpu().numpy()
            dists = estimate_distance_m(pred_xyxy, w, h, car_length_m, fov_long_edge_deg)

            for (x1, y1, x2, y2), conf, dist in zip(pred_xyxy.astype(int), pred_conf, dists):
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 60, 255), 2)
                label = f"{conf:.2f} | {dist:.0f}m"
                cv2.putText(img, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 60, 255), 1)

        cv2.putText(
            img,
            f"{img_path.stem} | Green: GT | Red: Pred",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
        )
        cv2.imwrite(str(out_dir / f"vis_{img_path.name}"), img)

    print(f"Saved {len(indices)} visual comparison frames to {out_dir}")
    return out_dir


def render_eval_demo_video(
    weights_path: Path,
    conf_thresh: float,
    imgsz: int = 1920,
    car_length_m: float = 4.5,
    fov_long_edge_deg: float = 82.0,
) -> list[Path]:
    """Render annotated demo MP4 videos for all eval_*.mp4 clips in data/raw_videos."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    rendered_paths = []

    for video_path in sorted(RAW_VIDEOS_DIR.glob("eval_*.mp4")):
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_path = OUTPUTS_DIR / f"demo_{video_path.stem}.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            res = model.predict(source=frame, imgsz=imgsz, conf=conf_thresh, iou=0.50, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                pred_xyxy = res.boxes.xyxy.cpu().numpy()
                pred_conf = res.boxes.conf.cpu().numpy()
                dists = estimate_distance_m(pred_xyxy, w, h, car_length_m, fov_long_edge_deg)

                for (x1, y1, x2, y2), conf, dist in zip(pred_xyxy.astype(int), pred_conf, dists):
                    color = (0, 200, 0) if dist <= 200.0 else (0, 165, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        f"vehicle {conf:.2f} ({dist:.0f}m)",
                        (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                    )

            writer.write(frame)

        cap.release()
        writer.release()
        rendered_paths.append(out_path)
        print(f"Rendered detector demo video: {out_path}")

    return rendered_paths


def render_ground_truth_videos(
    splits: tuple[str, ...] = ("train", "eval"),
    playback_fps: float = 4.0,
    car_length_m: float = 4.5,
    fov_long_edge_deg: float = 82.0,
) -> list[Path]:
    """
    Render flicker-free MP4 showcase videos of verified ground-truth annotations
    directly from sampled frames and YOLO labels for each video clip.
    """
    out_dir = OUTPUTS_DIR / "gt_showcase"
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered_paths = []

    for split in splits:
        frames_split_dir = FRAMES_DIR / split
        labels_split_dir = LABELS_DIR / split

        grouped: dict[str, list[Path]] = defaultdict(list)
        for img_path in sorted(frames_split_dir.glob("*.jpg")):
            clip_id = "_".join(img_path.stem.split("_")[:2])
            grouped[clip_id].append(img_path)

        for clip_id, imgs in sorted(grouped.items()):
            first_img = cv2.imread(str(imgs[0]))
            h, w = first_img.shape[:2]

            out_path = out_dir / f"gt_{clip_id}.mp4"
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), playback_fps, (w, h))

            for img_path in imgs:
                frame = cv2.imread(str(img_path))
                gt_xyxy = load_gt_boxes(labels_split_dir / f"{img_path.stem}.txt", w, h)
                dists = estimate_distance_m(gt_xyxy, w, h, car_length_m, fov_long_edge_deg)

                near_cnt = 0
                far_cnt = 0
                for (x1, y1, x2, y2), dist in zip(gt_xyxy.astype(int), dists):
                    if dist <= 200.0:
                        color = (0, 220, 0)
                        near_cnt += 1
                    elif dist <= 400.0:
                        color = (0, 165, 255)
                        far_cnt += 1
                    else:
                        color = (180, 180, 180)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                header = f"{img_path.stem} | Total GT: {len(gt_xyxy)} (0-200m: {near_cnt}, 200-400m: {far_cnt})"
                cv2.putText(frame, header, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                writer.write(frame)

            writer.release()
            rendered_paths.append(out_path)
            print(f"Rendered GT showcase video: {out_path} ({len(imgs)} labeled frames)")

    return rendered_paths