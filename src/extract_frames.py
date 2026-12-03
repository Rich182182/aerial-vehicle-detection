import json
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_VIDEOS_DIR = PROJECT_ROOT / "data" / "raw_videos"
FRAMES_DIR = PROJECT_ROOT / "data" / "frames"
META_PATH = PROJECT_ROOT / "data" / "video_meta.json"


def extract_frames(
    raw_dir: Path = RAW_VIDEOS_DIR,
    frames_dir: Path = FRAMES_DIR,
    meta_path: Path = META_PATH,
    target_fps: float = 2.0,
) -> dict:
    """Extract frames at a fixed target FPS and save source video metadata."""
    video_files = sorted(raw_dir.glob("*.mp4"))
    if not video_files:
        raise FileNotFoundError(f"No .mp4 files found in {raw_dir}")

    metadata = {}
    print(f"{'Video':<25} | {'Split':<6} | {'Resolution':<11} | {'FPS':<6} | {'Step':<5} | {'Saved'}")
    print("-" * 75)

    for video_path in video_files:
        split = "eval" if video_path.stem.startswith("eval") else "train"
        out_dir = frames_dir / split
        out_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Adapt sampling step automatically to 24 FPS and 30 FPS videos
        step = max(1, round(fps / target_fps))
        prefix = "_".join(video_path.stem.split("_")[:2])

        frame_idx = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                frame_name = f"{prefix}_{frame_idx:05d}.jpg"
                cv2.imwrite(
                    str(out_dir / frame_name),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                saved_count += 1

            frame_idx += 1

        cap.release()

        metadata[prefix] = {
            "filename": video_path.name,
            "split": split,
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "total_frames": total_frames,
            "extract_step": step,
            "extracted_frames": saved_count,
        }

        res_str = f"{width}x{height}"
        print(f"{video_path.name:<25} | {split:<6} | {res_str:<11} | {fps:<6.1f} | {step:<5} | {saved_count}")

    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved metadata to {meta_path}")
    return metadata


if __name__ == "__main__":
    extract_frames(target_fps=2.0)