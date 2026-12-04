from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_VIDEOS_DIR = DATA_DIR / "raw_videos"
FRAMES_DIR = DATA_DIR / "frames"
LABELS_DIR = DATA_DIR / "labels"
YOLO_DATASET_DIR = DATA_DIR / "yolo_dataset"
VIDEO_META_PATH = DATA_DIR / "video_meta.json"
LABELS_AUTO_DIR = DATA_DIR / "labels_auto"
TEACHER_WEIGHTS_PATH = PROJECT_ROOT / "weights" / "teacher" / "yolo11x.pt"

CONFIGS_DIR = PROJECT_ROOT / "configs"
DATASET_YAML_PATH = CONFIGS_DIR / "dataset.yaml"
MODEL_YAML_PATH = CONFIGS_DIR / "yolo11n_sub500k.yaml"

RUNS_DIR = PROJECT_ROOT / "runs" / "detect"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"