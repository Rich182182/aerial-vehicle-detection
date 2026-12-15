from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_VIDEOS_DIR = DATA_DIR / "raw_videos"
FRAMES_DIR = DATA_DIR / "frames"
LABELS_DIR = DATA_DIR / "labels"
FINAL_LABELS_DIR = DATA_DIR / "final_labels"
YOLO_DATASET_DIR = DATA_DIR / "yolo_dataset"
VIDEO_META_PATH = DATA_DIR / "video_meta.json"
LABELS_AUTO_DIR = DATA_DIR / "labels_auto"

WEIGHTS_DIR = PROJECT_ROOT / "weights"
TEACHER_WEIGHTS_PATH = WEIGHTS_DIR / "teacher" / "yolo11x.pt"

CONFIGS_DIR = PROJECT_ROOT / "configs"
DATASET_YAML_PATH = CONFIGS_DIR / "dataset.yaml"
INIT_WEIGHTS_PATH = CONFIGS_DIR / "yolo11_p3p4_sub500k_init.pt"
MODEL_YAML_PATH = CONFIGS_DIR / "yolo11n_sub500k.yaml"

RUNS_DIR = PROJECT_ROOT / "runs" / "detect"
BEST_PT_PATH = RUNS_DIR / "yolo11_p3p4_sub500k_v2" / "weights" / "best.pt"
BEST_ONNX_PATH = RUNS_DIR / "yolo11_p3p4_sub500k_v2" / "weights" / "best.onnx"
BEST_ENGINE_PATH = RUNS_DIR / "yolo11_p3p4_sub500k_v2" / "weights" / "best_fp16.engine"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EVAL_DEBUG_DIR = OUTPUTS_DIR / "eval_fp_debug"
EVAL_REPORT_PATH = OUTPUTS_DIR / "eval_report.json"
FOV_REPORT_PATH = OUTPUTS_DIR / "fov_sensitivity.json"
BENCHMARK_JSON_PATH = OUTPUTS_DIR / "benchmark_results.json"
BENCHMARK_CHART_PATH = OUTPUTS_DIR / "benchmark_charts.png"