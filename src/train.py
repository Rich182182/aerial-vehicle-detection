from ultralytics import YOLO

from src.config import DATASET_YAML_PATH, MODEL_YAML_PATH, RUNS_DIR


def train_detector(
    epochs: int = 100,
    imgsz: int = 1920,
    batch: int = 4,
    run_name: str = "yolo11n_sub500k_1920",
):
    """Train sub-500k YOLO11 detector on internal train/val split."""
    if not DATASET_YAML_PATH.exists():
        raise FileNotFoundError(f"Missing dataset config: {DATASET_YAML_PATH}")
    if not MODEL_YAML_PATH.exists():
        raise FileNotFoundError(f"Missing model config: {MODEL_YAML_PATH}")

    model = YOLO(str(MODEL_YAML_PATH))
    return model.train(
        data=str(DATASET_YAML_PATH),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=0,
        amp=True,
        patience=25,
        close_mosaic=15,
        optimizer="AdamW",
        lr0=0.002,
        scale=0.5,
        fliplr=0.5,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
    )