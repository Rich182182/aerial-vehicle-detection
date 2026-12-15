from ultralytics import YOLO

from src.config import DATASET_YAML_PATH, INIT_WEIGHTS_PATH, MODEL_YAML_PATH, RUNS_DIR


def train_detector(
    epochs: int = 100,
    imgsz: int = 1920,
    batch: int = 4,
    run_name: str = "yolo11_p3p4_sub500k_v2",
):
    """Train sub-500k P3+P4 YOLO11 detector initialized with sliced COCO weights."""
    if not DATASET_YAML_PATH.exists():
        raise FileNotFoundError(f"Missing dataset config: {DATASET_YAML_PATH}")

    weights_source = INIT_WEIGHTS_PATH if INIT_WEIGHTS_PATH.exists() else MODEL_YAML_PATH
    if not weights_source.exists():
        raise FileNotFoundError(f"Missing model weights/config: {weights_source}")

    model = YOLO(str(weights_source))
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
        lr0=0.001,
        scale=0.5,
        degrees=15.0,
        flipud=0.5,
        fliplr=0.5,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
    )