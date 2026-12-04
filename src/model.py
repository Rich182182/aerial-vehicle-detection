from pathlib import Path
import yaml
import ultralytics
from ultralytics import YOLO

from src.config import CONFIGS_DIR, MODEL_YAML_PATH


def count_parameters(model: YOLO) -> int:
    """Return total number of parameters in the underlying PyTorch module."""
    return sum(p.numel() for p in model.model.parameters())


def build_sub500k_config(max_params: int = 500_000) -> tuple[Path, int]:
    """
    Generate configs/yolo11n_sub500k.yaml by scaling down YOLO11 channel width
    until total parameter count is strictly below max_params.
    """
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    base_cfg_path = Path(ultralytics.__file__).parent / "cfg" / "models" / "11" / "yolo11.yaml"
    base_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))

    for width_mult in (0.10, 0.09375, 0.085, 0.078125):
        cfg = dict(base_cfg)
        cfg["nc"] = 1
        cfg["scales"] = {"n": [0.33, width_mult, 512]}
        MODEL_YAML_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        probe_model = YOLO(str(MODEL_YAML_PATH))
        total_params = count_parameters(probe_model)
        if total_params < max_params:
            print(
                f"Saved model config: {MODEL_YAML_PATH} | "
                f"depth=0.33, width={width_mult}, max_channels=512 | "
                f"params={total_params:,} (< {max_params:,})"
            )
            return MODEL_YAML_PATH, total_params

    raise RuntimeError(f"Unable to configure YOLO11 below {max_params} parameters.")