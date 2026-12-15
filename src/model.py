from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

from src.config import CONFIGS_DIR, INIT_WEIGHTS_PATH, MODEL_YAML_PATH, TEACHER_WEIGHTS_PATH

VEHICLE_COCO_CLASSES = [2, 3, 5, 7]


def count_parameters(model: YOLO) -> int:
    """Return total number of parameters in the underlying PyTorch module."""
    return sum(p.numel() for p in model.model.parameters())


def _build_p3p4_yaml_dict(c1: int, c2: int, c3: int, c4: int) -> dict:
    """Create a 2-scale (P3/8 + P4/16) YOLO11 architecture with fine-grained channel widths."""
    return {
        "nc": 1,
        "scales": {
            "n": [0.50, 0.25, 512],
        },
        "backbone": [
            [-1, 1, "Conv", [c1, 3, 2]],
            [-1, 1, "Conv", [c2, 3, 2]],
            [-1, 2, "C3k2", [c3, False, 0.25]],
            [-1, 1, "Conv", [c3, 3, 2]],
            [-1, 2, "C3k2", [c4, False, 0.25]],
            [-1, 1, "Conv", [c4, 3, 2]],
            [-1, 2, "C3k2", [c4, True]],
            [-1, 1, "SPPF", [c4, 5]],
            [-1, 2, "C2PSA", [c4]],
        ],
        "head": [
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
            [[-1, 4], 1, "Concat", [1]],
            [-1, 2, "C3k2", [c3, False]],
            [-1, 1, "Conv", [c3, 3, 2]],
            [[-1, 8], 1, "Concat", [1]],
            [-1, 2, "C3k2", [c4, False]],
            [[11, 14], 1, "Detect", ["nc"]],
        ],
    }


def _transfer_sliced_coco_weights(student: YOLO, donor_weights: Path) -> int:
    """
    Slice matching channel prefixes from pretrained COCO yolo11n.pt into the compact
    P3+P4 student model, averaging COCO vehicle classes [2, 3, 5, 7] for the final head.
    """
    donor = YOLO(str(donor_weights))
    donor_sd = donor.model.state_dict()
    student_sd = student.model.state_dict()

    layer_map = {
        "0": "0",
        "1": "1",
        "2": "2",
        "3": "3",
        "4": "4",
        "5": "5",
        "6": "6",
        "7": "9",
        "8": "10",
        "11": "16",
        "12": "17",
        "14": "19",
    }

    transferred = 0
    with torch.no_grad():
        for s_key, s_tensor in student_sd.items():
            if not s_key.startswith("model."):
                continue
            parts = s_key.split(".")
            s_idx = parts[1]
            suffix = ".".join(parts[2:])

            if s_idx == "15" and suffix.startswith(("cv2.", "cv3.")):
                d_key = f"model.23.{suffix}"
                if d_key not in donor_sd:
                    continue
                d_tensor = donor_sd[d_key]

                if suffix.endswith(".2.weight") and s_tensor.shape[0] == 1 and d_tensor.shape[0] == 80:
                    in_ch = s_tensor.shape[1]
                    student_sd[s_key].copy_(d_tensor[VEHICLE_COCO_CLASSES, :in_ch].mean(dim=0, keepdim=True))
                    transferred += 1
                    continue
                if suffix.endswith(".2.bias") and s_tensor.shape[0] == 1 and d_tensor.shape[0] == 80:
                    student_sd[s_key].copy_(d_tensor[VEHICLE_COCO_CLASSES].mean(dim=0, keepdim=True))
                    transferred += 1
                    continue

                if s_tensor.ndim == d_tensor.ndim and all(s <= d for s, d in zip(s_tensor.shape, d_tensor.shape)):
                    slices = tuple(slice(0, s) for s in s_tensor.shape)
                    student_sd[s_key].copy_(d_tensor[slices])
                    transferred += 1
                continue

            if s_idx not in layer_map:
                continue

            d_key = f"model.{layer_map[s_idx]}.{suffix}"
            if d_key not in donor_sd:
                continue
            d_tensor = donor_sd[d_key]

            if s_tensor.ndim == d_tensor.ndim and all(s <= d for s, d in zip(s_tensor.shape, d_tensor.shape)):
                slices = tuple(slice(0, s) for s in s_tensor.shape)
                student_sd[s_key].copy_(d_tensor[slices])
                transferred += 1

    student.model.load_state_dict(student_sd)
    return transferred


def build_sub500k_config(
    max_params: int = 500_000,
    donor_weights_name: str = "yolo11n.pt",
) -> tuple[Path, Path, int]:
    """
    Build a sub-500k P3+P4 YOLO11 config maximized below `max_params`, initialize it
    via COCO weight slicing from yolo11n.pt, and save to configs/yolo11_p3p4_sub500k_init.pt.
    """
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    donor_path = TEACHER_WEIGHTS_PATH.parent / donor_weights_name
    donor_path.parent.mkdir(parents=True, exist_ok=True)

    channel_candidates = [
        (64, 128, 192, 352),
        (64, 96, 192, 352),
        (64, 96, 192, 320),
        (64, 96, 160, 320),
    ]

    for c1, c2, c3, c4 in channel_candidates:
        cfg = _build_p3p4_yaml_dict(c1, c2, c3, c4)
        MODEL_YAML_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        probe_model = YOLO(str(MODEL_YAML_PATH))
        total_params = count_parameters(probe_model)
        if total_params < max_params:
            transferred = _transfer_sliced_coco_weights(probe_model, donor_path)
            probe_model.save(str(INIT_WEIGHTS_PATH))
            print(
                f"Saved model config: {MODEL_YAML_PATH} | "
                f"P3+P4 channels=[{c1//4}, {c2//4}, {c3//4}, {c4//4}] | "
                f"params={total_params:,} (< {max_params:,}) | "
                f"COCO tensors transferred={transferred} -> {INIT_WEIGHTS_PATH}"
            )
            return MODEL_YAML_PATH, INIT_WEIGHTS_PATH, total_params

    raise RuntimeError(f"Unable to configure P3+P4 YOLO11 below {max_params} parameters.")