from pathlib import Path

import timm
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FACES_DIR = PROJECT_ROOT / "dataset/extract_face"
DATASET_DIR = PROJECT_ROOT / "dataset"
C23_DIR = FACES_DIR / "c23"
C40_DIR = FACES_DIR / "c40"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MODEL_NAMES = {
    "convnext_nano": "convnext_nano",
    "efficientnetv2_s": "tf_efficientnetv2_s",
    "xception": "legacy_xception",
}


def set_title(title_name):
    print("-" * 20 + title_name + "-" * 20)


def create_model(model_key="convnext_nano", pretrained=True, drop_path_rate=0.0):
    model_name = MODEL_NAMES[model_key]
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=1,
        drop_path_rate=drop_path_rate,
    )
    data_config = timm.data.resolve_model_data_config(model)
    return model.to(DEVICE), data_config["mean"], data_config["std"]
