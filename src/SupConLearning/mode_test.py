import sys
from pathlib import Path
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]

from main import create_model, MEAN, STD
from models.dataset import create_loader, create_transform
from models.testing import run_test
from plot import plot_two_models_comparison

DATA_PATH = ROOT / "dataset"
CHECKPOINTS = ROOT / "checkpoints"
C40_IMAGES_DIR = DATA_PATH / "extract_face/c40"
REPORTS_DIR = ROOT / "reports"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    test_data = pd.read_parquet(DATA_PATH / "test_data.parquet")
    transform = create_transform(MEAN, STD)
    c40_test_loader = create_loader(test_data, C40_IMAGES_DIR, transform, is_train=False, drop_last=False)

    # 1. Test Model 1: Checkpoint cũ (huấn luyện trên c23)
    ckpt_baseline = CHECKPOINTS / "convnext_nano_cb_focal.pt"
    model1, _, _ = create_model("convnext_nano")
    print("\n--- TEST MODEL BASELINE (c23) TRÊN TẬP C40 ---")
    metrics_baseline = run_test(model1, ckpt_baseline, c40_test_loader, DEVICE)

    # 2. Test Model 2: Checkpoint mới (fine-tune SupCon trên c40)
    ckpt_supcon = CHECKPOINTS / "convnext_nano_c40_finetune_supcon.pt"
    model2, _, _ = create_model("convnext_nano")
    print("\n--- TEST MODEL SUPCON (c40) TRÊN TẬP C40 ---")
    metrics_supcon = run_test(model2, ckpt_supcon, c40_test_loader, DEVICE)

    # 3. Vẽ biểu đồ so sánh trực tiếp
    plot_two_models_comparison(
        metrics_m1=metrics_baseline,
        metrics_m2=metrics_supcon,
        model1_name="ConvNeXt (c23 Baseline)",
        model2_name="ConvNeXt (c40 SupCon)",
        title="So sánh ConvNeXt Nano trước và sau khi Fine-tune SupCon trên C40",
        save_path=REPORTS_DIR / "comparison_c40_supcon.png"
    )

if __name__ == "__main__":
    main()