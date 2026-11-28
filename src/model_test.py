import pandas as pd
import torch
from pathlib import Path
from models.testing import run_test
from models.dataset import create_loader, create_transform
from main import create_model
from plot import plot_test_evaluation

ROOT = Path(__file__).resolve().parents[1]
C23_IMAGES_DIR = ROOT / "dataset/extract_face/c23"
C40_IMAGES_DIR = ROOT / "dataset/extract_face/c40"
TESTDATA_PATH = ROOT / "dataset/test_data.parquet"
CHECKPOINT_DIR = ROOT / "checkpoints"
REPORT_DIR = ROOT / "reports"
Path.mkdir(REPORT_DIR, exist_ok=True)

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TRANSFORM = create_transform(MEAN, STD)
LOSS_NAMES = ["bce", "focal", "cb_focal"]
MODEL_NAMES = {
    "convnext_nano": "convnext_nano",
    "efficientnetv2_s": "tf_efficientnetv2_s",
    "xception": "legacy_xception",
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def set_title(title_name):
    print("- "*20 + title_name + " -"*20)

def main():
    test_data = pd.read_parquet(TESTDATA_PATH)
    set_title(title_name="Thông tin data")
    print(f"Số lượng ảnh: {len(test_data)}\nSố lớp: {test_data['label'].value_counts()}")
    test_loader = create_loader(
        test_data, C40_IMAGES_DIR, TRANSFORM, is_train=False, drop_last=False
    )
    set_title(title_name="Shap đầu vào (test)")
    test_imgs, test_labels = next(iter(test_loader))
    print(f"Test Image Shape: {test_imgs.shape}, Label Shape: {test_labels.shape}")
    
    # 1. Đánh giá ConvNeXt Nano với 3 loss
    stage1_test_metrics = {}
    for loss_key in LOSS_NAMES:
        model, _, _ = create_model("convnext_nano")
        ckpt_path = CHECKPOINT_DIR / f"convnext_nano_{loss_key}.pt"
        stage1_test_metrics[loss_key] = run_test(model, ckpt_path, test_loader, DEVICE)
        del model
        torch.cuda.empty_cache()
    
    best_loss_key = "cb_focal"   # Chỉ định hàm loss thắng cuộc đã train
    REMAINING_MODELS = ["efficientnetv2_s", "xception"]
    
    # 2. Đánh giá 3 Models cùng dùng Loss tốt nhất
    stage2_test_metrics = {
        "convnext_nano": stage1_test_metrics[best_loss_key]
    }
    
    for model_key in REMAINING_MODELS:
        model, _, _ = create_model(model_key)
        ckpt_path = CHECKPOINT_DIR / f"{model_key}_{best_loss_key}.pt"
        stage2_test_metrics[model_key] =run_test(model, ckpt_path, test_loader, DEVICE)
        del model
        torch.cuda.empty_cache()
        
    stage1_df = pd.DataFrame.from_dict(stage1_test_metrics, orient="index")
    stage1_df.index.name = "Loss Function"
    
    stage2_df = pd.DataFrame.from_dict(stage2_test_metrics, orient="index")
    stage2_df.index.name = "Model Architecture"
    
    # Ghi ra 2 sheet trong cùng 1 file Excel
    with pd.ExcelWriter(REPORT_DIR / "results.xlsx", engine="openpyxl") as writer:
        stage1_df.round(4).to_excel(writer, sheet_name="Stage1_Loss_Comparison_c40")
        stage2_df.round(4).to_excel(writer, sheet_name="Stage2_Model_Comparison_c40")
    
    
    plot_test_evaluation(
        stage1_metrics=stage1_test_metrics,
        stage2_metrics=stage2_test_metrics,
        best_loss_key=best_loss_key,
        save_dir=REPORT_DIR
    )

if __name__ == '__main__':
    main()