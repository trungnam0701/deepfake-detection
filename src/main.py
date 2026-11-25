import os 
from pathlib import Path

os.environ["HF_TOKEN"] = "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"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
print(f'Thự mục root: {PROJECT_ROOT}')

import pandas as pd
import torch
import timm
from loss import BCE, Focal_Loss, CBFocalLoss
from models.dataset import create_loader, create_transform
from models.training import train_model
from plot import plot_training_analysis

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
    print("-" * 20 + title_name + "-"*20)

def create_model(model_key):
    model_name = MODEL_NAMES[model_key]
    model = timm.create_model(model_name, pretrained=True, num_classes=1)
    data_config = timm.data.resolve_model_data_config(model)
    return model.to(DEVICE), data_config["mean"], data_config["std"]

def create_loss(loss_name, class_counts, beta=None, gamma=None, compression="c23", cb_beta=None):
    if beta is None and cb_beta is not None:
        beta = cb_beta

    if loss_name == "bce":
        loss_fn = BCE.WeightedBCEWithLogitsLoss(samples_per_class=class_counts)
    elif loss_name == "focal":
        loss_fn = Focal_Loss.FocalLoss(samples_per_class=class_counts, gamma=gamma, compression=compression)
    elif loss_name == "cb_focal":
        loss_fn = CBFocalLoss.ClassBalancedFocalLoss(samples_per_class=class_counts, beta=beta, gamma=gamma, compression=compression)
    else:
        raise ValueError(f"Unknown loss: {loss_name}")
    return loss_fn.to(DEVICE)

def get_benchmark_subset(df, frames=("00", "08", "16", "24")):
    """
    Lấy 4 frame cách đều cho mỗi video: frame 00 (đầu), 08 (1/4), 16 (giữa), 24 (3/4).
    Giảm từ 134k ảnh xuống ~17k ảnh.
    """
    target_suffixes = tuple(f"_frame_{f}.jpg" for f in frames)
    subset_df = df[df["image_path"].str.endswith(target_suffixes)].reset_index(drop=True)
    return subset_df

def main():
    train_data = pd.read_parquet(DATASET_DIR / "train_data.parquet")
    val_data = pd.read_parquet(DATASET_DIR / "val_data.parquet")

    # 1. Tạo tập con ~17,000 ảnh để benchmark nhanh 3 hàm loss
    train_subset = get_benchmark_subset(train_data)
    val_subset = get_benchmark_subset(val_data)
    set_title(title_name="Thông tin data")
    print(f"Số ảnh tập con train: {len(train_subset)}\nSố ảnh tập con valid: {len(val_subset)}")

    # Tính class counts trên tập con này cho các hàm loss
    real_count = int((train_subset['label'] == 0).sum())
    fake_count = int((train_subset['label'] == 1).sum())
    set_title(title_name="Số lượng class")
    print(f"Class 0: {real_count}\nClass 1: {fake_count}")
    
    subset_class_counts = [real_count, fake_count]

    transform = create_transform(MEAN, STD)
    
    subset_train_loader = create_loader(
        train_subset, C23_DIR, transform, batch_size=64, is_train=True, drop_last=True
    )
    
    subset_val_loader = create_loader(
        val_subset, C23_DIR, transform, batch_size=64, is_train=False, drop_last=False
    )
    
    train_imgs, train_labels = next(iter(subset_train_loader))
    val_imgs, val_labels = next(iter(subset_val_loader))
    set_title(title_name="Thông tin shape đầu vào (B, K, H, W)")
    print(f"Train Batch Shape: {train_imgs.shape}, Labels Shape: {train_labels.shape}")
    print(f"Val Batch Shape  : {val_imgs.shape}, Labels Shape: {val_labels.shape}")
    
    LOSS_NAMES = ["bce", "focal", "cb_focal"]
    stage1_results = {}
    
    print("=== GIAI ĐOẠN 1: SO SÁNH 3 HÀM LOSS TRÊN CONVNEXT NANO ===")
    for loss_key in LOSS_NAMES:
        # Khởi tạo mô hình mới tinh và hàm loss cho mỗi lượt chạy
        model, _, _ = create_model("convnext_nano")
        loss_fn = create_loss(loss_key, subset_class_counts)

        stage1_results[loss_key] = train_model(
            model=model,
            model_name="convnext_nano",
            loss_fn=loss_fn,
            loss_name=loss_key,
            train_loader=subset_train_loader,
            val_loader=subset_val_loader,
            device=DEVICE,
            epochs=5,
            lr=1e-4,
            patience=3,  
            save_best_model=True
        )

    # Tự động chọn hàm loss có Val AUC cao nhất
    best_loss_key = max(stage1_results, key=lambda k: stage1_results[k]["best_val_auc"])
    print(f"\n>>> HÀM LOSS CHIẾN THẮNG: {best_loss_key.upper()} (Val AUC: {stage1_results[best_loss_key]['best_val_auc']:.4f}) <<<\n")

    # ==========================================
    # GIAI ĐOẠN 2: Train 2 model còn lại với Loss chiến thắng (2 lượt)
    # ==========================================
    stage2_results = {
        "convnext_nano": stage1_results[best_loss_key]  # Dùng lại kết quả ở Stage 1
    }

    REMAINING_MODELS = ["efficientnetv2_s", "xception"]
    print(f"=== GIAI ĐOẠN 2: HUẤN LUYỆN CÁC MODEL CÒN LẠI VỚI {best_loss_key.upper()} ===")
    for model_key in REMAINING_MODELS:
        # Khởi tạo model và khởi tạo hàm loss chiến thắng
        model, _, _ = create_model(model_key)
        best_loss_fn = create_loss(best_loss_key, subset_class_counts)

        stage2_results[model_key] = train_model(
            model=model,
            model_name=model_key,
            loss_fn=best_loss_fn,
            loss_name=best_loss_key,
            train_loader=subset_train_loader, 
            val_loader=subset_val_loader,
            device=DEVICE,
            epochs=5,
            lr=1e-4,
            patience=3,  
            save_best_model=True
        )
        
    REPORT_DIR = PROJECT_ROOT / "reports"
    plot_training_analysis(
        stage1_results=stage1_results,
        stage2_results=stage2_results,
        best_loss_key=best_loss_key,
        save_dir=REPORT_DIR
    )
        
if __name__ == "__main__":
    main()