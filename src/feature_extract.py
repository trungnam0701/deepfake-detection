import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

from pathlib import Path
from tqdm.auto import tqdm
from main import create_model, MEAN, STD
from models.dataset import create_transform, create_loader

ROOT = Path(__file__).resolve().parents[1]
PARQUET_DIR = ROOT / "dataset/metadata"
C23_IMAGES_DIR = ROOT / "dataset/extract_face/c23"
C40_IMAGES_DIR = ROOT / "dataset/extract_face/c40"
# Trích xuất đặc trưng 640-D từ backbone v3 (đã train với Batch 1:3 + Augmentation mới + Projection Head)
CHECKPOINT_PATH = ROOT / "checkpoints/convnext_nano_supcon_v3.pt"
C23_FEATURES_DIR = ROOT / "feature_v3/c23"
C40_FEATURES_DIR = ROOT / "feature_v3/c40"

TRANSFORM = create_transform(MEAN, STD, is_train=False)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_parquet_data(parquet_path):
    return pd.read_parquet(parquet_path)

def summary_loader(train, val, test, images_dir, transform):
    train_loader = create_loader(train, images_dir, transform, batch_size=128, is_train=False, drop_last=False)   
    val_loader = create_loader(val, images_dir, transform, batch_size=128, is_train=False, drop_last=False)
    test_loader = create_loader(test, images_dir, transform, batch_size=128, is_train=False, drop_last=False)

    return train_loader, val_loader, test_loader

def feature_extracted(model, loader, device):
    model.eval()
    all_deep_features = []
    all_labels = []
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="Extracting 640-D & 36-D", leave=False):
            images = images.to(device, non_blocking=True)
            
            # --- 1. Trích xuất Deep Features (640-D) ---
            feats = model.forward_features(images)
            pooled = model.forward_head(feats, pre_logits=True)  # (B, 640)
            norm_deep = F.normalize(pooled, p=2, dim=1)             
            
            all_deep_features.append(norm_deep.cpu().numpy())
            all_labels.append(labels.numpy())
            
    X_deep = np.concatenate(all_deep_features, axis=0)       # (N, 640)
    y = np.concatenate(all_labels, axis=0)                  # (N,)

    return X_deep, y

def save_features(save_dir, split_name, X_deep, y):
    """
    Tự động tạo thư mục nếu chưa có và lưu file .npz chứa cả Deep và Wavelet
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{split_name}.npz"
    
    # Lưu cả 2 loại đặc trưng vào file
    np.savez_compressed(
        save_path, 
        features=X_deep,  
        labels=y
    )
    print(f"[✓] Đã lưu {save_path.name} | Deep: {X_deep.shape}, y: {y.shape} | Dung lượng: {save_path.stat().st_size / (1024*1024):.2f} MB")       
    
def main():
    train = load_parquet_data(PARQUET_DIR / "train_data.parquet")
    val = load_parquet_data(PARQUET_DIR / "val_data.parquet")
    test = load_parquet_data(PARQUET_DIR / "test_data.parquet")
    
    c23_loaders = summary_loader(train, val, test, C23_IMAGES_DIR, TRANSFORM)
    c40_loaders = summary_loader(train, val, test, C40_IMAGES_DIR, TRANSFORM)
    
    model, _, _ = create_model("convnext_nano")
    state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    
    splits = ["train", "val", "test"]
    print("\n--- TRÍCH XUẤT C23 ---")
    for split_name, loader in zip(splits, c23_loaders):
        print(f"Đang trích xuất C23 {split_name}...")
        features, labels = feature_extracted(model, loader, DEVICE)
        save_features(C23_FEATURES_DIR, split_name, features, labels)
        
    print("\n--- TRÍCH XUẤT C40 ---")
    for split_name, loader in zip(splits, c40_loaders):
        print(f"Đang trích xuất C40 {split_name}...")
        features, labels = feature_extracted(model, loader, DEVICE)
        save_features(C40_FEATURES_DIR, split_name, features, labels)

if __name__ == "__main__":
    main()