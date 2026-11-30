import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import roc_auc_score
from torch.utils.data import ConcatDataset, DataLoader
from tqdm.auto import tqdm

from BalancedBatchSampler import BalancedBatchSampler
from loss.Focal_Loss import FocalLoss
from main import create_model, MEAN, STD, set_title
from models.dataset import create_loader, create_transform, FaceDataset
from SupConLearning import supcon_loss, supcon_model

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"
C23_IMAGES_DIR = ROOT / "dataset/extract_face/c23"
C40_IMAGES_DIR = ROOT / "dataset/extract_face/c40"
PARQUET_PATH = ROOT / "dataset/metadata"
MODEL_NAME = "convnext_nano"
SAVE_PATH = CHECKPOINTS / "convnext_nano_supcon.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EVAL_TRANSFORM = create_transform(MEAN, STD, is_train=False)
TRAIN_TRANSFORM = create_transform(MEAN, STD, is_train=True)


def load_parquet_data(parquet_path):
    return pd.read_parquet(parquet_path)


def create_balanced_train_loader(train_df, batch_size=64, num_workers=4):
    # Gom chung ảnh C23 và C40 để SupConLoss kéo ảnh Real ở cả 2 mức nén về cùng cụm
    train_c23 = FaceDataset(train_df, C23_IMAGES_DIR, TRAIN_TRANSFORM)
    train_c40 = FaceDataset(train_df, C40_IMAGES_DIR, TRAIN_TRANSFORM)
    train_dataset = ConcatDataset([train_c23, train_c40])

    # Lấy toàn bộ nhãn tương ứng để BalancedBatchSampler chia mỗi batch đúng 50% Real / 50% Fake
    all_train_labels = np.concatenate([train_c23.labels, train_c40.labels])
    batch_sampler = BalancedBatchSampler(all_train_labels, batch_size=batch_size)
    return DataLoader(train_dataset, batch_sampler=batch_sampler, num_workers=num_workers)


def train_one_epoch_finetune(
    model, loader, cls_loss_fn, con_loss_fn, optimizer, scaler, lambda_con, device
):
    model.train()
    total_loss, total_cls, total_con = 0.0, 0.0, 0.0
    use_amp = (device == "cuda")
    pbar = tqdm(loader, desc="Training C23+C40", leave=False)

    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.amp.autocast(device, enabled=use_amp):
            embeddings, logits = model(images)
            loss_cls = cls_loss_fn(logits, labels)
            loss_con = con_loss_fn(embeddings, labels)
            loss = loss_cls + lambda_con * loss_con

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_cls += loss_cls.item()
        total_con += loss_con.item()
        pbar.set_postfix(cls=f"{loss_cls.item():.3f}", con=f"{loss_con.item():.3f}")

    n = len(loader)
    return total_loss / n, total_cls / n, total_con / n


def validate(model, loader, loss_fn, device, desc="Validate"):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    use_amp = (device == "cuda")
    pbar = tqdm(loader, desc=desc, leave=False)

    with torch.inference_mode():
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            with torch.amp.autocast(device, enabled=use_amp):
                _, logits = model(images)
                loss = loss_fn(logits, labels)

            total_loss += loss.item()
            probs = torch.sigmoid(logits)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    n = len(loader)
    return total_loss / n, roc_auc_score(all_labels, all_probs)


def main():
    set_title(title_name="Thông tin dữ liệu")
    train_df = load_parquet_data(PARQUET_PATH / "train_data.parquet")
    val_df = load_parquet_data(PARQUET_PATH / "val_data.parquet")

    print(f"Dữ liệu train (mỗi mức nén): {len(train_df)} | Dữ liệu val (mỗi mức nén): {len(val_df)}")
    print(f"Phân bố nhãn train:\n{train_df['labels'].value_counts()}")

    set_title(title_name="Thông tin loader (B, C, H, W)")
    train_loader = create_balanced_train_loader(train_df, batch_size=128, num_workers=4)
    
    # Tách riêng val C23 và val C40 để theo dõi đồng thời hiệu năng ở cả 2 mức nén
    val_c23_loader = create_loader(val_df, C23_IMAGES_DIR, EVAL_TRANSFORM, is_train=False)
    val_c40_loader = create_loader(val_df, C40_IMAGES_DIR, EVAL_TRANSFORM, is_train=False)

    train_images, train_labels = next(iter(train_loader))
    real_in_batch = int((train_labels == 0).sum())
    fake_in_batch = int((train_labels == 1).sum())
    print(f"Train Batch Shape: {train_images.shape} | Real: {real_in_batch}, Fake: {fake_in_batch}")

    set_title(title_name="Thông tin model")
    # Dùng trọng số pretrained ImageNet để học lại không gian đặc trưng C23 + C40 không bị thiên lệch
    base_model, _, _ = create_model(MODEL_NAME)
    model = supcon_model.SupConConvNeXt(base_model, proj_dim=128).to(DEVICE)

    set_title(title_name="Thông tin Loss Function")
    # FocalLoss với alpha=0.5 (không gán trọng số lệch lớp vì BalancedBatchSampler đã chia 50/50)
    cls_loss_fn = FocalLoss(samples_per_class=None, alpha=0.5, gamma=1.5).to(DEVICE)
    con_loss_fn = supcon_loss.SingleViewSupConLoss(temperature=0.07)
    print("Hàm mất mát: FocalLoss (alpha=0.5, gamma=1.5) + SingleViewSupConLoss (temp=0.07)")

    epochs = 8
    lambda_con = 0.1
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(DEVICE, enabled=(DEVICE == "cuda"))

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    best_mean_auc = 0.0

    set_title("Huấn luyện model trên C23 + C40")
    for epoch in range(1, epochs + 1):
        train_loss, train_cls, train_con = train_one_epoch_finetune(
            model, train_loader, cls_loss_fn, con_loss_fn, optimizer, scaler, lambda_con, DEVICE
        )
        scheduler.step()

        # Đánh giá trên cả C23 và C40 rồi lấy trung bình AUC làm tiêu chí chọn model tốt nhất
        val_loss_23, val_auc_23 = validate(model, val_c23_loader, cls_loss_fn, DEVICE, desc="Validate C23")
        val_loss_40, val_auc_40 = validate(model, val_c40_loader, cls_loss_fn, DEVICE, desc="Validate C40")
        mean_val_auc = 0.5 * (val_auc_23 + val_auc_40)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train: {train_loss:.4f} (Cls: {train_cls:.4f}, Con: {train_con:.4f}) | "
            f"Val C23 AUC: {val_auc_23:.4f} (Loss: {val_loss_23:.4f}) | "
            f"Val C40 AUC: {val_auc_40:.4f} (Loss: {val_loss_40:.4f}) | "
            f"Mean AUC: {mean_val_auc:.4f}"
        )

        # Chỉ lưu state_dict của base_model để dùng trực tiếp trong feature_extract.py
        if mean_val_auc > best_mean_auc:
            best_mean_auc = mean_val_auc
            torch.save(model.base_model.state_dict(), SAVE_PATH)
            print(f"Saved new best model to {SAVE_PATH.name} (Mean Val AUC: {best_mean_auc:.4f})")


if __name__ == "__main__":
    main()