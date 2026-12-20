import time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import ConcatDataset, DataLoader
from tqdm.auto import tqdm

from BalancedBatchSampler import BalancedBatchSampler
from log_utils import append_metrics, create_run_dir, get_logger, save_config
from main import create_model, MEAN, STD, set_title
from models.dataset import create_loader, create_transform, FaceDataset
from SupConLearning import supcon_loss
from SupConLearning.supcon_model import SupConConvNeXt

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"
LOGS_DIR = ROOT / "logs/runs"
C23_IMAGES_DIR = ROOT / "dataset/extract_face/c23"
C40_IMAGES_DIR = ROOT / "dataset/extract_face/c40"
PARQUET_PATH = ROOT / "dataset/metadata"
MODEL_NAME = "convnext_nano"
# Lưu sang phiên bản v4 (Hard Negative SupCon) để giữ nguyên v1/v2/v3 phục vụ đối chiếu thực nghiệm
SAVE_PATH = CHECKPOINTS / "convnext_nano_supcon_v4.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# EVAL chỉ chuẩn hóa ImageNet; TRAIN bật bộ augmentation (lật, màu, affine, blur, downscale, JPEG, erasing)
EVAL_TRANSFORM = create_transform(MEAN, STD, is_train=False)
TRAIN_TRANSFORM = create_transform(MEAN, STD, is_train=True)


def load_parquet_data(parquet_path):
    return pd.read_parquet(parquet_path)


def create_balanced_train_loader(train_df, batch_size=128, real_ratio=0.25, num_workers=4):
    # Gom chung ảnh C23 và C40 để SupConLoss kéo ảnh Real ở cả 2 mức nén về cùng cụm
    train_c23 = FaceDataset(train_df, C23_IMAGES_DIR, TRAIN_TRANSFORM)
    train_c40 = FaceDataset(train_df, C40_IMAGES_DIR, TRAIN_TRANSFORM)
    train_dataset = ConcatDataset([train_c23, train_c40])

    # Chia batch theo tỷ lệ 1:3 (32 Real / 96 Fake với batch 128) để giảm tần suất lặp lại ảnh Real
    all_train_labels = np.concatenate([train_c23.labels, train_c40.labels])
    batch_sampler = BalancedBatchSampler(all_train_labels, batch_size=batch_size, real_ratio=real_ratio)
    return DataLoader(train_dataset, batch_sampler=batch_sampler, num_workers=num_workers)


def extract_embeddings(model, images):
    # Lấy vector 128-D sau Projection Head để tính SupConLoss (giữ không gian 640-D gốc không bị co cụm quá gắt)
    embeddings, _ = model(images)
    return embeddings


def train_one_epoch_finetune(model, loader, con_loss_fn, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    use_amp = (device == "cuda")
    pbar = tqdm(loader, desc="Training C23+C40", leave=False)

    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        # Bật AMP (FP16) trên GPU để giảm VRAM cho batch lớn 128; hàm SupConLoss bên trong tự ép về FP32 để an toàn số học
        with torch.amp.autocast(device, enabled=use_amp):
            embeddings = extract_embeddings(model, images)
            loss = con_loss_fn(embeddings, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pbar.set_postfix(supcon=f"{loss.item():.3f}")

    return total_loss / len(loader)


def validate(model, loader, con_loss_fn, device, desc="Validate"):
    model.eval()
    total_loss = 0.0
    use_amp = (device == "cuda")
    pbar = tqdm(loader, desc=desc, leave=False)

    with torch.inference_mode():
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            with torch.amp.autocast(device, enabled=use_amp):
                embeddings = extract_embeddings(model, images)
                loss = con_loss_fn(embeddings, labels)

            total_loss += loss.item()

    return total_loss / len(loader)


def main():
    # Siêu tham số huấn luyện SupCon: batch 128 (32 Real : 96 Fake) đảm bảo đủ cặp positive/negative mỗi bước
    batch_size = 128
    real_ratio = 0.25
    proj_dim = 128
    proj_dropout = 0.1
    epochs = 15
    early_stop_patience = 3
    learning_rate = 5e-5
    weight_decay = 1e-2
    temperature = 0.07
    # Hệ số nhấn mạnh cặp khác lớp dễ nhầm (beta=0.0 là SupCon gốc, beta=1.0 ưu tiên đẩy mạnh Hard Negatives)
    hard_negative_beta = 1.0

    run_dir = create_run_dir(LOGS_DIR, prefix="supcon")
    logger = get_logger("supcon_train", run_dir / "train.log")
    metrics_path = run_dir / "metrics.csv"

    config = {
        "model_name": MODEL_NAME,
        "device": DEVICE,
        "loss": "ClassBalancedSingleViewSupConLoss",
        "batch_size": batch_size,
        "real_ratio": real_ratio,
        "proj_dim": proj_dim,
        "proj_dropout": proj_dropout,
        "epochs": epochs,
        "early_stop_patience": early_stop_patience,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "temperature": temperature,
        "hard_negative_beta": hard_negative_beta,
        "save_path": str(SAVE_PATH),
    }
    save_config(run_dir, config)
    logger.info("Run directory: %s", run_dir)

    set_title(title_name="Thông tin dữ liệu")
    train_df = load_parquet_data(PARQUET_PATH / "train_data.parquet")
    # Xáo trộn cố định tập val 1 lần (seed=42) để mọi batch val đều có cả Real & Fake khi tính SupConLoss
    val_df = load_parquet_data(PARQUET_PATH / "val_data.parquet").sample(frac=1.0, random_state=42).reset_index(drop=True)

    logger.info("Dữ liệu train (mỗi mức nén): %d | Dữ liệu val (mỗi mức nén): %d", len(train_df), len(val_df))
    logger.info("Phân bố nhãn train: %s", train_df["labels"].value_counts().to_dict())

    set_title(title_name="Thông tin loader (B, C, H, W)")
    train_loader = create_balanced_train_loader(
        train_df, batch_size=batch_size, real_ratio=real_ratio, num_workers=4
    )

    # Tách riêng val C23 và val C40 (đã xáo trộn cố định 1 lần để mỗi batch có đủ 2 nhãn và ổn định qua các epoch)
    val_c23_loader = create_loader(val_df, C23_IMAGES_DIR, EVAL_TRANSFORM, batch_size=batch_size, is_train=False, drop_last=True)
    val_c40_loader = create_loader(val_df, C40_IMAGES_DIR, EVAL_TRANSFORM, batch_size=batch_size, is_train=False, drop_last=True)

    train_images, train_labels = next(iter(train_loader))
    real_in_batch = int((train_labels == 0).sum())
    fake_in_batch = int((train_labels == 1).sum())
    logger.info("Train Batch Shape: %s | Real: %d, Fake: %d", tuple(train_images.shape), real_in_batch, fake_in_batch)

    set_title(title_name="Thông tin model")
    # Bọc ConvNeXt-Nano trong SupConConvNeXt để tối ưu SupCon trên Projection Head 128-D kèm Dropout
    base_model, _, _ = create_model(MODEL_NAME)
    model = SupConConvNeXt(base_model, proj_dim=proj_dim, dropout=proj_dropout).to(DEVICE)

    set_title(title_name="Thông tin Loss Function")
    con_loss_fn = supcon_loss.SingleViewSupConLoss(
        temperature=temperature,
        class_balanced=True,
        hard_negative_beta=hard_negative_beta,
    )
    logger.info(
        "Hàm mất mát: SingleViewSupConLoss (temp=%.2f, class_balanced=True, hard_neg_beta=%.2f) trên projection %dD",
        temperature,
        hard_negative_beta,
        proj_dim,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # Giảm một nửa LR sau 1 epoch chững lại (trước khi chạm ngưỡng Early Stopping = 3 epochs)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    scaler = torch.amp.GradScaler(DEVICE, enabled=(DEVICE == "cuda"))

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    no_improve_epochs = 0

    set_title("Huấn luyện model trên C23 + C40")
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch_finetune(model, train_loader, con_loss_fn, optimizer, scaler, DEVICE)

        # Đánh giá Val SupCon Loss trên cả C23 và C40 rồi lấy trung bình làm tiêu chí chọn checkpoint
        val_loss_23 = validate(model, val_c23_loader, con_loss_fn, DEVICE, desc="Validate C23")
        val_loss_40 = validate(model, val_c40_loader, con_loss_fn, DEVICE, desc="Validate C40")
        mean_val_loss = 0.5 * (val_loss_23 + val_loss_40)
        scheduler.step(mean_val_loss)
        epoch_sec = time.perf_counter() - epoch_start

        logger.info(
            "Epoch [%02d/%02d] | LR: %.2e | Train Loss: %.4f | "
            "Val C23 Loss: %.4f | Val C40 Loss: %.4f | Mean Val Loss: %.4f | Time: %.1fs",
            epoch,
            epochs,
            current_lr,
            train_loss,
            val_loss_23,
            val_loss_40,
            mean_val_loss,
            epoch_sec,
        )

        append_metrics(
            metrics_path,
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(train_loss, 6),
                "val_loss_c23": round(val_loss_23, 6),
                "val_loss_c40": round(val_loss_40, 6),
                "mean_val_loss": round(mean_val_loss, 6),
                "epoch_sec": round(epoch_sec, 2),
            },
        )

        # Chỉ lưu state_dict của base_model (640-D), loại bỏ projector để nạp trực tiếp khi trích xuất đặc trưng
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            no_improve_epochs = 0
            torch.save(model.base_model.state_dict(), SAVE_PATH)
            logger.info("Saved new best backbone to %s (Mean Val Loss: %.4f)", SAVE_PATH.name, best_val_loss)
        else:
            no_improve_epochs += 1
            logger.info("Mean Val Loss không giảm (%d/%d epochs)", no_improve_epochs, early_stop_patience)
            if no_improve_epochs >= early_stop_patience:
                logger.info(
                    "Early stopping tại epoch %d (Best Mean Val Loss: %.4f)",
                    epoch,
                    best_val_loss,
                )
                break


if __name__ == "__main__":
    main()