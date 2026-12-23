import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
from main import MEAN, STD, create_model, set_title
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from BalancedBatchSampler import VideoAwareBalancedBatchSampler
from log_utils import append_metrics, create_run_dir, get_logger, save_config
import torch
from models.dataset import PairedFaceDataset, create_paired_transforms, create_paired_val_loader
from SupConLearning.supcon_loss import CompressionInvariantSupConLoss
from SupConLearning.supcon_model import SupConConvNeXt

CHECKPOINTS = ROOT / "checkpoints"
LOGS_DIR = ROOT / "logs/runs"
C23_IMAGES_DIR = ROOT / "dataset/extract_face/c23"
C40_IMAGES_DIR = ROOT / "dataset/extract_face/c40"
PARQUET_PATH = ROOT / "dataset/metadata"
MODEL_NAME = "convnext_nano"

# Lưu sang phiên bản v5 (Paired Compression-Invariant SupCon) để giữ nguyên v1..v4 phục vụ đối chiếu thực nghiệm
SAVE_PATH = CHECKPOINTS / "convnext_nano_supcon_v5.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_parquet_data(parquet_path):
    return pd.read_parquet(parquet_path)


def create_paired_train_loader(train_df, pairs_per_batch=64, real_ratio=0.25, frames_per_video=8, num_workers=4):
    """
    Tạo DataLoader ghép cặp 1-1 (frame C23, frame C40 + mô phỏng nén chồng H.264):
    mỗi bước chạy 64 cặp = 128 ảnh trên GPU (vừa khít 6GB VRAM như v4), không trùng video trong cùng 1 batch.
    """
    c23_tf, c40_tf = create_paired_transforms(MEAN, STD, is_train=True)
    dataset = PairedFaceDataset(
        train_df,
        c23_dir=C23_IMAGES_DIR,
        c40_dir=C40_IMAGES_DIR,
        c23_transform=c23_tf,
        c40_transform=c40_tf,
        sync_flip=True,
        c23_recompress_prob=0.50,
    )
    batch_sampler = VideoAwareBalancedBatchSampler(
        train_df,
        batch_size=pairs_per_batch,
        real_ratio=real_ratio,
        frames_per_video=frames_per_video,
    )
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=4 if num_workers > 0 else 0,
        pin_memory=(DEVICE == "cuda"),
    )


def update_step_lr(optimizer, base_lr, step_idx, total_steps, warmup_steps, min_lr_ratio=0.08):
    """Warmup tuyến tính ở epoch đầu rồi giảm mượt theo Cosine Annealing (giữ đúng tỷ lệ lr_scale từng stage)."""
    if step_idx < warmup_steps:
        mult = float(step_idx + 1) / float(max(1, warmup_steps))
    else:
        progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        mult = min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    for group in optimizer.param_groups:
        scale = group.get("lr_scale", 1.0)
        group["lr"] = base_lr * scale * mult

    return base_lr * mult


def train_one_epoch_paired(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    base_lr,
    epoch_idx,
    total_steps,
    warmup_steps,
):
    model.train()
    use_amp = device == "cuda"
    sums = {"loss": 0.0, "supcon": 0.0, "align": 0.0, "cls": 0.0, "cons": 0.0, "cos640": 0.0}
    step_offset = epoch_idx * len(loader)
    last_lr = base_lr

    pbar = tqdm(loader, desc=f"Train v5 (Paired C23+C40) Ep {epoch_idx + 1}", leave=False)
    for batch_idx, (img_c23, img_c40, labels) in enumerate(pbar):
        last_lr = update_step_lr(optimizer, base_lr, step_offset + batch_idx, total_steps, warmup_steps)

        img_c23 = img_c23.to(device, non_blocking=True)
        img_c40 = img_c40.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        batch_pairs = labels.shape[0]

        optimizer.zero_grad(set_to_none=True)

        # Gộp [C23; C40] thành 1 tensor (2N, 3, 224, 224) để chạy đúng 1 lượt forward trên GPU
        both_views = torch.cat([img_c23, img_c40], dim=0)
        with torch.amp.autocast(device, enabled=use_amp):
            proj_all, logits_all, pooled_all = model(both_views, return_pooled=True)
            proj_23, proj_40 = proj_all[:batch_pairs], proj_all[batch_pairs:]
            logits_23, logits_40 = logits_all[:batch_pairs], logits_all[batch_pairs:]
            pooled_23, pooled_40 = pooled_all[:batch_pairs], pooled_all[batch_pairs:]

            loss, stats = criterion(proj_23, logits_23, pooled_23, proj_40, logits_40, pooled_40, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        for key in sums:
            sums[key] += stats[key]

        pbar.set_postfix(
            loss=f"{stats['loss']:.3f}",
            sup=f"{stats['supcon']:.3f}",
            cos640=f"{stats['cos640']:.3f}",
        )

    num_batches = max(1, len(loader))
    avg_stats = {key: val / num_batches for key, val in sums.items()}
    avg_stats["lr"] = last_lr
    return avg_stats


@torch.inference_mode()
def validate_paired(model, loader, criterion, device):
    """
    Đánh giá đồng thời trên các cặp frame Validation (C23, C40):
      - Val Total Loss & Val SupCon Loss
      - Độ khớp Cosine 640-D cân bằng giữa Real và Fake (val_cos640: càng gần 1.0 càng bất biến với nén C40)
      - ROC-AUC cấp độ frame trên C23 và C40 từ nhánh phân loại tuyến tính 640-D.
    """
    model.eval()
    use_amp = device == "cuda"
    sums = {"loss": 0.0, "supcon": 0.0, "align": 0.0, "cos640": 0.0}
    probs_23, probs_40, all_labels = [], [], []

    pbar = tqdm(loader, desc="Validate Paired (C23 vs C40)", leave=False)
    for img_c23, img_c40, labels in pbar:
        img_c23 = img_c23.to(device, non_blocking=True)
        img_c40 = img_c40.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        n_pairs = labels.shape[0]

        both_views = torch.cat([img_c23, img_c40], dim=0)
        with torch.amp.autocast(device, enabled=use_amp):
            proj_all, logits_all, pooled_all = model(both_views, return_pooled=True)
            proj_23, proj_40 = proj_all[:n_pairs], proj_all[n_pairs:]
            logits_23, logits_40 = logits_all[:n_pairs], logits_all[n_pairs:]
            pooled_23, pooled_40 = pooled_all[:n_pairs], pooled_all[n_pairs:]

            _, stats = criterion(proj_23, logits_23, pooled_23, proj_40, logits_40, pooled_40, labels)

        for key in sums:
            sums[key] += stats[key]

        probs_23.append(torch.sigmoid(logits_23.float()).cpu().numpy())
        probs_40.append(torch.sigmoid(logits_40.float()).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    num_batches = max(1, len(loader))
    metrics = {key: val / num_batches for key, val in sums.items()}

    y_true = np.concatenate(all_labels, axis=0)
    p23 = np.concatenate(probs_23, axis=0)
    p40 = np.concatenate(probs_40, axis=0)

    metrics["auc_c23"] = float(roc_auc_score(y_true, p23))
    metrics["auc_c40"] = float(roc_auc_score(y_true, p40))
    # Điểm tổng hợp ưu tiên khả năng nhận diện trên C40 (45%) + C23 (35%) + độ bất biến vector 640-D (20%)
    metrics["inv_score"] = (
        0.35 * metrics["auc_c23"] + 0.45 * metrics["auc_c40"] + 0.20 * metrics["cos640"]
    )
    return metrics


def main():
    # 64 cặp x 2 mức nén = 128 ảnh/batch (khớp ngân sách 6GB VRAM của RTX 4050, nhanh gấp ~3.5 lần/epoch nhờ lấy 8 frame/video/epoch)
    pairs_per_batch = 64
    real_ratio = 0.25
    frames_per_video = 8
    num_frozen_stages = 1  # Đóng băng stem + stages.0 để giữ bộ lọc tổng quát ImageNet cho Cross-Dataset
    drop_path_rate = 0.15
    proj_dim = 128
    proj_dropout = 0.20
    epochs = 15
    early_stop_patience = 5
    learning_rate = 6e-5
    weight_decay = 2e-2
    temperature = 0.08
    hard_negative_beta = 0.75
    lambda_align = 1.50
    lambda_rel = 0.50
    lambda_cls = 0.40
    lambda_cons = 0.50

    run_dir = create_run_dir(LOGS_DIR, prefix="supcon_v5")
    logger = get_logger("supcon_v5_train", run_dir / "train.log")
    metrics_path = run_dir / "metrics.csv"

    config = {
        "version": "v5_paired_compression_invariant",
        "model_name": MODEL_NAME,
        "device": DEVICE,
        "loss": "CompressionInvariantSupConLoss",
        "pairs_per_batch": pairs_per_batch,
        "effective_images_per_step": pairs_per_batch * 2,
        "real_ratio": real_ratio,
        "frames_per_video_per_epoch": frames_per_video,
        "num_frozen_stages": num_frozen_stages,
        "drop_path_rate": drop_path_rate,
        "proj_dim": proj_dim,
        "proj_dropout": proj_dropout,
        "epochs": epochs,
        "early_stop_patience": early_stop_patience,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "temperature": temperature,
        "hard_negative_beta": hard_negative_beta,
        "lambda_align": lambda_align,
        "lambda_rel": lambda_rel,
        "lambda_cls": lambda_cls,
        "lambda_cons": lambda_cons,
        "save_path": str(SAVE_PATH),
    }
    save_config(run_dir, config)
    logger.info("Run directory: %s", run_dir)

    set_title("Thông tin dữ liệu Paired (C23 <-> C40)")
    train_df = load_parquet_data(PARQUET_PATH / "train_data.parquet")
    # Xáo trộn cố định tập val 1 lần (seed=42) để mọi batch val đều có đủ cả Real & Fake
    val_df = (
        load_parquet_data(PARQUET_PATH / "val_data.parquet")
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )

    logger.info("Tổng cặp frame train: %d | Tổng cặp frame val: %d", len(train_df), len(val_df))
    logger.info("Phân bố nhãn train: %s", train_df["labels"].value_counts().to_dict())

    train_loader = create_paired_train_loader(
        train_df,
        pairs_per_batch=pairs_per_batch,
        real_ratio=real_ratio,
        frames_per_video=frames_per_video,
        num_workers=4,
    )
    val_paired_loader = create_paired_val_loader(
        val_df,
        c23_dir=C23_IMAGES_DIR,
        c40_dir=C40_IMAGES_DIR,
        mean=MEAN,
        std=STD,
        batch_size=pairs_per_batch,
        num_workers=4,
        drop_last=True,
    )

    sample_c23, sample_c40, sample_y = next(iter(train_loader))
    real_pairs = int((sample_y == 0).sum())
    fake_pairs = int((sample_y == 1).sum())
    logger.info(
        "Batch cặp: C23=%s, C40=%s | Real pairs=%d (%d ảnh), Fake pairs=%d (%d ảnh) | Steps/epoch=%d",
        tuple(sample_c23.shape),
        tuple(sample_c40.shape),
        real_pairs,
        real_pairs * 2,
        fake_pairs,
        fake_pairs * 2,
        len(train_loader),
    )

    set_title("Khởi tạo mô hình SupConConvNeXt v5")
    base_model, _, _ = create_model(MODEL_NAME, pretrained=True, drop_path_rate=drop_path_rate)
    model = SupConConvNeXt(base_model, proj_dim=proj_dim, dropout=proj_dropout).to(DEVICE)
    trainable_params, total_params = model.freeze_early_stages(num_frozen_stages=num_frozen_stages)
    logger.info(
        "Đã đóng băng stem + %d stage đầu | Trainable params: %s / %s (%.1f%%)",
        num_frozen_stages,
        f"{trainable_params:,}",
        f"{total_params:,}",
        100.0 * trainable_params / max(1, total_params),
    )

    criterion = CompressionInvariantSupConLoss(
        temperature=temperature,
        hard_negative_beta=hard_negative_beta,
        lambda_align=lambda_align,
        lambda_rel=lambda_rel,
        lambda_cls=lambda_cls,
        lambda_cons=lambda_cons,
    )

    param_groups = model.build_param_groups(base_lr=learning_rate, weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=learning_rate)
    scaler = torch.amp.GradScaler(DEVICE, enabled=(DEVICE == "cuda"))

    total_steps = epochs * len(train_loader)
    warmup_steps = len(train_loader)  # Warmup 1 epoch đầu

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    best_inv_score = -float("inf")
    no_improve_epochs = 0

    set_title("Huấn luyện SupCon v5 (Paired C23 + Double-Compressed C40)")
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        train_stats = train_one_epoch_paired(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=DEVICE,
            base_lr=learning_rate,
            epoch_idx=epoch,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
        )
        val_stats = validate_paired(model, val_paired_loader, criterion, DEVICE)
        epoch_sec = time.perf_counter() - epoch_start

        logger.info(
            "Epoch [%02d/%02d] | LR: %.2e | Train Loss: %.4f (Sup: %.3f, Cos640: %.4f) | "
            "Val Loss: %.4f | Val Cos640: %.4f | Val AUC C23: %.4f | Val AUC C40: %.4f | Score: %.4f | %.1fs",
            epoch + 1,
            epochs,
            train_stats["lr"],
            train_stats["loss"],
            train_stats["supcon"],
            train_stats["cos640"],
            val_stats["loss"],
            val_stats["cos640"],
            val_stats["auc_c23"],
            val_stats["auc_c40"],
            val_stats["inv_score"],
            epoch_sec,
        )

        append_metrics(
            metrics_path,
            {
                "epoch": epoch + 1,
                "lr": round(train_stats["lr"], 8),
                "train_loss": round(train_stats["loss"], 6),
                "train_supcon": round(train_stats["supcon"], 6),
                "train_cos640": round(train_stats["cos640"], 6),
                "val_loss": round(val_stats["loss"], 6),
                "val_supcon": round(val_stats["supcon"], 6),
                "val_cos640": round(val_stats["cos640"], 6),
                "val_auc_c23": round(val_stats["auc_c23"], 6),
                "val_auc_c40": round(val_stats["auc_c40"], 6),
                "val_inv_score": round(val_stats["inv_score"], 6),
                "epoch_sec": round(epoch_sec, 2),
            },
        )

        # Lưu state_dict của base_model (tương thích 100% với luồng trích xuất 640-D và xuất ONNX)
        if val_stats["inv_score"] > best_inv_score:
            best_inv_score = val_stats["inv_score"]
            no_improve_epochs = 0
            torch.save(model.base_model.state_dict(), SAVE_PATH)
            logger.info(
                "Saved new best v5 backbone -> %s (Score: %.4f | Val Cos640: %.4f | AUC C40: %.4f)",
                SAVE_PATH.name,
                best_inv_score,
                val_stats["cos640"],
                val_stats["auc_c40"],
            )
        else:
            no_improve_epochs += 1
            logger.info("Val InvScore không tăng (%d/%d epochs)", no_improve_epochs, early_stop_patience)
            if no_improve_epochs >= early_stop_patience:
                logger.info("Early stopping tại epoch %d (Best Score: %.4f)", epoch + 1, best_inv_score)
                break


if __name__ == "__main__":
    main()
