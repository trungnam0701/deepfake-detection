import copy

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm


def train_rnn_epoch(model, loader, loss_fn, optimizer, scaler, use_amp, device, label_smoothing=0.0):
    model.train()
    total_loss = 0.0

    for x, mask, y in tqdm(loader, desc="Training", leave=False):
        x = x.to(device)
        mask = mask.to(device)
        y = y.to(device)

        # Label Smoothing nhẹ lúc train (0 -> 0.05, 1 -> 0.95) để chặn logits phình to gây vọt Val Loss
        if label_smoothing > 0.0:
            y_target = y * (1.0 - 2.0 * label_smoothing) + label_smoothing
        else:
            y_target = y

        optimizer.zero_grad()
        with torch.amp.autocast(device, enabled=use_amp):
            logits = model(x, mask).squeeze(-1)
            loss = loss_fn(logits, y_target)

        scaler.scale(loss).backward()
        # Cắt gradient ở mức 1.0 để tránh bùng nổ gradient đặc thù của LSTM/GRU
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(loader)


def eval_rnn_epoch(model, loader, loss_fn, use_amp, device):
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    with torch.inference_mode():
        for x, mask, y in loader:
            x = x.to(device)
            mask = mask.to(device)
            y = y.to(device)

            with torch.amp.autocast(device, enabled=use_amp):
                logits = model(x, mask).squeeze(-1)
                # Đánh giá trên nhãn gốc 0/1 (không áp dụng Label Smoothing)
                loss = loss_fn(logits, y)

            total_loss += loss.item()
            all_probs.extend(torch.sigmoid(logits).cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    mean_loss = total_loss / len(loader)
    auc = roc_auc_score(all_labels, all_probs)
    return mean_loss, auc


def fit_rnn_model(
    model,
    train_loader,
    val_c23_loader,
    val_c40_loader,
    loss_fn,
    device,
    epochs=25,
    lr=1e-4,
    weight_decay=5e-2,
    label_smoothing=0.05,
    patience=6,
    use_amp=None,
):
    use_amp = (device == "cuda") if use_amp is None else use_amp
    model = model.to(device)
    # Tăng weight_decay=5e-2 để siết trọng số lớn trên đặc trưng tĩnh 640D
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # Giảm LR một nửa khi Mean Val Loss không cải thiện sau 2 epoch để hãm đà overfitting
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(device, enabled=use_amp)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_auc": [],
        "val_auc_c23": [],
        "val_auc_c40": [],
    }
    best_loss = float("inf")
    best_auc = 0.0
    best_weights = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss = train_rnn_epoch(
            model, train_loader, loss_fn, optimizer, scaler, use_amp, device, label_smoothing=label_smoothing
        )
        val_loss_23, val_auc_23 = eval_rnn_epoch(model, val_c23_loader, loss_fn, use_amp, device)
        val_loss_40, val_auc_40 = eval_rnn_epoch(model, val_c40_loader, loss_fn, use_amp, device)

        # Lấy trung bình loss và AUC trên C23 & C40 làm tiêu chí giảm LR và Early Stopping
        mean_val_loss = 0.5 * (val_loss_23 + val_loss_40)
        mean_val_auc = 0.5 * (val_auc_23 + val_auc_40)
        scheduler.step(mean_val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(mean_val_loss)
        history["val_auc"].append(mean_val_auc)
        history["val_auc_c23"].append(val_auc_23)
        history["val_auc_c40"].append(val_auc_40)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"LR: {current_lr:.1e} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {mean_val_loss:.4f} | "
            f"Val C23 AUC: {val_auc_23:.4f} | "
            f"Val C40 AUC: {val_auc_40:.4f} | "
            f"Mean AUC: {mean_val_auc:.4f}"
        )

        # Lưu trọng số tốt nhất theo Mean Val AUC (độc lập với ngưỡng cắt xác suất)
        if mean_val_auc > best_auc:
            best_auc = mean_val_auc
            best_loss = mean_val_loss
            best_weights = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # Khôi phục trọng số tốt nhất trước khi đem đi đánh giá trên tập test
    if best_weights is not None:
        model.load_state_dict(best_weights)

    return {
        "model": model,
        "best_val_loss": best_loss,
        "best_val_auc": best_auc,
        "history": history,
    }


def train_paired_rnn_epoch(
    model,
    loader,
    loss_fn,
    optimizer,
    scaler,
    use_amp,
    device,
    label_smoothing=0.0,
    lambda_feat=0.2,
    lambda_prob=0.25,
    lambda_noise=0.15,
):
    """Train 1 epoch theo cặp (C23, C40) kết hợp Cross-Quality Consistency và Noise Consistency."""
    model.train()
    total_loss = 0.0

    for x23, m23, x40, m40, y in tqdm(loader, desc="Training (Paired)", leave=False):
        x23, m23 = x23.to(device), m23.to(device)
        x40, m40 = x40.to(device), m40.to(device)
        y = y.to(device)

        if label_smoothing > 0.0:
            y_target = y * (1.0 - 2.0 * label_smoothing) + label_smoothing
        else:
            y_target = y

        optimizer.zero_grad()
        with torch.amp.autocast(device, enabled=use_amp):
            logits_23, emb_23 = model(x23, m23, return_embedding=True)
            logits_40, emb_40 = model(x40, m40, return_embedding=True)
            logits_23_v2 = model(x23, m23)

            logits_23 = logits_23.squeeze(-1)
            logits_40 = logits_40.squeeze(-1)
            logits_23_v2 = logits_23_v2.squeeze(-1)

            loss_bce = 0.5 * (loss_fn(logits_23, y_target) + loss_fn(logits_40, y_target))
            loss_feat = (1.0 - F.cosine_similarity(emb_23, emb_40, dim=-1)).mean()

            prob_23 = torch.sigmoid(logits_23)
            prob_40 = torch.sigmoid(logits_40)
            prob_23_v2 = torch.sigmoid(logits_23_v2)

            loss_prob = F.mse_loss(prob_23, prob_40)
            loss_noise = F.mse_loss(prob_23, prob_23_v2)

            loss = loss_bce + lambda_feat * loss_feat + lambda_prob * loss_prob + lambda_noise * loss_noise

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(loader)


def fit_paired_rnn_model(
    model,
    train_loader,
    val_c23_loader,
    val_c40_loader,
    loss_fn,
    device,
    epochs=25,
    lr=1e-4,
    weight_decay=5e-2,
    label_smoothing=0.05,
    patience=6,
    use_amp=None,
    lambda_feat=0.2,
    lambda_prob=0.25,
    lambda_noise=0.15,
):
    """Huấn luyện RNN theo cặp (C23, C40) và chọn checkpoint theo Mean Val AUC."""
    use_amp = (device == "cuda") if use_amp is None else use_amp
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(device, enabled=use_amp)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_auc": [],
        "val_auc_c23": [],
        "val_auc_c40": [],
    }
    best_loss = float("inf")
    best_auc = 0.0
    best_weights = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss = train_paired_rnn_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer,
            scaler,
            use_amp,
            device,
            label_smoothing=label_smoothing,
            lambda_feat=lambda_feat,
            lambda_prob=lambda_prob,
            lambda_noise=lambda_noise,
        )
        val_loss_23, val_auc_23 = eval_rnn_epoch(model, val_c23_loader, loss_fn, use_amp, device)
        val_loss_40, val_auc_40 = eval_rnn_epoch(model, val_c40_loader, loss_fn, use_amp, device)

        mean_val_loss = 0.5 * (val_loss_23 + val_loss_40)
        mean_val_auc = 0.5 * (val_auc_23 + val_auc_40)
        scheduler.step(mean_val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(mean_val_loss)
        history["val_auc"].append(mean_val_auc)
        history["val_auc_c23"].append(val_auc_23)
        history["val_auc_c40"].append(val_auc_40)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"LR: {current_lr:.1e} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {mean_val_loss:.4f} | "
            f"Val C23 AUC: {val_auc_23:.4f} | "
            f"Val C40 AUC: {val_auc_40:.4f} | "
            f"Mean AUC: {mean_val_auc:.4f}"
        )

        if mean_val_auc > best_auc:
            best_auc = mean_val_auc
            best_loss = mean_val_loss
            best_weights = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    return {
        "model": model,
        "best_val_loss": best_loss,
        "best_val_auc": best_auc,
        "history": history,
    }
