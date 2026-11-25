import torch
import gc
from tqdm.auto import tqdm
from sklearn.metrics import roc_auc_score
from pathlib import Path
import time

def train_one_epoch(model, loader, loss_fn, optimizer, scaler, use_amp, epoch, device):
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(loader, desc=f"Train Ep {epoch:02d}", leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        
        with torch.amp.autocast(device, enabled=use_amp):
            logits = model(images).squeeze(-1)
            loss = loss_fn(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        
        # Hiển thị loss tức thời của batch trên thanh tiến trình
        pbar.set_postfix(batch_loss=f"{loss.item():.4f}")
    return total_loss / len(loader)

def validate(model, loader, loss_fn, use_amp, device):
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_labels = []
    
    # Bọc tqdm quanh val_loader
    pbar = tqdm(loader, desc="Validating", leave=False)
    
    with torch.inference_mode():
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            with torch.amp.autocast(device, enabled=use_amp):
                logits = model(images).squeeze(-1)
                loss = loss_fn(logits, labels)
                
            total_loss += loss.item()
            probs = torch.sigmoid(logits)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    mean_loss = total_loss / len(loader)
    auc = roc_auc_score(all_labels, all_probs)
    return mean_loss, auc
        

def train_model(
    model,              # Đối tượng PyTorch model
    model_name,         # Chuỗi tên mô hình (vd: "convnext_nano")
    loss_fn,            # Đối tượng hàm loss
    loss_name,          # Chuỗi tên hàm loss (vd: "bce")
    train_loader, 
    val_loader,
    device,
    epochs=5,
    lr=1e-4,
    patience=3, 
    save_best_model=True
):
    start_time = time.time()
    use_amp = (device == "cuda")
    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(device, enabled=use_amp)
    
    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_val_loss = float("inf")
    best_val_auc = 0.0
    unchanged_epoch = 0
    
    if save_best_model:
        project_root = Path(__file__).resolve().parents[2]
        checkpoint_dir = project_root / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        save_path = checkpoint_dir / f"{model_name}_{loss_name}.pt"
    
    print("-" * 20 + f" Mô hình: {model_name} | Hàm mất mát: {loss_name}")
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, use_amp, epoch, device)
        val_loss, val_auc = validate(model, val_loader, loss_fn, use_amp, device)
        scheduler.step()
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val AUC: {val_auc:.4f}"
        )
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_auc = val_auc
            unchanged_epoch = 0
            if save_best_model:
                torch.save(model.state_dict(), save_path)
        else:
            unchanged_epoch += 1
            if unchanged_epoch >= patience:
                print(f"Dừng sớm tại epoch {epoch}!")
                break
            
    training_time_min = (time.time() - start_time) / 60.0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if use_amp else 0.0

    # Giải phóng GPU VRAM sau mỗi lần train xong 1 model
    del model, loss_fn, optimizer, scheduler, scaler
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    return {
        "best_val_loss": best_val_loss,
        "best_val_auc": best_val_auc,
        "peak_vram_gb": peak_vram,
        "training_time_min": training_time_min,
        "history": history,
    }