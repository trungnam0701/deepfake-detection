import torch
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from sklearn.metrics import roc_auc_score

from main import create_model, create_loss, MEAN, STD, get_benchmark_subset, set_title
from models.dataset import create_loader, create_transform
from SupConLearning import supcon_loss, supcon_model

ROOT = Path(__file__).resolve().parents[2]
print(ROOT)
CHECKPOINTS = ROOT / "checkpoints"
C40_IMAGES_DIR = ROOT / "dataset/extract_face/c40"
PARQUET_PATH = ROOT / "dataset"
MODEL_NAME = "convnext_nano"
MODEL_CHECKPOINT = CHECKPOINTS / "convnext_nano_cb_focal.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRANSFORM = create_transform(MEAN, STD)

def load_parquet_data(parquet_path):
    return pd.read_parquet(parquet_path)

def train_one_epoch_finetune(
    model, loader, cls_loss_fn, con_loss_fn, optimizer, scaler, lambda_con, device
):
    model.train()
    total_loss, total_cls, total_con = 0.0, 0.0, 0.0
    pbar = tqdm(loader, desc="Fine-tuning c40", leave=False)
    
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(device, enabled=True):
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
            
def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    pbar = tqdm(loader, desc="Validate C40", leave=False)
    
    with torch.inference_mode():
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            with torch.amp.autocast(device, enabled=True):
                _, logist = model(images)
                loss = loss_fn(logist, labels)
                
            total_loss += loss.item()
            probs = torch.sigmoid(logist)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    n = len(loader)
    return total_loss / n, roc_auc_score(all_labels, all_probs)

    
def main():
    set_title(title_name="Thông tin dữ liệu")
    train_data, val_data = load_parquet_data(PARQUET_PATH / "train_data.parquet"), load_parquet_data(PARQUET_PATH / "val_data.parquet")
    train_subset, val_subset = get_benchmark_subset(train_data), get_benchmark_subset(val_data)
    
    real_count = int((train_subset['label'] == 0).sum())
    fake_count = int((train_subset['label'] == 1).sum())
    class_counts = [real_count, fake_count]
    print(f"Dữ liệu train: {len(train_data)}\nDữ liệu val: {len(val_data)}")
    print(f"Số lớp (train): {train_data["label"].value_counts()}")
    
    set_title(title_name="Thông tin loader (B, K, H, W)")
    train_loader = create_loader(train_subset, C40_IMAGES_DIR, TRANSFORM, is_train=True, drop_last=True)
    val_loader = create_loader(val_subset, C40_IMAGES_DIR, TRANSFORM, is_train=False, drop_last=False)
    train_images, train_labels = next(iter(train_loader))
    print(f"Image Shape: {train_images.shape}, Label Shape: {train_labels.shape}")
    
    set_title(title_name="Thông tin model")
    base_model, _, _ = create_model(MODEL_NAME)
    state_dict = torch.load(MODEL_CHECKPOINT, map_location=DEVICE)
    base_model.load_state_dict(state_dict)
    model = supcon_model.SupConConvNeXt(base_model, proj_dim=128).to(DEVICE)
    print(f"Tên model: {MODEL_CHECKPOINT.name}")
    print(f"Tải trọng số đã được huấn luyện vào {MODEL_CHECKPOINT.name}")
    
    set_title(title_name="Thông tin Loss Function")
    cls_loss_fn = create_loss("cb_focal", class_counts, compression="c40")
    con_loss_fn = supcon_loss.SingleViewSupConLoss(temperature=0.07)
    print(f"Hàm mất mát model: CBFocal\nHàm mất mát SupCon: SupConLoss")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-2)
    scaler = torch.amp.GradScaler(DEVICE, enabled=True)
    lambda_con = 0.1
    epochs=5
    best_val_auc = 0.0
    
    set_title("Huấn luyện model")
    for epoch in range(1, epochs+1):
        train_loss, train_cls, train_con = train_one_epoch_finetune(model, train_loader, cls_loss_fn, con_loss_fn, optimizer, scaler, lambda_con, DEVICE)
        val_loss, val_auc = validate(model, val_loader, cls_loss_fn, DEVICE)
        
        print(f"Epoch [{epoch}/{epochs}] - Train Loss: {train_loss:.4f} (Cls: {train_cls:.4f}, Con: {train_con:.4f}) | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")
        
        # Lưu checkpoint base_model để dùng trực tiếp cho inference sau này
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            save_path = CHECKPOINTS / "convnext_nano_c40_finetune_supcon.pt"
            torch.save(model.base_model.state_dict(), save_path)
            print(f"Saved new best model to {save_path.name} (Val AUC: {best_val_auc:.4f})")

if __name__ == "__main__":
    main()