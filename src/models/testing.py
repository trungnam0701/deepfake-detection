import torch
import numpy as np
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, precision_score, f1_score, recall_score

def run_test(model, checkpoint_path, test_loader, device, threshold=0.5):
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    
    use_amp = (device == "cuda")
    all_preds, all_labels = [], []
    with torch.inference_mode():
        for images, labels in tqdm(test_loader, desc=f"Testing{checkpoint_path.stem}", leave=False):
                images = images.to(device)
                with torch.amp.autocast(device, enabled=use_amp):
                    logits = model(images).squeeze(-1)
                probs = torch.sigmoid(logits)
                preds = (probs >= threshold).int().cpu().numpy()
                
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    metrics = {
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "precision": float(precision_score(all_labels, all_preds, zero_division=0)),
        "recall": float(recall_score(all_labels, all_preds, zero_division=0)),
        "f1": float(f1_score(all_labels, all_preds, zero_division=0)),
    }
    
    print(
        f"[{checkpoint_path.stem}] "
        f"Acc: {metrics['accuracy']:.4f} | "
        f"Prec: {metrics['precision']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f}"
    )
    
    return metrics

