import numpy as np
import torch
from sklearn.metrics import roc_curve
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


@torch.inference_mode()
def run_rnn_test(model, loader, use_amp, device, threshold=0.5):
    model.eval()
    all_probs, all_preds, all_labels = [], [], []

    for features, mask, labels in loader:
        features = features.to(device)
        mask = mask.to(device)

        with torch.amp.autocast(device, enabled=use_amp):
            logits = model(features, mask).squeeze(-1)
        probs = torch.sigmoid(logits.float())
        preds = (probs >= threshold).int()

        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return np.array(all_probs), np.array(all_preds), np.array(all_labels)


def find_balanced_threshold(y_true, y_probs, max_fpr=None):
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    if max_fpr is not None:
        # Ép tỷ lệ báo nhầm Real <= max_fpr (vd: 0.10 = tối đa 10% báo nhầm)
        valid = np.where(fpr <= max_fpr)[0]
        idx = valid[-1] if len(valid) > 0 else 0
    else:
        # Youden's J: bất biến theo tỷ lệ mất cân bằng Real/Fake
        idx = int(np.argmax(tpr - fpr))
    return float(thresholds[idx])


find_best_threshold = find_balanced_threshold


def calculate_metrics(y_true, y_probs, threshold=0.5):
    y_preds = (y_probs >= threshold).astype(int)

    return [
        accuracy_score(y_true, y_preds),
        precision_score(y_true, y_preds, zero_division=0),
        recall_score(y_true, y_preds, zero_division=0),
        f1_score(y_true, y_preds, average="macro"),
        roc_auc_score(y_true, y_probs),
    ]
