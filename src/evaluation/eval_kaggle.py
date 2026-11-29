import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from tqdm.auto import tqdm


def _sample_stratified(df, max_videos, random_state=42):
    """Stratified subsample preserving the Real/Fake ratio."""
    if max_videos is None or max_videos >= len(df):
        return df.reset_index(drop=True)
    frac = max_videos / len(df)
    parts = [
        grp.sample(n=max(1, int(round(len(grp) * frac))), random_state=random_state)
        for _, grp in df.groupby("label")
    ]
    return pd.concat(parts, ignore_index=True).iloc[:max_videos].reset_index(drop=True)


def evaluate_dataframe(
    metadata_df,
    predictor,
    name=None,
    max_videos=None,
    threshold=0.5,
    random_state=42,
    plot=True,
    save_csv_path=None,
):
    """
    Evaluate WaveletVideoPredictor on a metadata DataFrame containing ['video_path', 'label'].
    Labels follow: 0 = Real, 1 = Fake.
    """
    required_cols = {"video_path", "label"}
    if not required_cols.issubset(metadata_df.columns):
        raise ValueError(f"DataFrame must contain columns {required_cols}, got {list(metadata_df.columns)}")

    dataset_name = name or (str(metadata_df["dataset"].iloc[0]) if "dataset" in metadata_df.columns else "Dataset")
    eval_df = _sample_stratified(metadata_df, max_videos, random_state=random_state)

    records = []
    skipped = 0
    for row in tqdm(eval_df.itertuples(index=False), total=len(eval_df), desc=f"Evaluating {dataset_name}"):
        prob = predictor.predict_video(row.video_path)
        if prob is None:
            skipped += 1
            continue
        records.append({
            "video_path": row.video_path,
            "label": int(row.label),
            "pred_prob": prob,
            "pred_label": int(prob >= threshold),
        })

    if not records:
        raise RuntimeError(f"No valid faces detected in any video for {dataset_name}.")

    res_df = pd.DataFrame(records)
    if save_csv_path is not None:
        res_df.to_csv(save_csv_path, index=False)

    y_true = res_df["label"].to_numpy()
    y_prob = res_df["pred_prob"].to_numpy()
    y_pred = res_df["pred_label"].to_numpy()

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    has_both_classes = len(np.unique(y_true)) == 2
    auc = roc_auc_score(y_true, y_prob) if has_both_classes else float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    real_tnr = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    fake_tpr = tp / (tp + fn) if (tp + fn) > 0 else float("nan")

    print(f"\n=== EVALUATION REPORT: {dataset_name} ===")
    print(f"Evaluated Videos : {len(res_df):,} (Skipped no-face: {skipped:,})")
    print(f"Class Counts     : Real={(y_true == 0).sum():,} | Fake={(y_true == 1).sum():,}")
    print(f"ROC-AUC          : {auc:.4f}")
    print(f"Balanced Accuracy: {bal_acc * 100:.2f}%")
    print(f"Raw Accuracy     : {acc * 100:.2f}%")
    print(f"Real Specificity : {real_tnr * 100:.2f}% | Fake Recall: {fake_tpr * 100:.2f}%")
    print(f"Confusion Matrix : TN={tn}, FP={fp} | FN={fn}, TP={tp}")

    if plot and has_both_classes:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

        ax1.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Curve (AUC = {auc:.4f})")
        ax1.plot([0, 1], [0, 1], color="navy", lw=1.2, linestyle="--", label="Random Guess")
        ax1.set_title(f"{dataset_name}: ROC Curve", fontweight="bold")
        ax1.set_xlabel("False Positive Rate")
        ax1.set_ylabel("True Positive Rate")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="lower right")

        ax2.hist(y_prob[y_true == 0], bins=25, alpha=0.65, density=True, color="steelblue", label="Real (Label = 0)")
        ax2.hist(y_prob[y_true == 1], bins=25, alpha=0.65, density=True, color="crimson", label="Fake (Label = 1)")
        ax2.axvline(x=threshold, color="black", linestyle="--", lw=1.4, label=f"Threshold ({threshold})")
        ax2.set_title(f"{dataset_name}: Fake Probability Distribution", fontweight="bold")
        ax2.set_xlabel("Predicted Fake Probability")
        ax2.set_ylabel("Density")
        ax2.set_xlim([0, 1])
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend()

        plt.suptitle(f"OUT-OF-DISTRIBUTION EVALUATION: {dataset_name.upper()}", fontsize=13, fontweight="bold", y=1.03)
        plt.tight_layout()
        plt.show()

    return {
        "dataset": dataset_name,
        "evaluated": len(res_df),
        "skipped": skipped,
        "auc": auc,
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
        "real_specificity": real_tnr,
        "fake_recall": fake_tpr,
        "confusion_matrix": cm,
        "predictions_df": res_df,
    }
