import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def plot_training_analysis(stage1_results, stage2_results, best_loss_key, save_dir=None):
    """
    Vẽ 3 biểu đồ phân tích:
    1. Quá trình hội tụ (Val AUC) của 3 Loss trên ConvNeXt Nano.
    2. So sánh hiệu năng của 3 Models cùng dùng Loss tốt nhất.
    3. So sánh VRAM (GB) và Thời gian huấn luyện (phút).
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # -------------------------------------------------------------
    # BIỂU ĐỒ 1: Quá trình huấn luyện 3 hàm Loss (ConvNeXt Nano)
    # -------------------------------------------------------------
    ax1 = axes[0]
    colors = {"bce": "#1f77b4", "focal": "#ff7f0e", "cb_focal": "#2ca02c"}
    labels = {"bce": "BCE", "focal": "Focal Loss", "cb_focal": "CB-Focal Loss"}

    for loss_key, res in stage1_results.items():
        epochs_range = range(1, len(res["history"]["val_auc"]) + 1)
        ax1.plot(
            epochs_range,
            res["history"]["val_auc"],
            marker="o",
            linewidth=2,
            label=labels.get(loss_key, loss_key),
            color=colors.get(loss_key, None)
        )

    ax1.set_title("Quá trình học của 3 Loss (ConvNeXt Nano)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation ROC-AUC")
    ax1.set_ylim(0.5, 1.0)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right")

    # -------------------------------------------------------------
    # BIỂU ĐỒ 2: So sánh 3 Models cùng dùng Loss tốt nhất
    # -------------------------------------------------------------
    ax2 = axes[1]
    models = list(stage2_results.keys())
    aucs = [stage2_results[m]["best_val_auc"] for m in models]
    
    bars2 = ax2.bar(models, aucs, color=["#4c72b0", "#55a868", "#c44e52"], width=0.45)
    ax2.bar_label(bars2, fmt="%.4f", padding=3, fontsize=10)
    ax2.set_title(f"So sánh 3 Models với {best_loss_key.upper()}", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Best Validation ROC-AUC")
    ax2.set_ylim(0.5, 1.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    # -------------------------------------------------------------
    # BIỂU ĐỒ 3: VRAM (GB) và Thời gian huấn luyện (phút)
    # -------------------------------------------------------------
    ax3 = axes[2]
    x = np.arange(len(models))
    width = 0.35

    vrams = [stage2_results[m]["peak_vram_gb"] for m in models]
    times = [stage2_results[m]["training_time_min"] for m in models]

    b_vram = ax3.bar(x - width/2, vrams, width, label="Đỉnh VRAM (GB)", color="#4878d0")
    b_time = ax3.bar(x + width/2, times, width, label="Thời gian (phút)", color="#ee854a")

    ax3.bar_label(b_vram, fmt="%.2f", padding=3, fontsize=9)
    ax3.bar_label(b_time, fmt="%.1f m", padding=3, fontsize=9)

    ax3.axhline(y=6.0, color="red", linestyle=":", linewidth=1.5, label="Giới hạn 6GB VRAM")
    ax3.set_title("Tiêu thụ VRAM & Thời gian chạy", fontsize=12, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(models)
    ax3.grid(axis="y", linestyle="--", alpha=0.5)
    ax3.legend(loc="upper right", fontsize=9)

    plt.tight_layout()

    # Lưu biểu đồ vào thư mục nếu có chỉ định
    if save_dir:
        save_path = Path(save_dir) / "training_analysis.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"\n[INFO] Đã lưu biểu đồ phân tích vào: {save_path}")

    plt.show()
    
def plot_test_evaluation(stage1_metrics, stage2_metrics, best_loss_key, save_dir=None):
    """
    Vẽ 2 biểu đồ cột nhóm:
    1. So sánh 3 Loss trên ConvNeXt Nano (trục X: 3 loss, mỗi loss có 4 cột chỉ số).
    2. So sánh 3 Models với Loss tốt nhất (trục X: 3 models, mỗi model có 4 cột chỉ số).
    """
    metrics_keys = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    bar_width = 0.18

    # -------------------------------------------------------------
    # BIỂU ĐỒ 1: ConvNeXt Nano với 3 Loss
    # -------------------------------------------------------------
    ax1 = axes[0]
    losses = list(stage1_metrics.keys())
    x1 = np.arange(len(losses))

    for i, (m_key, m_label, color) in enumerate(zip(metrics_keys, metric_labels, colors)):
        offsets = x1 + (i - 1.5) * bar_width
        values = [stage1_metrics[l][m_key] for l in losses]
        bars = ax1.bar(offsets, values, width=bar_width, label=m_label, color=color)
        ax1.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

    ax1.set_title("ConvNeXt Nano: Đánh giá theo 3 Hàm Loss trên Test Set", fontsize=11, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([l.upper() for l in losses], fontsize=10)
    ax1.set_ylabel("Điểm số (0.0 - 1.0)")
    ax1.set_ylim(0.0, 1.15)
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # -------------------------------------------------------------
    # BIỂU ĐỒ 2: So sánh 3 Models cùng dùng Loss tốt nhất
    # -------------------------------------------------------------
    ax2 = axes[1]
    models = list(stage2_metrics.keys())
    x2 = np.arange(len(models))

    for i, (m_key, m_label, color) in enumerate(zip(metrics_keys, metric_labels, colors)):
        offsets = x2 + (i - 1.5) * bar_width
        values = [stage2_metrics[m][m_key] for m in models]
        bars = ax2.bar(offsets, values, width=bar_width, label=m_label, color=color)
        ax2.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

    ax2.set_title(f"So sánh 3 Models cùng dùng {best_loss_key.upper()} trên Test Set", fontsize=11, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models, fontsize=10)
    ax2.set_ylabel("Điểm số (0.0 - 1.0)")
    ax2.set_ylim(0.0, 1.15)
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    if save_dir:
        save_path = Path(save_dir) / "test_evaluation_metrics_c40.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"\n[INFO] Đã lưu biểu đồ đánh giá test vào: {save_path}")

    plt.show()
    
def plot_two_models_comparison(
    metrics_m1, 
    metrics_m2, 
    model1_name="Baseline (c23)", 
    model2_name="Fine-tuned SupCon (c40)", 
    title="So sánh hiệu năng 2 Models trên tập Test C40",
    save_path=None
):
    """
    Vẽ biểu đồ cột nhóm so sánh trực tiếp 2 mô hình qua 4 chỉ số:
    Accuracy, Precision, Recall, F1-Score.
    """
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    
    # Lấy giá trị tương ứng từ 2 dictionary metrics
    vals_m1 = [metrics_m1[k] for k in metric_keys]
    vals_m2 = [metrics_m2[k] for k in metric_keys]
    x = np.arange(len(metric_labels))  # Vị trí các nhóm trên trục X
    width = 0.35                       # Độ rộng mỗi cột
    fig, ax = plt.subplots(figsize=(9, 6))
    
    # Vẽ 2 nhóm cột cho 2 model
    rects1 = ax.bar(x - width/2, vals_m1, width, label=model1_name, color="#5B9BD5", edgecolor="black", linewidth=0.5)
    rects2 = ax.bar(x + width/2, vals_m2, width, label=model2_name, color="#ED7D31", edgecolor="black", linewidth=0.5)
    # Hiển thị số liệu chi tiết trên đầu mỗi cột
    ax.bar_label(rects1, fmt="%.4f", padding=3, fontsize=9, fontweight="bold")
    ax.bar_label(rects2, fmt="%.4f", padding=3, fontsize=9, fontweight="bold")
    # Trang trí biểu đồ
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Điểm số (0.0 - 1.0)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11, fontweight="bold")
    ax.set_ylim(0.0, 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=10, frameon=True)
    plt.tight_layout()
    
    # Lưu ảnh nếu có chỉ định đường dẫn
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"[INFO] Đã lưu biểu đồ so sánh vào: {save_path}")
    plt.show()