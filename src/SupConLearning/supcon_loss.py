import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleViewSupConLoss(nn.Module):
    """
    Supervised Contrastive Loss hỗ trợ cân bằng trọng số giữa lớp Real và Fake (class_balanced=True)
    và Hard Negative Weighting (hard_negative_beta > 0) để tập trung đẩy mạnh các cặp khác lớp dễ nhầm nhất.
    """

    def __init__(self, temperature=0.07, class_balanced=True, hard_negative_beta=0.0):
        super().__init__()
        self.temperature = temperature
        self.class_balanced = class_balanced
        self.hard_negative_beta = hard_negative_beta

    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]
        flat_labels = labels.contiguous().view(-1)

        # 1. Chuẩn hóa L2 & tính Cosine Similarity ở float32 để tránh tràn/hụt số khi bật AMP
        features = F.normalize(features.float(), p=2, dim=1)
        cos_sim = torch.matmul(features, features.T)
        sim_matrix = cos_sim / self.temperature

        # 2. Mask positive (cùng nhãn, i != j) và mask negative (khác nhãn)
        col_labels = flat_labels.view(-1, 1)
        mask_same = torch.eq(col_labels, col_labels.T).float().to(device)
        logits_mask = torch.ones_like(mask_same) - torch.eye(batch_size, device=device)
        mask_positives = mask_same * logits_mask
        mask_negatives = (1.0 - mask_same) * logits_mask

        # 3. Hard Negative Weighting: tăng trọng số cho cặp khác nhãn có cos_sim cao, giữ nguyên tổng trọng số negative
        if self.hard_negative_beta > 0.0:
            neg_weights = torch.exp(self.hard_negative_beta * cos_sim.detach()) * mask_negatives
            neg_counts = mask_negatives.sum(1, keepdim=True)
            neg_weights = neg_weights / (neg_weights.sum(1, keepdim=True) + 1e-8) * neg_counts
            pair_weights = mask_positives + neg_weights
        else:
            pair_weights = logits_mask

        # 4. Log-probabilities (trừ max logits để tránh tràn số exp)
        logits_max, _ = torch.max(sim_matrix * logits_mask, dim=1, keepdim=True)
        logits = sim_matrix - logits_max.detach()
        exp_logits = torch.exp(logits) * pair_weights
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

        # 5. Tính loss cho từng anchor có ít nhất 1 cặp positive hợp lệ
        pos_counts = mask_positives.sum(1)
        mean_log_prob_pos = (mask_positives * log_prob).sum(1) / (pos_counts + 1e-8)
        loss_per_anchor = -mean_log_prob_pos
        valid = pos_counts > 0

        if not valid.any():
            return torch.tensor(0.0, device=device, requires_grad=True)

        if not self.class_balanced:
            return loss_per_anchor[valid].mean()

        # 6. Cân bằng 50-50 giữa nhóm anchor Real (0) và Fake (1) để Fake không áp đảo gradient khi batch tỷ lệ 1:3
        real_valid = valid & (flat_labels == 0)
        fake_valid = valid & (flat_labels == 1)

        if real_valid.any() and fake_valid.any():
            return 0.5 * loss_per_anchor[real_valid].mean() + 0.5 * loss_per_anchor[fake_valid].mean()

        return loss_per_anchor[valid].mean()


class CompressionInvariantSupConLoss(nn.Module):
    """
    Hàm mất mát đa mục tiêu cho SupCon v5 (Kháng nén & Tổng quát hóa Cross-Dataset):
      1. Multi-View Class-Balanced SupCon (trên 128-D): gom cụm cùng nhãn từ các video khác nhau + cặp song sinh (C23, C40_nén_chồng).
      2. Direct 640-D Compression Alignment + Relational Consistency: ép trực tiếp vector 640-D (dùng lúc suy luận)
         của cùng một khuôn mặt ở bản nét và bản nén nặng phải trùng hướng trên mặt cầu đơn vị.
      3. Class-Balanced Auxiliary BCE + Probability Consistency (trên head 640-D): giữ siêu phẳng phân tách tuyến tính
         cân bằng 50-50 giữa Real & Fake và ngăn xác suất Fake sụp đổ khi video bị nén sâu CRF 35-40.
    """

    def __init__(
        self,
        temperature=0.08,
        hard_negative_beta=0.75,
        lambda_align=1.50,
        lambda_rel=0.50,
        lambda_cls=0.40,
        lambda_cons=0.50,
        label_smoothing=0.05,
    ):
        super().__init__()
        self.supcon = SingleViewSupConLoss(
            temperature=temperature,
            class_balanced=True,
            hard_negative_beta=hard_negative_beta,
        )
        self.lambda_align = lambda_align
        self.lambda_rel = lambda_rel
        self.lambda_cls = lambda_cls
        self.lambda_cons = lambda_cons
        self.label_smoothing = label_smoothing

    @staticmethod
    def _class_balanced_mean(values, labels):
        real_mask = labels == 0
        fake_mask = labels == 1
        if real_mask.any() and fake_mask.any():
            return 0.5 * values[real_mask].mean() + 0.5 * values[fake_mask].mean()
        return values.mean()

    def forward(self, proj_c23, logits_c23, pooled_c23, proj_c40, logits_c40, pooled_c40, labels):
        flat_labels = labels.contiguous().view(-1).float()

        # 1. Multi-view SupCon trên tập hợp 2N mẫu [nhánh C23; nhánh C40 nén chồng]
        proj_all = torch.cat([proj_c23, proj_c40], dim=0)
        labels_all = torch.cat([flat_labels, flat_labels], dim=0)
        loss_supcon = self.supcon(proj_all, labels_all)

        # 2. Căn chỉnh trực tiếp không gian đặc trưng 640-D gốc (ép u_c23 và u_c40 trùng hướng trên mặt cầu L2)
        u_c23 = F.normalize(pooled_c23.float(), p=2, dim=1)
        u_c40 = F.normalize(pooled_c40.float(), p=2, dim=1)
        pair_cos = (u_c23 * u_c40).sum(dim=1)
        loss_align = self._class_balanced_mean(1.0 - pair_cos, flat_labels)

        # Bảo toàn cấu trúc góc tương đối giữa các khuôn mặt trong batch khi chịu nén
        sim_c23 = torch.matmul(u_c23, u_c23.T)
        sim_c40 = torch.matmul(u_c40, u_c40.T)
        loss_rel = F.mse_loss(sim_c40, sim_c23.detach()) + F.mse_loss(sim_c23, sim_c40.detach())

        # 3. Nhánh phân loại tuyến tính cân bằng 50-50 trên 640-D kèm ràng buộc bất biến xác suất giữa 2 mức nén
        logits_23_fp32 = logits_c23.float().view(-1)
        logits_40_fp32 = logits_c40.float().view(-1)
        targets = flat_labels * (1.0 - 2.0 * self.label_smoothing) + self.label_smoothing

        bce_23 = F.binary_cross_entropy_with_logits(logits_23_fp32, targets, reduction="none")
        bce_40 = F.binary_cross_entropy_with_logits(logits_40_fp32, targets, reduction="none")
        loss_cls = 0.5 * (
            self._class_balanced_mean(bce_23, flat_labels) + self._class_balanced_mean(bce_40, flat_labels)
        )

        prob_23 = torch.sigmoid(logits_23_fp32)
        prob_40 = torch.sigmoid(logits_40_fp32)
        loss_cons = self._class_balanced_mean((prob_23 - prob_40) ** 2, flat_labels)

        total_loss = (
            loss_supcon
            + self.lambda_align * loss_align
            + self.lambda_rel * loss_rel
            + self.lambda_cls * loss_cls
            + self.lambda_cons * loss_cons
        )

        balanced_cos = 1.0 - float(loss_align.detach().item())
        stats = {
            "loss": float(total_loss.detach().item()),
            "supcon": float(loss_supcon.detach().item()),
            "align": float(loss_align.detach().item()),
            "rel": float(loss_rel.detach().item()),
            "cls": float(loss_cls.detach().item()),
            "cons": float(loss_cons.detach().item()),
            "cos640": balanced_cos,
        }
        return total_loss, stats
