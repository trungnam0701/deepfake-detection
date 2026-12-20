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

        # 5. Cân bằng 50-50 giữa nhóm anchor Real (0) và Fake (1) để Fake không áp đảo gradient khi batch tỷ lệ 1:3
        real_valid = valid & (flat_labels == 0)
        fake_valid = valid & (flat_labels == 1)

        if real_valid.any() and fake_valid.any():
            return 0.5 * loss_per_anchor[real_valid].mean() + 0.5 * loss_per_anchor[fake_valid].mean()

        return loss_per_anchor[valid].mean()
