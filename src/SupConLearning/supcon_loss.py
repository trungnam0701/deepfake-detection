import torch
import torch.nn as nn
import torch.nn.functional as F

class SingleViewSupConLoss(nn.Module):
    """
    Supervised Contrastive Loss hỗ trợ cân bằng trọng số giữa lớp Real và Fake (class_balanced=True).
    Khi batch có tỷ lệ lệch (ví dụ 1 Real : 3 Fake), loss vẫn chia đều 50% gradient cho Real và 50% cho Fake.
    """

    def __init__(self, temperature=0.07, class_balanced=True):
        super().__init__()
        self.temperature = temperature
        self.class_balanced = class_balanced

    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]
        flat_labels = labels.contiguous().view(-1)

        # 1. Chuẩn hóa L2 & tính Cosine Similarity matrix (B x B)
        features = F.normalize(features, p=2, dim=1)
        sim_matrix = torch.matmul(features, features.T) / self.temperature

        # 2. Mask positive: cùng nhãn, bỏ đường chéo chính (i != j)
        col_labels = flat_labels.view(-1, 1)
        mask_same = torch.eq(col_labels, col_labels.T).float().to(device)
        logits_mask = torch.ones_like(mask_same) - torch.eye(batch_size, device=device)
        mask_positives = mask_same * logits_mask

        # 3. Log-probabilities (trừ max logits để tránh tràn số exp)
        logits_max, _ = torch.max(sim_matrix * logits_mask, dim=1, keepdim=True)
        logits = sim_matrix - logits_max.detach()
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

        # 4. Tính loss cho từng anchor có ít nhất 1 cặp positive hợp lệ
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
