import torch
import torch.nn as nn
import torch.nn.functional as F

class SingleViewSupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]
        
        # 1. Chuẩn hóa L2 & tính Cosine Similarity matrix (B x B)
        features = F.normalize(features, p=2, dim=1)
        sim_matrix = torch.matmul(features, features.T) / self.temperature
        
        # 2. Mask positive: cùng nhãn, bỏ đường chéo chính (i != j)
        labels = labels.contiguous().view(-1, 1)
        mask_same = torch.eq(labels, labels.T).float().to(device)
        logits_mask = torch.ones_like(mask_same) - torch.eye(batch_size, device=device)
        mask_positives = mask_same * logits_mask
        
        # 3. Log-probabilities (trừ max logits để tránh tràn số exp)
        logits_max, _ = torch.max(sim_matrix * logits_mask, dim=1, keepdim=True)
        logits = sim_matrix - logits_max.detach()
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
        
        # 4. Trung bình loss trên các anchor có positive hợp lệ
        mean_log_prob_pos = (mask_positives * log_prob).sum(1) / (mask_positives.sum(1) + 1e-8)
        valid = (mask_positives.sum(1) > 0)
        if not valid.any():
            return torch.tensor(0.0, device=device, requires_grad=True)
            
        return -mean_log_prob_pos[valid].mean()
