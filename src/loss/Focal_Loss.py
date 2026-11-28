import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, samples_per_class=None, alpha=None, gamma=None, compression="c23"):
        """
        - alpha: Tính từ tỷ lệ mẫu Real / Tổng mẫu: alpha = N_real / (N_real + N_fake)
                 Khi đó nhãn 1 (Fake) có trọng số alpha, nhãn 0 (Real) có trọng số 1 - alpha.
        - gamma: Tính từ tỷ lệ mất cân bằng IR = N_majority / N_minority: gamma = min(2.0, log2(IR)).
                 Với tập c40 (ảnh nén nhiều nhiễu), giảm gamma xuống 1.0 để ổn định gradient.
        """
        super().__init__()
        if samples_per_class is not None:
            n_0, n_1 = samples_per_class[0], samples_per_class[1]
            if alpha is None:
                alpha = n_0 / (n_0 + n_1)
            if gamma is None:
                ir = max(n_0, n_1) / max(min(n_0, n_1), 1)
                gamma = min(2.0, float(np.log2(ir)))
                if compression == "c40":
                    gamma = min(gamma, 1.0)
        else:
            alpha = 0.25 if alpha is None else alpha
            gamma = 2.0 if gamma is None else gamma

        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * ((1 - p_t) ** self.gamma) * bce
        return loss.mean()


class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, samples_per_class, beta=None, gamma=None, compression="c23"):
        """
        samples_per_class: list/array [N_real, N_fake] tính từ tập train.
        - beta: Theo bài báo Cui et al. (CVPR 2019): beta = (N - 1) / N = 1 - 1 / N với N là tổng số mẫu train.
        - gamma: Theo tỷ lệ mất cân bằng IR: gamma = min(2.0, log2(IR)).
                 Với tập c40, giảm gamma xuống 1.0.
        """
        super().__init__()
        samples_per_class = np.array(samples_per_class, dtype=np.float64)
        n_total = np.sum(samples_per_class)

        if beta is None:
            beta = (n_total - 1.0) / n_total

        if gamma is None:
            ir = np.max(samples_per_class) / max(np.min(samples_per_class), 1.0)
            gamma = min(2.0, float(np.log2(ir)))
            if compression == "c40":
                gamma = min(gamma, 1.0)

        effective_num = 1.0 - np.power(beta, samples_per_class)
        weights = (1.0 - beta) / np.array(effective_num)

        # Chuẩn hóa tổng trọng số về số lớp (2) để giữ nguyên thang đo learning rate
        weights = weights / np.sum(weights) * len(samples_per_class)

        self.beta = float(beta)
        self.gamma = float(gamma)
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)

        # Lấy trọng số tương ứng: targets == 0 -> weights[0] (Real), targets == 1 -> weights[1] (Fake)
        cb_weights = torch.where(targets == 0, self.weights[0], self.weights[1])
        loss = cb_weights * ((1 - p_t) ** self.gamma) * bce
        return loss.mean()