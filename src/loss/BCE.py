import torch
import torch.nn as nn

class WeightedBCEWithLogitsLoss(nn.Module):
    def __init__(self, samples_per_class=None, pos_weight=None):
        """
        Công thức chuẩn PyTorch: pos_weight = N_negative (nhãn 0 - Real) / N_positive (nhãn 1 - Fake)
        """
        super().__init__()
        if pos_weight is None and samples_per_class is not None:
            n_neg, n_pos = samples_per_class[0], samples_per_class[1]
            pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
        elif pos_weight is not None and not isinstance(pos_weight, torch.Tensor):
            pos_weight = torch.tensor([pos_weight], dtype=torch.float32)

        self.pos_weight = pos_weight
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits, targets):
        return self.loss_fn(logits, targets)