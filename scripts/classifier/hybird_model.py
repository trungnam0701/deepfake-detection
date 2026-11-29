import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

class ConvNeXtGRUModel(nn.Module):
    """Gộp tiền xử lý + ConvNeXt-Nano (640D, L2-norm) + GRU + Sigmoid vào 1 graph duy nhất."""

    def __init__(self, backbone, rnn_head):
        super().__init__()
        self.backbone = backbone
        self.rnn_head = rnn_head
        self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, faces):
        # Nhận mảng uint8 (T, 3, 224, 224) hệ RGB -> chuẩn hóa khớp lúc train
        normalized = (faces.float() / 255.0 - self.mean) / self.std
        spatial_feats = self.backbone.forward_features(normalized)
        pooled_feats = self.backbone.forward_head(spatial_feats, pre_logits=True)

        # Chuẩn hóa L2 từng vector 640D rồi thêm chiều batch (1, T, 640) đưa vào GRU
        unit_feats = F.normalize(pooled_feats, p=2, dim=1).unsqueeze(0)
        logit = self.rnn_head(unit_feats).squeeze()
        return torch.sigmoid(logit)