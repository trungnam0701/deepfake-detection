import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ConvNeXtLogRegModel(nn.Module):
    """Gộp tiền xử lý + ConvNeXt-Nano (640D, L2-norm) + Mean Pooling (640D) + LogisticRegression + Sigmoid."""

    def __init__(self, backbone, logreg_coef, logreg_intercept):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1))

        in_dim = int(logreg_coef.shape[-1])
        self.head = nn.Linear(in_dim, 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.as_tensor(logreg_coef.reshape(1, in_dim), dtype=torch.float32))
            self.head.bias.copy_(torch.as_tensor(logreg_intercept.reshape(1), dtype=torch.float32))

    def forward_head_640d(self, video_feat):
        """Dự đoán xác suất Fake trực tiếp từ vector trung bình 640-D (không dùng StandardScaler)."""
        logit = self.head(video_feat).squeeze(-1)
        return torch.sigmoid(logit)

    def forward(self, faces):
        # Nhận mảng uint8 (T, 3, 224, 224) hệ RGB -> chuẩn hóa khớp lúc huấn luyện backbone
        normalized = (faces.float() / 255.0 - self.mean) / self.std
        spatial_feats = self.backbone.forward_features(normalized)
        pooled_feats = self.backbone.forward_head(spatial_feats, pre_logits=True)
        unit_feats = F.normalize(pooled_feats, p=2, dim=1)

        # Tổng hợp đặc trưng cấp video 640-D thuần túy bằng trung bình các frame
        video_feat = unit_feats.mean(dim=0)
        return self.forward_head_640d(video_feat)
