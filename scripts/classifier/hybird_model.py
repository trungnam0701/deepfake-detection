import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ConvNeXtMLPModel(nn.Module):
    """Gộp tiền xử lý + ConvNeXt-Nano (640D, L2-norm) + Statistical (643D) + StandardScaler + MLP + Sigmoid."""

    def __init__(self, backbone, scaler_mean, scaler_scale, mlp_coefs, mlp_intercepts):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1))

        self.register_buffer("scaler_mean", torch.tensor(scaler_mean, dtype=torch.float32))
        self.register_buffer("scaler_scale", torch.tensor(scaler_scale, dtype=torch.float32))

        # Dựng chuỗi các tầng tuyến tính + ReLU khớp chính xác với MLPClassifier của scikit-learn
        layers = []
        num_layers = len(mlp_coefs)
        for idx, (coef, intercept) in enumerate(zip(mlp_coefs, mlp_intercepts)):
            in_dim, out_dim = coef.shape
            linear = nn.Linear(in_dim, out_dim)
            with torch.no_grad():
                # scikit-learn lưu trọng số dạng (in_dim, out_dim), PyTorch dùng (out_dim, in_dim)
                linear.weight.copy_(torch.as_tensor(coef.T, dtype=torch.float32))
                linear.bias.copy_(torch.as_tensor(intercept, dtype=torch.float32))
            layers.append(linear)
            if idx < num_layers - 1:
                layers.append(nn.ReLU())

        self.mlp_head = nn.Sequential(*layers)

    def forward_head_643d(self, video_feat):
        """Chuẩn hóa vector 643-D bằng StandardScaler và dự đoán xác suất Fake qua mạng MLP."""
        scaled = (video_feat - self.scaler_mean) / self.scaler_scale
        logit = self.mlp_head(scaled).squeeze(-1)
        return torch.sigmoid(logit)

    def forward(self, faces):
        # Nhận mảng uint8 (T, 3, 224, 224) hệ RGB -> chuẩn hóa khớp lúc huấn luyện backbone
        normalized = (faces.float() / 255.0 - self.mean) / self.std
        spatial_feats = self.backbone.forward_features(normalized)
        pooled_feats = self.backbone.forward_head(spatial_feats, pre_logits=True)
        unit_feats = F.normalize(pooled_feats, p=2, dim=1)

        # Tổng hợp đặc trưng cấp video 643-D: [mean(640), mean(d), max(d), std(d)]
        mean_vec = unit_feats.mean(dim=0)
        diffs = torch.linalg.norm(unit_feats[1:] - unit_feats[:-1], dim=1)
        diff_mean = diffs.mean()
        diff_max = diffs.max()
        diff_std = torch.sqrt(((diffs - diff_mean) ** 2).mean().clamp(min=1e-12))
        diff_stats = torch.stack([diff_mean, diff_max, diff_std])
        video_feat = torch.cat([mean_vec, diff_stats], dim=0)

        return self.forward_head_643d(video_feat)
