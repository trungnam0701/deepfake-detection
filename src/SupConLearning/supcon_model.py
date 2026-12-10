import torch.nn as nn

class SupConConvNeXt(nn.Module):
    """
    Wrapper ConvNeXt kèm MLP Projection Head (640 -> 640 -> 128) và Dropout regularization.
    Khi huấn luyện SupCon: tính loss trên không gian chiếu 128-D để giữ không gian đặc trưng gốc 640-D
    giàu thông tin và tránh co cụm quá gắt vào ảnh Real của FF++.
    """

    def __init__(self, base_model, proj_dim=128, dropout=0.1):
        super().__init__()
        self.base_model = base_model
        in_features = base_model.num_features  # 640 với ConvNeXt Nano

        # Projection Head: 640 -> ReLU -> Dropout -> 128
        self.projector = nn.Sequential(
            nn.Linear(in_features, in_features),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, proj_dim),
        )

    def forward(self, x):
        feats = self.base_model.forward_features(x)
        pooled = self.base_model.forward_head(feats, pre_logits=True)  # (B, 640)
        logits = self.base_model.forward_head(feats).squeeze(-1)       # (B,)
        embeddings = self.projector(pooled)                            # (B, 128)
        return embeddings, logits
