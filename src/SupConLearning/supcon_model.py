import torch.nn as nn

class SupConConvNeXt(nn.Module):
    """
    Wrapper ConvNeXt đa nhiệm: trích xuất song song Logits (phân loại) và Embeddings (SupCon).
    """
    def __init__(self, base_model, proj_dim=128):
        super().__init__()
        self.base_model = base_model
        in_features = base_model.num_features  # 640 với ConvNeXt Nano
        
        # Projection Head: 640 -> 640 -> 128
        self.projector = nn.Sequential(
            nn.Linear(in_features, in_features),
            nn.ReLU(inplace=True),
            nn.Linear(in_features, proj_dim)
        )
        
    def forward(self, x):
        feats = self.base_model.forward_features(x)
        pooled = self.base_model.forward_head(feats, pre_logits=True)  # (B, 640)
        logits = self.base_model.forward_head(feats).squeeze(-1)       # (B,)
        embeddings = self.projector(pooled)                            # (B, 128)
        return embeddings, logits
