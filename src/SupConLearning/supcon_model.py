import torch.nn as nn


class SupConConvNeXt(nn.Module):
    """
    Wrapper ConvNeXt kèm MLP Projection Head (640 -> LayerNorm -> GELU -> Dropout -> 128).
    Hỗ trợ:
      - Trả về đồng thời (embeddings_128d, logits_1d, pooled_640d) khi return_pooled=True để ép bất biến nén
        trực tiếp trên không gian 640-D (chính là không gian dùng khi trích xuất đặc trưng & xuất ONNX).
      - Đóng băng các tầng đầu (stem + stages.0) và phân tầng Learning Rate (layer-wise LR decay) để bảo toàn
        bộ lọc tổng quát ImageNet, giúp cải thiện khả năng tổng quát hóa sang Google DFD & Celeb-DF v2.
    """

    def __init__(self, base_model, proj_dim=128, dropout=0.2):
        super().__init__()
        self.base_model = base_model
        in_features = base_model.num_features  # 640 với ConvNeXt-Nano

        self.projector = nn.Sequential(
            nn.Linear(in_features, in_features),
            nn.LayerNorm(in_features),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, proj_dim),
        )

    def freeze_early_stages(self, num_frozen_stages=1):
        """Đóng băng stem và num_frozen_stages stage đầu tiên của ConvNeXt để tránh học thuộc nhiễu cảm biến FF++."""
        for param in self.base_model.stem.parameters():
            param.requires_grad = False

        stages = getattr(self.base_model, "stages", [])
        for stage_idx in range(min(num_frozen_stages, len(stages))):
            for param in stages[stage_idx].parameters():
                param.requires_grad = False

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total

    def build_param_groups(self, base_lr, weight_decay=2e-2):
        """
        Tạo nhóm tham số với Learning Rate tăng dần theo độ sâu (layer-wise LR) và tắt weight_decay
        trên bias / LayerNorm 1-D theo chuẩn tối ưu ConvNeXt.
        """
        stage_scales = {
            "stem": 0.20,
            "stages.0": 0.25,
            "stages.1": 0.35,
            "stages.2": 0.65,
            "stages.3": 1.00,
            "head": 1.25,
            "projector": 1.25,
        }
        grouped = {}

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            lr_scale = 1.0
            if name.startswith("projector."):
                lr_scale = stage_scales["projector"]
            elif name.startswith("base_model.head."):
                lr_scale = stage_scales["head"]
            elif name.startswith("base_model.stem."):
                lr_scale = stage_scales["stem"]
            else:
                for key in ("stages.0", "stages.1", "stages.2", "stages.3"):
                    if f"base_model.{key}." in name:
                        lr_scale = stage_scales[key]
                        break

            no_decay = param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
            wd = 0.0 if no_decay else weight_decay
            group_key = (lr_scale, wd)
            grouped.setdefault(group_key, []).append(param)

        param_groups = [
            {"params": params, "lr": base_lr * lr_scale, "lr_scale": lr_scale, "weight_decay": wd}
            for (lr_scale, wd), params in grouped.items()
        ]
        return param_groups

    def forward(self, x, return_pooled=False):
        feats = self.base_model.forward_features(x)
        pooled = self.base_model.forward_head(feats, pre_logits=True)  # (B, 640)
        logits = self.base_model.forward_head(feats).squeeze(-1)       # (B,)
        embeddings = self.projector(pooled)                            # (B, 128)
        if return_pooled:
            return embeddings, logits, pooled
        return embeddings, logits
