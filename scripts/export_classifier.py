import json
from pathlib import Path

import onnxruntime as ort
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.io import ImageReadMode, read_image

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = ROOT / "checkpoints"
MODELS_DIR = ROOT / "models"

BACKBONE_PT_PATH = CHECKPOINTS_DIR / "convnext_nano_supcon.pt"
LSTM_PT_PATH = CHECKPOINTS_DIR / "bi_gru_640d.pt"

CLASSIFIER_ONNX_PATH = MODELS_DIR / "convnext_bi_gru_640d.onnx"
META_PATH = MODELS_DIR / "model_meta.json"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class RNNHead(nn.Module):
    """Tái dựng cấu trúc phân loại GRU khớp với config lưu trong gru_640d.pt."""

    def __init__(self, input_size, proj_size, hidden_size, num_layers, rnn_type, use_bidirectional):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, proj_size),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        rnn_class = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_class(
            input_size=proj_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=use_bidirectional,
            dropout=0.3 if num_layers > 1 else 0.0,
        )
        pooled_size = hidden_size * (2 if use_bidirectional else 1) * 2
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_size),
            nn.Dropout(0.4),
            nn.Linear(pooled_size, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, features):
        hidden = self.input_layer(features)
        seq_out, _ = self.rnn(hidden)
        mean_pool = seq_out.mean(dim=1)
        max_pool = seq_out.max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=1)
        return self.classifier(pooled)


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


def load_combined_model():
    """Nạp trọng số từ convnext_nano_c40_finetune_supcon.pt và gru_640d.pt."""
    backbone = timm.create_model("convnext_nano", pretrained=False, num_classes=1)
    backbone_state = torch.load(BACKBONE_PT_PATH, map_location="cpu", weights_only=True)
    backbone.load_state_dict(backbone_state)

    gru_checkpoint = torch.load(LSTM_PT_PATH, map_location="cpu", weights_only=False)
    rnn_head = RNNHead(**gru_checkpoint["config"])
    rnn_head.load_state_dict(gru_checkpoint["state_dict"])

    model = ConvNeXtGRUModel(backbone, rnn_head).eval()
    return model, float(gru_checkpoint["threshold"]), gru_checkpoint["config"]


def export_classifier():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model, threshold, gru_config = load_combined_model()

    # dynamo=False để đóng gói toàn bộ trọng số vào duy nhất 1 file .onnx (không tạo .onnx.data)
    dummy_faces = torch.randint(0, 256, (8, 3, 224, 224), dtype=torch.uint8)
    torch.onnx.export(
        model,
        (dummy_faces,),
        str(CLASSIFIER_ONNX_PATH),
        input_names=["faces"],
        output_names=["fake_prob"],
        dynamic_axes={"faces": {0: "num_frames"}},
        opset_version=18,
        dynamo=False,
    )
    size_mb = CLASSIFIER_ONNX_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved {CLASSIFIER_ONNX_PATH} ({size_mb:.2f} MB)")

    meta = {
        "model_name": "convnext_bi_gru_640d",
        "threshold": round(threshold, 4),
        "max_frames": 32,
        "face_size": 224,
        "min_face_size": 32,
        "margin_ratio": 0.10,
        "gru_config": gru_config,
    }
    
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {META_PATH} (threshold={meta['threshold']})")

if __name__ == "__main__":
    export_classifier()
