import json
from pathlib import Path
import timm
import torch

from classifier.rnn import RNNHead
from classifier.hybird_model import ConvNeXtGRUModel

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = ROOT / "checkpoints"
MODELS_DIR = ROOT / "models"

BACKBONE_PT_PATH = CHECKPOINTS_DIR / "convnext_nano_supcon.pt"
LSTM_PT_PATH = CHECKPOINTS_DIR / "bi_gru_640d.pt"

CLASSIFIER_ONNX_PATH = MODELS_DIR / "convnext_bi_gru_640d.onnx"
META_PATH = MODELS_DIR / "model_meta.json"

def load_combined_model(basic_model, combine_model):
    """Nạp trọng số từ convnext_nano_c40_finetune_supcon.pt và gru_640d.pt."""
    backbone = timm.create_model("convnext_nano", pretrained=False, num_classes=1)
    backbone_state = torch.load(BACKBONE_PT_PATH, map_location="cpu", weights_only=True)
    backbone.load_state_dict(backbone_state)

    gru_checkpoint = torch.load(LSTM_PT_PATH, map_location="cpu", weights_only=False)
    rnn_head = basic_model(**gru_checkpoint["config"])
    rnn_head.load_state_dict(gru_checkpoint["state_dict"])

    model = combine_model(backbone, rnn_head).eval()
    return model, float(gru_checkpoint["threshold"]), gru_checkpoint["config"]


def export_classifier():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    basic_model = RNNHead()
    combine_model = ConvNeXtGRUModel()
    model, threshold, gru_config = load_combined_model(basic_model, combine_model)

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
