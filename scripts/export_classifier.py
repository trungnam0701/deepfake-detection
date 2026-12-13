import json
import pickle
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch

from classifier.hybird_model import ConvNeXtMLPModel

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = ROOT / "checkpoints"
MODELS_DIR = ROOT / "models"

MLP_BUNDLE_PATH = CHECKPOINTS_DIR / "mlp_643d.pkl"
CLASSIFIER_ONNX_PATH = MODELS_DIR / "convnext_mlp_643d.onnx"
META_PATH = MODELS_DIR / "mlp_model_meta.json"

MAX_FRAMES = 32


def load_mlp_bundle(bundle_path=MLP_BUNDLE_PATH):
    """Đọc gói StandardScaler + MLPClassifier + ngưỡng phân loại đã huấn luyện từ statistic_ml.ipynb."""
    if not Path(bundle_path).exists():
        raise FileNotFoundError(f"Không tìm thấy gói model MLP tại: {bundle_path}")

    with open(bundle_path, "rb") as file:
        return pickle.load(file)


def verify_mlp_equivalence(model, scaler, mlp):
    """Đối chiếu xác suất đầu ra giữa scikit-learn MLP và nhánh MLP trong PyTorch trước khi xuất ONNX."""
    rng = np.random.default_rng(42)
    sample_feats = rng.standard_normal((32, int(scaler.mean_.shape[0]))).astype(np.float32)

    sklearn_probs = mlp.predict_proba(scaler.transform(sample_feats))[:, 1].astype(np.float32)
    with torch.no_grad():
        torch_probs = model.forward_head_643d(torch.from_numpy(sample_feats)).numpy()

    max_diff = float(np.max(np.abs(sklearn_probs - torch_probs)))
    if max_diff >= 1e-5:
        raise RuntimeError(f"Sai số giữa sklearn MLP và PyTorch vượt ngưỡng cho phép: {max_diff:.2e}")
    print(f"Verified sklearn vs PyTorch MLP head | max_abs_diff={max_diff:.2e}")


def export_classifier():
    """Đóng gói ConvNeXt-Nano backbone + StandardScaler + MLP thành 1 file ONNX duy nhất cho giao diện web."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_mlp_bundle()

    scaler = bundle["scaler"]
    mlp = bundle["mlp"]
    threshold = float(bundle["threshold"])
    backbone_name = bundle.get("backbone_name", "convnext_nano_supcon_v4.pt")
    backbone_path = CHECKPOINTS_DIR / backbone_name

    backbone = timm.create_model("convnext_nano", pretrained=False, num_classes=1)
    backbone_state = torch.load(backbone_path, map_location="cpu", weights_only=True)
    backbone.load_state_dict(backbone_state)

    model = ConvNeXtMLPModel(
        backbone=backbone,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        mlp_coefs=mlp.coefs_,
        mlp_intercepts=mlp.intercepts_,
    ).eval()

    verify_mlp_equivalence(model, scaler, mlp)

    # dynamo=False để đóng gói toàn bộ trọng số vào duy nhất 1 file .onnx (không sinh kèm .onnx.data)
    dummy_faces = torch.randint(0, 256, (12, 3, 224, 224), dtype=torch.uint8)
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

    # Kiểm tra khớp đầu ra giữa PyTorch toàn luồng và ONNX Runtime
    with torch.no_grad():
        torch_out = float(model(dummy_faces).item())
    session = ort.InferenceSession(str(CLASSIFIER_ONNX_PATH), providers=["CPUExecutionProvider"])
    onnx_out = float(session.run(None, {"faces": dummy_faces.numpy()})[0])
    onnx_diff = abs(torch_out - onnx_out)
    print(f"Verified PyTorch vs ONNX Runtime | torch={torch_out:.6f} | onnx={onnx_out:.6f} | diff={onnx_diff:.2e}")

    size_mb = CLASSIFIER_ONNX_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved {CLASSIFIER_ONNX_PATH} ({size_mb:.2f} MB)")

    meta = {
        "model_name": CLASSIFIER_ONNX_PATH.stem,
        "backbone_name": backbone_name,
        "threshold": round(threshold, 6),
        "max_frames": MAX_FRAMES,
        "face_size": 224,
        "min_face_size": 40,
        "margin_ratio": 0.30,
        "feature_dim": int(scaler.mean_.shape[0]),
        "hidden_layer_sizes": list(mlp.hidden_layer_sizes),
        "mlp_alpha": float(mlp.alpha),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {META_PATH} (threshold={meta['threshold']})")


if __name__ == "__main__":
    export_classifier()
