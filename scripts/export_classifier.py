import json
import pickle
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch

from classifier.hybird_model import ConvNeXtLogRegModel

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = ROOT / "checkpoints"
MODELS_DIR = ROOT / "models"

LOGREG_BUNDLE_PATH = CHECKPOINTS_DIR / "logreg_640d.pkl"
CLASSIFIER_ONNX_PATH = MODELS_DIR / "convnext_logreg_640d.onnx"
META_PATH = MODELS_DIR / "logreg_model_meta.json"

MAX_FRAMES = 32


def load_logreg_bundle(bundle_path=LOGREG_BUNDLE_PATH):
    """Đọc gói LogisticRegression 640-D + ngưỡng phân loại đã lưu từ statistic_ml.ipynb."""
    if not Path(bundle_path).exists():
        raise FileNotFoundError(f"Không tìm thấy gói model LogReg tại: {bundle_path}")

    with open(bundle_path, "rb") as file:
        return pickle.load(file)


def verify_logreg_equivalence(model, logreg):
    """Đối chiếu xác suất đầu ra giữa scikit-learn LogisticRegression và head tuyến tính trong PyTorch."""
    rng = np.random.default_rng(42)
    in_dim = int(logreg.coef_.shape[-1])
    sample_feats = rng.standard_normal((32, in_dim)).astype(np.float32)

    sklearn_probs = logreg.predict_proba(sample_feats)[:, 1].astype(np.float32)
    with torch.no_grad():
        torch_probs = model.forward_head_640d(torch.from_numpy(sample_feats)).numpy()

    max_diff = float(np.max(np.abs(sklearn_probs - torch_probs)))
    if max_diff >= 1e-5:
        raise RuntimeError(f"Sai số giữa sklearn LogReg và PyTorch vượt ngưỡng cho phép: {max_diff:.2e}")
    print(f"Verified sklearn vs PyTorch LogReg head | max_abs_diff={max_diff:.2e}")


def export_classifier():
    """Đóng gói ConvNeXt-Nano v5 backbone + LogisticRegression 640-D (không scaler) thành 1 file ONNX duy nhất."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_logreg_bundle()

    logreg = bundle["logreg"]
    threshold = float(bundle["threshold"])
    backbone_name = bundle.get("backbone_name", "convnext_nano_supcon_v5.pt")
    backbone_path = CHECKPOINTS_DIR / backbone_name
    feature_dim = int(bundle.get("feature_dim", logreg.coef_.shape[-1]))

    backbone = timm.create_model("convnext_nano", pretrained=False, num_classes=1)
    backbone_state = torch.load(backbone_path, map_location="cpu", weights_only=True)
    backbone.load_state_dict(backbone_state)

    model = ConvNeXtLogRegModel(
        backbone=backbone,
        logreg_coef=logreg.coef_,
        logreg_intercept=logreg.intercept_,
    ).eval()

    verify_logreg_equivalence(model, logreg)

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
        "classifier_type": "LogisticRegression",
        "backbone_name": backbone_name,
        "threshold": round(threshold, 6),
        "max_frames": MAX_FRAMES,
        "face_size": 224,
        "min_face_size": 40,
        "margin_ratio": 0.30,
        "feature_dim": feature_dim,
        "logreg_C": float(logreg.C),
        "class_weight": str(logreg.class_weight),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {META_PATH} (threshold={meta['threshold']})")


if __name__ == "__main__":
    export_classifier()
