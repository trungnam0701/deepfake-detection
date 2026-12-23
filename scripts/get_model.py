import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_ONNX_PATH = MODELS_DIR / "face_detection_yunet.onnx"

BUFFALO_SC_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
MOBILEFACENET_ONNX_PATH = MODELS_DIR / "mobilefacenet.onnx"


def download_yunet():
    """Tải mô hình phát hiện khuôn mặt + 5 điểm mốc YuNet (ONNX)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not YUNET_ONNX_PATH.exists():
        print(f"Downloading {YUNET_ONNX_PATH.name}...")
        urllib.request.urlretrieve(YUNET_URL, YUNET_ONNX_PATH)

    detector = cv2.FaceDetectorYN.create(str(YUNET_ONNX_PATH), "", (320, 320))
    _, faces = detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))
    print(f"Verified {YUNET_ONNX_PATH} | detector ready (faces={faces})")


def download_mobilefacenet():
    """Tải mô hình Face Re-ID MobileFaceNet (w600k_mbf.onnx - 512D) từ gói InsightFace buffalo_sc."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not MOBILEFACENET_ONNX_PATH.exists():
        zip_path = MODELS_DIR / "buffalo_sc.zip"
        print("Downloading MobileFaceNet (buffalo_sc.zip)...")
        urllib.request.urlretrieve(BUFFALO_SC_URL, zip_path)
        try:
            with zipfile.ZipFile(zip_path, "r") as archive:
                with archive.open("w600k_mbf.onnx") as src, open(MOBILEFACENET_ONNX_PATH, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        finally:
            zip_path.unlink(missing_ok=True)

    session = ort.InferenceSession(str(MOBILEFACENET_ONNX_PATH), providers=["CPUExecutionProvider"])
    dummy_input = np.zeros((1, 3, 112, 112), dtype=np.float32)
    output = session.run(None, {session.get_inputs()[0].name: dummy_input})[0]
    print(f"Verified {MOBILEFACENET_ONNX_PATH} | embedding shape: {output.shape}")


if __name__ == "__main__":
    download_yunet()
    download_mobilefacenet()
