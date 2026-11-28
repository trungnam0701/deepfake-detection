import shutil
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
YOLO_URL = "https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov8n-face.pt"
YOLO_PT_PATH = ROOT / "models/yolov8n-face.pt"
YOLO_ONNX_PATH = ROOT / "models/yolov8n_face.onnx"

def export_yolo_face():
    YOLO_PT_PATH.parent.mkdir(parents=True, exist_ok=True)
    YOLO_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not YOLO_PT_PATH.exists():
        print(f"Downloading {YOLO_PT_PATH.name}...")
        urllib.request.urlretrieve(YOLO_URL, YOLO_PT_PATH)

    exported_file = Path(YOLO(str(YOLO_PT_PATH)).export(format="onnx", dynamic=True, opset=18))
    shutil.move(str(exported_file), str(YOLO_ONNX_PATH))

    session = ort.InferenceSession(str(YOLO_ONNX_PATH), providers=["CPUExecutionProvider"])
    dummy_input = np.zeros((1, 3, 640, 640), dtype=np.float32)
    output = session.run(None, {session.get_inputs()[0].name: dummy_input})[0]
    print(f"Saved {YOLO_ONNX_PATH} | output shape: {output.shape}")


if __name__ == "__main__":
    export_yolo_face()