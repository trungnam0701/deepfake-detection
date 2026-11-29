import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


class OnnxDeepfakeClassifier:
    """Phân loại chuỗi khuôn mặt (T, 3, 224, 224) thành 0 (Real) hoặc 1 (Fake) bằng ONNX."""

    def __init__(self, classifier_onnx_path, meta_path=None, threshold=None, providers=None):
        if threshold is None:
            if meta_path is not None and Path(meta_path).exists():
                meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
                threshold = float(meta["threshold"])
            else:
                threshold = 0.73

        self.threshold = threshold

        # Ưu tiên chạy trên GPU (CUDA) với thuật toán cuDNN mặc định để tránh lỗi Conv2d 2x2 của ConvNeXt trên T4/P100
        if providers is None:
            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                providers = [
                    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}),
                    "CPUExecutionProvider",
                ]
            else:
                providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(classifier_onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def predict_track(self, face_track):
        """
        Dự đoán xác suất Fake [0.0, 1.0] cho 1 chuỗi khuôn mặt của 1 nhân vật.
        face_track: mảng numpy uint8 có shape (T, 3, 224, 224) hệ RGB.
        """
        faces = np.ascontiguousarray(face_track, dtype=np.uint8)
        prob = self.session.run(None, {self.input_name: faces})[0]
        return float(prob)

    def predict_tracks(self, tracks):
        """
        Dự đoán trên danh sách nhiều track khuôn mặt của 1 video.
        Lấy xác suất lớn nhất (max pooling): chỉ cần 1 người là Fake thì video là Fake (1).
        """
        if not tracks:
            return None

        track_probs = [self.predict_track(track) for track in tracks]
        video_prob = max(track_probs)
        pred_label = int(video_prob >= self.threshold)

        return {
            "label": pred_label,
            "prob": video_prob,
            "track_probs": track_probs,
        }

    def predict_video(self, video_path, face_extractor):
        """Chạy trọn luồng từ video .mp4 -> trích xuất khuôn mặt -> phân loại 0 (Real) / 1 (Fake)."""
        tracks = face_extractor.extract_tracks(video_path)
        return self.predict_tracks(tracks)
