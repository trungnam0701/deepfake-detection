from pathlib import Path
import json

import numpy as np
import onnxruntime as ort


class OnnxDeepfakeClassifier:
    """Phân loại chuỗi khuôn mặt (T, 3, 224, 224) thành 0 (Real) hoặc 1 (Fake) bằng ONNX."""

    def __init__(
        self,
        classifier_onnx_path,
        meta_path=None,
        threshold=None,
        providers=None,
        max_frames=None,
    ):
        meta = {}
        if meta_path is not None and Path(meta_path).exists():
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))

        if threshold is None:
            threshold = float(meta.get("threshold", 0.59))
        if max_frames is None:
            max_frames = int(meta.get("max_frames", 32))

        self.threshold = threshold
        self.max_frames = max_frames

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

    def _predict_window(self, window_faces):
        """Chạy ONNX trên đúng 1 chuỗi con khuôn mặt shape (W, 3, 224, 224) uint8."""
        faces = np.ascontiguousarray(window_faces, dtype=np.uint8)
        prob = self.session.run(None, {self.input_name: faces})[0]
        return float(prob)

    def predict_track(self, face_track, track_boxes=None):
        """
        Dự đoán xác suất Fake [0.0, 1.0] cho toàn bộ chuỗi khuôn mặt (tối đa max_frames=32)
        để bảo toàn đầy đủ thống kê trung bình và sai phân thời gian cho mô hình phân loại MLP.
        """
        if len(face_track) == 0:
            return 0.0

        faces = face_track[: self.max_frames]
        # Nếu track chỉ có 1 frame thì nhân đôi để diffs=[0.0], khớp logic gán 0 lúc train
        if len(faces) == 1:
            faces = np.repeat(faces, 2, axis=0)

        return self._predict_window(faces)

    def predict_tracks(self, tracks, track_boxes=None):
        """
        Dự đoán trên danh sách nhiều track khuôn mặt của 1 video.
        Lấy xác suất lớn nhất giữa các nhân vật: chỉ cần 1 người là Fake thì video là Fake (1).
        """
        if not tracks:
            return None

        if track_boxes is not None and len(track_boxes) == len(tracks):
            boxes_list = track_boxes
        else:
            boxes_list = [None] * len(tracks)

        track_probs = [
            self.predict_track(track, boxes)
            for track, boxes in zip(tracks, boxes_list)
        ]
        video_prob = max(track_probs)
        pred_label = int(video_prob >= self.threshold)

        return {
            "label": pred_label,
            "prob": video_prob,
            "track_probs": track_probs,
        }

    def predict_video(self, video_path, face_extractor):
        """Chạy trọn luồng từ video .mp4 -> trích xuất khuôn mặt (+ bbox gốc) -> phân loại 0 (Real) / 1 (Fake)."""
        tracks, track_boxes = face_extractor.extract_tracks(video_path, return_meta=True)
        return self.predict_tracks(tracks, track_boxes=track_boxes)
