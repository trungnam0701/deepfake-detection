from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .reid_tracker import FaceReIDTracker, MobileFaceNetReID
from video_process import (
    crop_face,
    filter_top_frontal_faces,
    iter_video_frames,
    letterbox_frame,
    read_frames_at_indices,
)


class BaseReIDFaceExtractor:
    """
    Khung xử lý chung theo kiến trúc 4 bước:
      1. Phát hiện khuôn mặt kèm 5 điểm mốc trên từng frame.
      2. Lọc chính diện (Frontality Gate >= 0.45) & chọn Top-2 ngay trước khi Tracking.
      3. Theo dõi bằng Kalman Filter + MobileFaceNet Re-ID (chạy thưa) + Hungarian Matching.
      4. Đóng băng track khi bị che khuất (Lost Buffer 30-45 frames) & làm mượt box bằng EMA.
    """

    def __init__(
        self,
        reid_onnx_path=None,
        providers=None,
        face_size=224,
        max_frames=32,
        conf_thresh=0.50,
        iou_thresh=0.45,
        min_face_size=40,
        margin_ratio=0.30,
        frontal_only=True,
        min_symmetry=0.45,
        min_track_len=3,
        max_tracks=2,
        track_stride=1,
        reid_interval=12,
        max_lost_frames=40,
        ema_alpha=0.65,
    ):
        self.face_size = face_size
        self.max_frames = max_frames
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.min_face_size = min_face_size
        self.margin_ratio = margin_ratio
        self.frontal_only = frontal_only
        self.min_symmetry = min_symmetry
        self.min_track_len = min_track_len
        self.max_tracks = max_tracks
        self.track_stride = max(1, int(track_stride))
        self.reid_interval = reid_interval
        self.max_lost_frames = max_lost_frames
        self.ema_alpha = ema_alpha

        self.reid_extractor = None
        if reid_onnx_path is not None and Path(reid_onnx_path).exists():
            self.reid_extractor = MobileFaceNetReID(reid_onnx_path, providers=providers)

    def detect_frame(self, frame):
        """Phát hiện khuôn mặt trên 1 frame và áp dụng ngay Frontality Gate + Top-2 Filter."""
        raise NotImplementedError

    def _filter_candidates(self, candidates, img_w, img_h):
        """Áp dụng Bước 2 (Frontality Gate & giới hạn Top-2) trên danh sách khuôn mặt vừa phát hiện."""
        return filter_top_frontal_faces(
            candidates,
            img_w=img_w,
            img_h=img_h,
            min_face_size=self.min_face_size,
            frontal_only=self.frontal_only,
            min_symmetry=self.min_symmetry,
            max_faces=self.max_tracks,
        )

    @staticmethod
    def _sample_history(history, max_count):
        """Chọn tối đa max_count vị trí trải đều trên toàn bộ lịch sử xuất hiện của nhân vật."""
        total = len(history)
        if total <= max_count:
            return list(history)
        positions = [int((i + 0.5) * total / max_count) for i in range(max_count)]
        return [history[pos] for pos in positions]

    def extract_tracks(self, video_path, return_meta=False):
        """
        Chạy tracking xuyên suốt video để lấy chuỗi bbox mượt cho từng ID, sau đó trích xuất tối đa
        max_frames ảnh khuôn mặt 224x224 cách đều nhau cho mô hình phân loại Deepfake.
        """
        tracker = FaceReIDTracker(
            reid_extractor=self.reid_extractor,
            reid_interval=self.reid_interval,
            max_lost_frames=self.max_lost_frames,
            ema_alpha=self.ema_alpha,
        )

        for frame_idx, frame in iter_video_frames(video_path, stride=self.track_stride):
            detections = self.detect_frame(frame)
            tracker.step(frame_idx, frame, detections)

        tracked_list = tracker.collect_tracks(min_track_len=self.min_track_len)
        if self.max_tracks is not None:
            tracked_list = tracked_list[: self.max_tracks]

        if not tracked_list:
            return ([], []) if return_meta else []

        # Gom tất cả chỉ số frame cần cắt ảnh của mọi ID để chỉ giải mã lại video đúng 1 lượt
        sampled_per_track = [self._sample_history(track.history, self.max_frames) for track in tracked_list]
        needed_indices = {frame_idx for items in sampled_per_track for frame_idx, _ in items}
        decoded_frames = read_frames_at_indices(video_path, needed_indices)

        valid_tracks = []
        for track, sampled_items in zip(tracked_list, sampled_per_track):
            faces = []
            for frame_idx, smooth_box in sampled_items:
                frame = decoded_frames.get(frame_idx)
                if frame is None:
                    continue
                crop = crop_face(frame, smooth_box, self.face_size, self.margin_ratio)
                if crop is not None:
                    faces.append(crop)

            if len(faces) >= self.min_track_len:
                valid_tracks.append((np.stack(faces, axis=0), track.history))

        if not valid_tracks:
            return ([], []) if return_meta else []

        track_arrays = [faces for faces, _ in valid_tracks]
        if return_meta:
            return track_arrays, [history for _, history in valid_tracks]
        return track_arrays


class YuNetFaceExtractor(BaseReIDFaceExtractor):
    """Bước 1: Phát hiện khuôn mặt + 5 điểm mốc tốc độ cao (~2-4 ms/frame) bằng YuNet ONNX."""

    def __init__(
        self,
        yunet_onnx_path,
        reid_onnx_path=None,
        detect_max_side=640,
        **kwargs,
    ):
        super().__init__(reid_onnx_path=reid_onnx_path, **kwargs)
        self.yunet_onnx_path = str(yunet_onnx_path)
        self.detect_max_side = int(detect_max_side)
        self._input_size = (320, 320)
        self.detector = cv2.FaceDetectorYN.create(
            self.yunet_onnx_path,
            "",
            self._input_size,
            float(self.conf_thresh),
            float(self.iou_thresh),
            5000,
        )

    def detect_frame(self, frame):
        img_h, img_w = frame.shape[:2]
        scale = min(1.0, self.detect_max_side / max(img_w, img_h))
        scaled_w = max(32, int(round(img_w * scale)))
        scaled_h = max(32, int(round(img_h * scale)))

        if (scaled_w, scaled_h) != self._input_size:
            self._input_size = (scaled_w, scaled_h)
            self.detector.setInputSize(self._input_size)

        resized = frame if scale == 1.0 else cv2.resize(frame, self._input_size, interpolation=cv2.INTER_LINEAR)
        _, raw_faces = self.detector.detect(resized)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        candidates = []
        inv_scale = 1.0 / scale
        for row in raw_faces:
            x1 = float(np.clip(row[0] * inv_scale, 0, img_w))
            y1 = float(np.clip(row[1] * inv_scale, 0, img_h))
            x2 = float(np.clip((row[0] + row[2]) * inv_scale, 0, img_w))
            y2 = float(np.clip((row[1] + row[3]) * inv_scale, 0, img_h))
            landmarks = (row[4:14].reshape(5, 2) * inv_scale).astype(np.float32)
            score = float(row[14])

            candidates.append(
                {
                    "box": (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                    "landmarks": landmarks,
                    "score": score,
                }
            )

        return self._filter_candidates(candidates, img_w, img_h)


class YOLOFaceExtractor(BaseReIDFaceExtractor):
    """Bộ phát hiện khuôn mặt + 5 điểm mốc bằng YOLOv8n-Face ONNX tích hợp Re-ID Tracker mới."""

    def __init__(
        self,
        yolo_onnx_path,
        reid_onnx_path=None,
        providers=None,
        input_size=640,
        **kwargs,
    ):
        super().__init__(reid_onnx_path=reid_onnx_path, providers=providers, **kwargs)
        self.input_size = input_size

        if providers is None:
            available = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )

        self.session = ort.InferenceSession(str(yolo_onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def detect_frame(self, frame):
        img_h, img_w = frame.shape[:2]
        tensor, scale, pad_x, pad_y = letterbox_frame(frame, self.input_size)
        pred = self.session.run(None, {self.input_name: tensor[None, ...]})[0][0]

        scores = pred[4]
        keep = scores >= self.conf_thresh
        if not np.any(keep):
            return []

        coords = pred[:4, keep].T
        kps = pred[5:, keep].T
        kept_scores = scores[keep]

        x1 = np.clip((coords[:, 0] - coords[:, 2] * 0.5 - pad_x) / scale, 0, img_w)
        y1 = np.clip((coords[:, 1] - coords[:, 3] * 0.5 - pad_y) / scale, 0, img_h)
        x2 = np.clip((coords[:, 0] + coords[:, 2] * 0.5 - pad_x) / scale, 0, img_w)
        y2 = np.clip((coords[:, 1] + coords[:, 3] * 0.5 - pad_y) / scale, 0, img_h)

        xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(xywh, kept_scores.tolist(), self.conf_thresh, self.iou_thresh)
        if len(indices) == 0:
            return []

        candidates = []
        for idx in np.asarray(indices).reshape(-1):
            pts = kps[idx].reshape(5, 3)[:, :2].astype(np.float32)
            pts[:, 0] = (pts[:, 0] - pad_x) / scale
            pts[:, 1] = (pts[:, 1] - pad_y) / scale
            candidates.append(
                {
                    "box": (int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])),
                    "landmarks": pts,
                    "score": float(kept_scores[idx]),
                }
            )

        return self._filter_candidates(candidates, img_w, img_h)
