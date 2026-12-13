import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .yolov8n_face import BaseReIDFaceExtractor


class BlazeFaceExtractor(BaseReIDFaceExtractor):
    """
    Bộ phát hiện khuôn mặt đơn tầng bằng MediaPipe BlazeFace kết hợp Frontality Gate Top-2
    và Re-ID Tracker (đã loại bỏ cơ chế chạy lồng 2 tầng YOLO + BlazeFace ROI cũ).
    """

    def __init__(
        self,
        model_path,
        reid_onnx_path=None,
        **kwargs,
    ):
        super().__init__(reid_onnx_path=reid_onnx_path, **kwargs)

        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            min_detection_confidence=float(self.conf_thresh),
        )
        self.detector = vision.FaceDetector.create_from_options(options)

    def detect_frame(self, frame):
        """Phát hiện khuôn mặt trực tiếp trên frame bằng BlazeFace và lọc qua Frontality Gate Top-2."""
        img_h, img_w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)

        candidates = []
        for det in result.detections:
            bbox = det.bounding_box
            x1 = max(0, int(bbox.origin_x))
            y1 = max(0, int(bbox.origin_y))
            x2 = min(img_w, int(bbox.origin_x + bbox.width))
            y2 = min(img_h, int(bbox.origin_y + bbox.height))

            landmarks = None
            if det.keypoints and len(det.keypoints) >= 3:
                # Lấy 3 điểm mốc đầu của BlazeFace (mắt phải, mắt trái, chóp mũi) để tính độ đối xứng góc mặt
                landmarks = np.array(
                    [[kp.x * img_w, kp.y * img_h] for kp in det.keypoints[:3]],
                    dtype=np.float32,
                )

            score = float(det.categories[0].score) if det.categories else 1.0
            candidates.append(
                {
                    "box": (x1, y1, x2, y2),
                    "landmarks": landmarks,
                    "score": score,
                }
            )

        return self._filter_candidates(candidates, img_w, img_h)
