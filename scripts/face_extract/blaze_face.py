import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .yolov8n_face import YOLOFaceExtractor
from video_process import is_frontal_face 

class BlazeFaceExtractor(YOLOFaceExtractor):
    def __init__(
        self,
        model_path,
        yolo_onnx_path=None,
        face_size=224,
        max_frames=32,
        conf_thresh=0.50,
        min_face_size=32,
        margin_ratio=0.30,
        roi_scale=3.0,
        frontal_only=True,
        min_track_len=3,
        max_tracks=1,
    ):
        self.face_size = face_size
        self.max_frames = max_frames
        self.conf_thresh = conf_thresh
        self.min_face_size = min_face_size
        self.margin_ratio = margin_ratio
        self.roi_scale = roi_scale
        self.frontal_only = frontal_only
        self.min_track_len = min_track_len
        self.max_tracks = max_tracks

        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            min_detection_confidence=conf_thresh,
        )
        self.detector = vision.FaceDetector.create_from_options(options)

        self.roi_locator = None
        if yolo_onnx_path is not None:
            self.roi_locator = YOLOFaceExtractor(
                yolo_onnx_path,
                conf_thresh=conf_thresh,
                min_face_size=min_face_size,
                frontal_only=False,
            )

    def _detect_in_region(self, region_bgr, offset_x=0, offset_y=0, img_w=0, img_h=0):
        reg_h, reg_w = region_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(region_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)

        boxes = []
        for det in result.detections:
            bbox = det.bounding_box
            x1 = max(0, int(offset_x + bbox.origin_x))
            y1 = max(0, int(offset_y + bbox.origin_y))
            x2 = min(img_w, int(offset_x + bbox.origin_x + bbox.width))
            y2 = min(img_h, int(offset_y + bbox.origin_y + bbox.height))

            if (x2 - x1) < self.min_face_size or (y2 - y1) < self.min_face_size:
                continue

            # Kiểm tra góc chính diện từ 3 keypoints BlazeFace (mắt phải, mắt trái, đầu mũi)
            if self.frontal_only and len(det.keypoints) >= 3:
                eye1_x = det.keypoints[0].x * reg_w
                eye2_x = det.keypoints[1].x * reg_w
                nose_x = det.keypoints[2].x * reg_w
                if not is_frontal_face(eye1_x, eye2_x, nose_x, bbox.width):
                    continue

            boxes.append((x1, y1, x2, y2))

        return boxes

    def detect_boxes(self, frames):
        if self.roi_locator is None:
            all_boxes = []
            for frame in frames:
                img_h, img_w = frame.shape[:2]
                frame_boxes = self._detect_in_region(frame, 0, 0, img_w, img_h)
                frame_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                all_boxes.append(frame_boxes[:1])
            return all_boxes

        yolo_boxes_per_frame = self.roi_locator.detect_boxes(frames)
        all_boxes = []

        for frame, yolo_boxes in zip(frames, yolo_boxes_per_frame):
            img_h, img_w = frame.shape[:2]
            best_main_box = []

            # Chỉ duyệt theo thứ tự mặt lớn nhất và dừng ngay khi lấy được nhân vật chính diện
            for yx1, yy1, yx2, yy2 in yolo_boxes:
                cx = (yx1 + yx2) // 2
                cy = (yy1 + yy2) // 2
                half = int(max(yx2 - yx1, yy2 - yy1) * self.roi_scale / 2)

                rx1 = max(0, cx - half)
                ry1 = max(0, cy - half)
                rx2 = min(img_w, cx + half)
                ry2 = min(img_h, cy + half)
                if rx2 <= rx1 or ry2 <= ry1:
                    continue

                roi_boxes = self._detect_in_region(frame[ry1:ry2, rx1:rx2], rx1, ry1, img_w, img_h)
                if roi_boxes:
                    best_box = max(roi_boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                    best_main_box = [best_box]
                    break

            all_boxes.append(best_main_box)

        return all_boxes