import onnxruntime as ort
import numpy as np
import cv2

from video_process import letterbox_frame, is_frontal_face, sample_video_frames, crop_face

class YOLOFaceExtractor:
    """Pipeline trích xuất khuôn mặt chính diện lớn nhất (1 nhân vật chính) bằng YOLOv8n-Face ONNX."""

    def __init__(
        self,
        yolo_onnx_path,
        providers=None,
        input_size=640,
        face_size=224,
        max_frames=32,
        conf_thresh=0.50,
        iou_thresh=0.45,
        min_face_size=32,
        margin_ratio=0.10,
        frontal_only=True,
        min_track_len=3,
        max_tracks=1,
    ):
        self.input_size = input_size
        self.face_size = face_size
        self.max_frames = max_frames
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.min_face_size = min_face_size
        self.margin_ratio = margin_ratio
        self.frontal_only = frontal_only
        self.min_track_len = min_track_len
        self.max_tracks = max_tracks

        # Ưu tiên chạy trên GPU (CUDA) nếu môi trường hỗ trợ, ngược lại dùng CPU
        if providers is None:
            available = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(yolo_onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def detect_boxes(self, frames):
        """Chạy YOLOv8n-Face theo batch và trả về các bbox chính diện hợp lệ (sắp xếp lớn nhất trước)."""
        if not frames:
            return []

        tensors = []
        meta = []
        for frame in frames:
            tensor, scale, pad_x, pad_y = letterbox_frame(frame, self.input_size)
            tensors.append(tensor)
            meta.append((scale, pad_x, pad_y, frame.shape[1], frame.shape[0]))

        # Đầu ra yolov8n_face.onnx có shape (N, 20, 8400): 4 tọa độ (cx, cy, w, h) + 1 conf + 15 keypoints
        batch = np.stack(tensors, axis=0)
        outputs = self.session.run(None, {self.input_name: batch})[0]

        all_boxes = []
        for pred, (scale, pad_x, pad_y, img_w, img_h) in zip(outputs, meta):
            scores = pred[4]
            keep = scores >= self.conf_thresh
            if not np.any(keep):
                all_boxes.append([])
                continue

            # Quy đổi tọa độ box và 3 keypoints (2 mắt + mũi) về kích thước ảnh gốc
            coords = pred[:4, keep].T
            kps = pred[5:, keep].T
            kept_scores = scores[keep]
            x1 = np.clip((coords[:, 0] - coords[:, 2] * 0.5 - pad_x) / scale, 0, img_w)
            y1 = np.clip((coords[:, 1] - coords[:, 3] * 0.5 - pad_y) / scale, 0, img_h)
            x2 = np.clip((coords[:, 0] + coords[:, 2] * 0.5 - pad_x) / scale, 0, img_w)
            y2 = np.clip((coords[:, 1] + coords[:, 3] * 0.5 - pad_y) / scale, 0, img_h)

            # Lọc các khung mặt chồng lấn nhau bằng NMS
            xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
            indices = cv2.dnn.NMSBoxes(xywh, kept_scores.tolist(), self.conf_thresh, self.iou_thresh)

            frame_boxes = []
            if len(indices) > 0:
                for idx in np.asarray(indices).reshape(-1):
                    bx1, by1, bx2, by2 = int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])
                    box_w = bx2 - bx1
                    if box_w < self.min_face_size or (by2 - by1) < self.min_face_size:
                        continue

                    if self.frontal_only:
                        eye1_x = (kps[idx, 0] - pad_x) / scale
                        eye2_x = (kps[idx, 3] - pad_x) / scale
                        nose_x = (kps[idx, 6] - pad_x) / scale
                        if not is_frontal_face(eye1_x, eye2_x, nose_x, box_w):
                            continue

                    frame_boxes.append((bx1, by1, bx2, by2))

            # Sắp xếp mặt lớn nhất lên đầu để luôn chọn nhân vật chính
            frame_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
            all_boxes.append(frame_boxes)

        return all_boxes

    def extract_tracks(self, video_path, return_meta=False):
        """
        Trích xuất duy nhất 1 chuỗi khuôn mặt chính diện lớn nhất (nhân vật chính) trong video.
        Trả về list gồm 1 mảng uint8 có shape (T, 3, 224, 224) hệ RGB để tương thích classifier.
        """
        frames, frame_indices = sample_video_frames(video_path, self.max_frames, return_indices=True)
        if not frames:
            return ([], []) if return_meta else []

        boxes_per_frame = self.detect_boxes(frames)
        faces = []
        boxes = []

        for frame_idx, frame, frame_boxes in zip(frame_indices, frames, boxes_per_frame):
            if not frame_boxes:
                continue

            # Chỉ lấy đúng 1 khuôn mặt chính diện lớn nhất ở mỗi frame (bỏ người đi lướt qua nền)
            main_box = frame_boxes[0]
            crop = crop_face(frame, main_box, self.face_size, self.margin_ratio)
            if crop is None:
                continue

            faces.append(crop)
            boxes.append((frame_idx, main_box))

        if not faces:
            return ([], []) if return_meta else []

        track_arrays = [np.stack(faces, axis=0)]
        if return_meta:
            return track_arrays, [boxes]

        return track_arrays