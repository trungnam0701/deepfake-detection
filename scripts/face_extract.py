import shutil
import subprocess
from bisect import bisect_right
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


def sample_video_frames(video_path, max_frames=32, return_indices=False):
    """Lấy tối đa max_frames khung hình cách đều nhau từ video .mp4 trực tiếp trên RAM."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return ([], []) if return_indices else []

    frames = []
    indices = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            # Trường hợp metadata video không báo tổng số frame: đọc tuần tự tới khi đủ
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                indices.append(len(frames))
                frames.append(frame)
            return (frames, indices) if return_indices else frames

        # Chọn các chỉ số frame trải đều toàn bộ thời lượng video
        target_count = min(max_frames, total_frames)
        target_indices = {int((i + 0.5) * total_frames / target_count) for i in range(target_count)}

        index = 0
        while index < total_frames and len(frames) < len(target_indices):
            if index in target_indices:
                # Chỉ decode đầy đủ các frame cần lấy
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
                indices.append(index)
            elif not cap.grab():
                # Bỏ qua nhanh các frame ở giữa mà không giải mã ảnh
                break
            index += 1
    finally:
        cap.release()

    return (frames, indices) if return_indices else frames


def letterbox_frame(frame, size=640):
    """Resize giữ nguyên tỷ lệ và đệm viền xám về size x size cho đầu vào YOLO."""
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    new_width = int(round(width * scale))
    new_height = int(round(height * scale))
    pad_x = (size - new_width) // 2
    pad_y = (size - new_height) // 2

    resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_height, pad_x:pad_x + new_width] = resized

    # Đổi BGR -> RGB, chuyển sang (C, H, W) và chuẩn hóa về [0, 1]
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return tensor, scale, pad_x, pad_y


def is_frontal_face(eye1_x, eye2_x, nose_x, box_width, min_eye_ratio=0.18, min_symmetry=0.22):
    """Kiểm tra khuôn mặt có hướng chính diện không dựa trên vị trí tương đối giữa mũi và 2 mắt."""
    if box_width <= 0:
        return False

    left_eye = min(eye1_x, eye2_x)
    right_eye = max(eye1_x, eye2_x)
    eye_dist = right_eye - left_eye

    # Mũi phải nằm giữa 2 mắt và khoảng cách 2 mắt đủ rộng (không bị co hẹp do quay nghiêng)
    if not (left_eye < nose_x < right_eye):
        return False
    if (eye_dist / box_width) < min_eye_ratio:
        return False

    # Độ cân xứng của mũi giữa 2 mắt (1.0 = thẳng tuyệt đối, < 0.35 = nghiêng mặt mạnh)
    left_dist = nose_x - left_eye
    right_dist = right_eye - nose_x
    symmetry = min(left_dist, right_dist) / max(left_dist, right_dist)
    return symmetry >= min_symmetry


def crop_face(frame, box, face_size=224, margin_ratio=0.10):
    """Cắt khung vuông quanh khuôn mặt (mở rộng thêm margin_ratio), resize về 224x224 hệ RGB (C, H, W)."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    half = int((max(x2 - x1, y2 - y1) * (1.0 + margin_ratio)) / 2)

    img_h, img_w = frame.shape[:2]
    nx1, ny1 = max(0, cx - half), max(0, cy - half)
    nx2, ny2 = min(img_w, cx + half), min(img_h, cy + half)
    if nx2 <= nx1 or ny2 <= ny1:
        return None

    # Dùng INTER_LANCZOS4 để giữ độ sắc nét khớp với quá trình tạo dữ liệu huấn luyện
    crop_bgr = cv2.resize(frame[ny1:ny2, nx1:nx2], (face_size, face_size), interpolation=cv2.INTER_LANCZOS4)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return np.transpose(crop_rgb, (2, 0, 1))


class OnnxFaceExtractor:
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


class BlazeFaceExtractor(OnnxFaceExtractor):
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
            self.roi_locator = OnnxFaceExtractor(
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


def _interpolate_box(frame_idx, key_indices, key_boxes):
    if frame_idx < key_indices[0] or frame_idx > key_indices[-1]:
        return None

    pos = bisect_right(key_indices, frame_idx) - 1
    if pos >= len(key_indices) - 1:
        return key_boxes[-1]

    f0, f1 = key_indices[pos], key_indices[pos + 1]
    b0, b1 = key_boxes[pos], key_boxes[pos + 1]
    if f1 == f0:
        return b0

    alpha = (frame_idx - f0) / (f1 - f0)
    return tuple(int(round(b0[i] + alpha * (b1[i] - b0[i]))) for i in range(4))


def render_annotated_video(video_path, track_boxes, track_probs, threshold, output_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = Path(output_path)
    raw_path = output_path.with_name(f"{output_path.stem}_raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    prepared_tracks = []
    for boxes, prob in zip(track_boxes, track_probs):
        key_indices = [item[0] for item in boxes]
        key_boxes = [item[1] for item in boxes]
        is_fake = prob >= threshold
        color = (0, 0, 255) if is_fake else (0, 255, 0)
        text = f"FAKE {prob:.1%}" if is_fake else f"REAL {1.0 - prob:.1%}"
        prepared_tracks.append((key_indices, key_boxes, color, text))

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            for key_indices, key_boxes, color, text in prepared_tracks:
                box = _interpolate_box(frame_idx, key_indices, key_boxes)
                if box is None:
                    continue

                x1, y1, x2, y2 = box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text_y = max(20, y1 - 8)
                cv2.putText(frame, text, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

            writer.write(frame)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_path),
                "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                "-loglevel", "error", str(output_path),
            ],
            check=True,
        )
        raw_path.unlink(missing_ok=True)
    else:
        raw_path.replace(output_path)

    return output_path