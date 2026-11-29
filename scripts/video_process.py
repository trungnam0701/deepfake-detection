import cv2
import shutil
import subprocess
import numpy as np

from bisect import bisect_right
from pathlib import Path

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





