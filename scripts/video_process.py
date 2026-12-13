import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def sample_video_frames(video_path, max_frames=32, return_indices=False):
    """Lấy tối đa max_frames khung hình cách đều nhau từ video trực tiếp trên RAM."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return ([], []) if return_indices else []

    frames = []
    indices = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                indices.append(len(frames))
                frames.append(frame)
            return (frames, indices) if return_indices else frames

        target_count = min(max_frames, total_frames)
        target_indices = {int((i + 0.5) * total_frames / target_count) for i in range(target_count)}

        index = 0
        while index < total_frames and len(frames) < len(target_indices):
            if index in target_indices:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
                indices.append(index)
            elif not cap.grab():
                break
            index += 1
    finally:
        cap.release()

    return (frames, indices) if return_indices else frames


def iter_video_frames(video_path, stride=1):
    """Đọc tuần tự từng khung hình theo bước nhảy stride để chạy tracking mượt mà không tốn RAM."""
    step = max(1, int(stride))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return

    frame_idx = 0
    try:
        while True:
            if frame_idx % step == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame_idx, frame
            else:
                if not cap.grab():
                    break
            frame_idx += 1
    finally:
        cap.release()


def read_frames_at_indices(video_path, target_indices):
    """Chỉ giải mã đúng các frame nằm trong tập chỉ số cần cắt ảnh khuôn mặt cho bộ phân loại."""
    wanted = set(target_indices)
    if not wanted:
        return {}

    max_target = max(wanted)
    decoded = {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return decoded

    frame_idx = 0
    try:
        while frame_idx <= max_target and len(decoded) < len(wanted):
            if frame_idx in wanted:
                ok, frame = cap.read()
                if not ok:
                    break
                decoded[frame_idx] = frame
            else:
                if not cap.grab():
                    break
            frame_idx += 1
    finally:
        cap.release()

    return decoded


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

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return tensor, scale, pad_x, pad_y


def compute_face_symmetry(eye1_x, eye2_x, nose_x, box_width, min_eye_ratio=0.18):
    """
    Tính tỷ lệ đối xứng mắt - mũi (Yaw proxy): min(d_L, d_R) / max(d_L, d_R).
    Trả về 0.0 nếu mũi nằm ngoài khoảng giữa 2 mắt hoặc khoảng cách 2 mắt quá hẹp.
    """
    if box_width <= 0:
        return 0.0

    left_eye = min(eye1_x, eye2_x)
    right_eye = max(eye1_x, eye2_x)
    eye_dist = right_eye - left_eye

    if not (left_eye < nose_x < right_eye):
        return 0.0
    if (eye_dist / box_width) < min_eye_ratio:
        return 0.0

    left_dist = nose_x - left_eye
    right_dist = right_eye - nose_x
    return float(min(left_dist, right_dist) / max(left_dist, right_dist, 1e-6))


def is_frontal_face(eye1_x, eye2_x, nose_x, box_width, min_eye_ratio=0.18, min_symmetry=0.45):
    """Kiểm tra khuôn mặt chính diện qua Frontality Gate (mặc định min_symmetry >= 0.45)."""
    symmetry = compute_face_symmetry(eye1_x, eye2_x, nose_x, box_width, min_eye_ratio=min_eye_ratio)
    return symmetry >= min_symmetry


def filter_top_frontal_faces(
    candidates,
    img_w,
    img_h,
    min_face_size=32,
    frontal_only=True,
    min_symmetry=0.45,
    max_faces=2,
    min_area_ratio=0.0012,
):
    """
    Bước 2 (Frontality Gate & Top-2 Filter):
      1. Loại ngay khuôn mặt quay nghiêng sâu (symmetry < 0.45) và mặt quá nhỏ ở hậu cảnh.
      2. Chấm điểm ưu tiên diện tích lớn + vị trí gần trung tâm + độ tin cậy cao, giữ tối đa max_faces.
    """
    if not candidates or img_w <= 0 or img_h <= 0:
        return []

    frame_area = float(img_w * img_h)
    half_w, half_h = img_w * 0.5, img_h * 0.5
    scored = []

    for item in candidates:
        x1, y1, x2, y2 = item["box"]
        box_w = x2 - x1
        box_h = y2 - y1
        if box_w < min_face_size or box_h < min_face_size:
            continue

        area_ratio = (box_w * box_h) / frame_area
        if area_ratio < min_area_ratio:
            continue

        landmarks = item.get("landmarks")
        symmetry = 0.5
        if landmarks is not None and len(landmarks) >= 3:
            symmetry = compute_face_symmetry(landmarks[0][0], landmarks[1][0], landmarks[2][0], box_w)
            if frontal_only and symmetry < min_symmetry:
                continue

        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        norm_dist = np.hypot((cx - half_w) / max(half_w, 1.0), (cy - half_h) / max(half_h, 1.0))
        center_weight = max(0.35, 1.0 - 0.30 * float(norm_dist))
        conf = float(item.get("score", 1.0))
        priority = area_ratio * conf * center_weight

        enriched = dict(item)
        enriched["symmetry"] = symmetry
        scored.append((priority, enriched))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    if max_faces is not None and max_faces > 0:
        scored = scored[:max_faces]
    return [pair[1] for pair in scored]


def crop_face(frame, box, face_size=224, margin_ratio=0.3):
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

    crop_bgr = cv2.resize(frame[ny1:ny2, nx1:nx2], (face_size, face_size), interpolation=cv2.INTER_LANCZOS4)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return np.transpose(crop_rgb, (2, 0, 1))


def _build_dense_box_lookup(boxes, max_stride_gap=2):
    """
    Tạo bảng tra cứu trực tiếp {frame_idx: box} từ chuỗi tọa độ đã làm mượt bằng EMA.
    Chỉ lấp khoảng trống nhỏ khi chạy stride > 1 (<= max_stride_gap); tuyệt đối không nối qua
    khoảng bị che khuất (Lost Buffer) để tránh vẽ đè box lên vật cản.
    """
    box_map = {}
    if not boxes:
        return box_map

    for idx, (frame_idx, box) in enumerate(boxes):
        box_map[frame_idx] = box
        if idx + 1 < len(boxes):
            next_idx, next_box = boxes[idx + 1]
            gap = next_idx - frame_idx
            if 1 < gap <= max_stride_gap:
                for mid_idx in range(frame_idx + 1, next_idx):
                    alpha = (mid_idx - frame_idx) / gap
                    box_map[mid_idx] = tuple(
                        int(round(box[i] + alpha * (next_box[i] - box[i]))) for i in range(4)
                    )
    return box_map


def render_annotated_video(video_path, track_boxes, track_probs, threshold, output_path, progress_callback=None):
    """Vẽ trực tiếp bounding box đã làm mượt và xác suất REAL/FAKE của từng ID lên video kết quả."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = Path(output_path)
    raw_path = output_path.with_name(f"{output_path.stem}_raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    prepared_tracks = []
    for track_num, (boxes, prob) in enumerate(zip(track_boxes, track_probs), start=1):
        box_map = _build_dense_box_lookup(boxes)
        is_fake = prob >= threshold
        color = (0, 0, 255) if is_fake else (0, 255, 0)
        status = f"FAKE {prob:.1%}" if is_fake else f"REAL {1.0 - prob:.1%}"
        text = f"ID {track_num}: {status}"
        prepared_tracks.append((box_map, color, text))

    frame_idx = 0
    report_step = max(1, total_frames // 25) if total_frames > 0 else 30
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            for box_map, color, text in prepared_tracks:
                box = box_map.get(frame_idx)
                if box is None:
                    continue

                x1, y1, x2, y2 = box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text_y = max(20, y1 - 8)
                cv2.putText(frame, text, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

            writer.write(frame)
            frame_idx += 1

            if progress_callback is not None and total_frames > 0 and (frame_idx % report_step == 0 or frame_idx == total_frames):
                progress_callback(0.90 * min(1.0, frame_idx / total_frames))
    finally:
        cap.release()
        writer.release()

    if shutil.which("ffmpeg"):
        if progress_callback is not None:
            progress_callback(0.92)
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(raw_path),
                    "-vcodec", "libx264", "-preset", "ultrafast", "-crf", "28",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    "-loglevel", "error", str(output_path),
                ],
                stdin=subprocess.DEVNULL,
                timeout=120,
                check=True,
            )
        finally:
            raw_path.unlink(missing_ok=True)
    else:
        raw_path.replace(output_path)

    if progress_callback is not None:
        progress_callback(1.0)

    return output_path
