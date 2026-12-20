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
    """Resize giữ nguyên tỷ lệ và đệm viền xám về size x size cho đầu vào"""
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


def _compute_face_crop_bounds(img_w, img_h, box, margin_ratio=0.3):
    """
    Tính tọa độ vùng cắt vuông quanh khuôn mặt khớp phân phối khung cắt tập train FF++:
    với detector khung chữ nhật dọc (YuNet/YOLO, box_h > 1.12 * box_w), lấy cạnh trung bình (w + h) / 2
    và hạ nhẹ tâm xuống 4% để tránh lấy thừa vùng tường/cửa sổ sáng phía sau và phía trên trán.
    """
    x1, y1, x2, y2 = box
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    cx = (x1 + x2) // 2

    if box_h > 1.12 * box_w:
        cy = int(round((y1 + y2) * 0.5 + 0.04 * box_h))
        base_side = 0.5 * (box_w + box_h)
    else:
        cy = (y1 + y2) // 2
        base_side = float(max(box_w, box_h))

    half = int(round((base_side * (1.0 + margin_ratio)) * 0.5))
    nx1, ny1 = max(0, cx - half), max(0, cy - half)
    nx2, ny2 = min(img_w, cx + half), min(img_h, cy + half)
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return nx1, ny1, nx2, ny2


def crop_face(frame, box, face_size=224, margin_ratio=0.3):
    """Cắt khung vuông quanh khuôn mặt (mở rộng thêm margin_ratio), resize về 224x224 hệ RGB (C, H, W)."""
    img_h, img_w = frame.shape[:2]
    bounds = _compute_face_crop_bounds(img_w, img_h, box, margin_ratio=margin_ratio)
    if bounds is None:
        return None

    nx1, ny1, nx2, ny2 = bounds
    crop_bgr = cv2.resize(frame[ny1:ny2, nx1:nx2], (face_size, face_size), interpolation=cv2.INTER_LANCZOS4)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return np.transpose(crop_rgb, (2, 0, 1))


def evaluate_face_quality(frame, box, margin_ratio=0.3, eval_size=224):
    """
    Đo nhanh độ nét (Laplacian variance) và độ phơi sáng trên vùng trung tâm khuôn mặt
    cùng tỷ lệ chói sáng toàn khung crop để lọc bỏ frame mờ hoặc cháy sáng trước khi phân loại.
    """
    img_h, img_w = frame.shape[:2]
    bounds = _compute_face_crop_bounds(img_w, img_h, box, margin_ratio=margin_ratio)
    if bounds is None:
        return None

    nx1, ny1, nx2, ny2 = bounds
    gray_roi = cv2.cvtColor(frame[ny1:ny2, nx1:nx2], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray_roi, (eval_size, eval_size), interpolation=cv2.INTER_AREA)

    q1 = eval_size // 4
    q3 = eval_size - q1
    inner = gray[q1:q3, q1:q3]

    sharpness = float(cv2.Laplacian(inner, cv2.CV_64F).var())
    face_luma = float(inner.mean())
    face_hi_ratio = float((inner >= 232).mean())
    face_lo_ratio = float((inner <= 18).mean())
    crop_hi_ratio = float((gray >= 238).mean())

    return {
        "sharpness": sharpness,
        "face_luma": face_luma,
        "face_hi_ratio": face_hi_ratio,
        "face_lo_ratio": face_lo_ratio,
        "crop_hi_ratio": crop_hi_ratio,
    }


def select_quality_track_frames(history, qualities, max_count=32):
    """
    Chọn tối đa max_count frame theo đúng thứ tự thời gian sau khi qua 2 tầng lọc:
      1. Blur Gate: loại các frame mờ nhòe đầu/cuối hoặc rung lắc (thấp hơn ngưỡng tuyệt đối & tương đối của track),
         nhưng tự hạ ngưỡng an toàn cho video nén nặng đồng đều (c40).
      2. Exposure Gate: loại các frame cháy sáng vùng da/hậu cảnh hoặc tối gắt, đồng thời cắt đỉnh chói sáng
         khi nhân vật đi ngang nguồn sáng mạnh để tránh nhảy vọt sai phân đặc trưng giữa các frame.
    """
    total = len(history)
    if total == 0:
        return []
    if qualities is None or len(qualities) != total:
        if total <= max_count:
            return list(history)
        positions = [int((i + 0.5) * total / max_count) for i in range(max_count)]
        return [history[pos] for pos in positions]

    min_keep = min(total, max(8, max_count // 2))
    sharps = np.array([q["sharpness"] for q in qualities], dtype=np.float32)
    lumas = np.array([q["face_luma"] for q in qualities], dtype=np.float32)
    face_his = np.array([q["face_hi_ratio"] for q in qualities], dtype=np.float32)
    face_los = np.array([q["face_lo_ratio"] for q in qualities], dtype=np.float32)
    crop_his = np.array([q["crop_hi_ratio"] for q in qualities], dtype=np.float32)

    # 1. Blur Gate: thích nghi theo phân vị 75% độ nét của chính nhân vật đó
    ref_sharp = float(np.percentile(sharps, 75))
    sharp_thresh = max(25.0, 0.32 * ref_sharp) if ref_sharp >= 35.0 else max(9.0, 0.45 * ref_sharp)
    blur_mask = sharps >= sharp_thresh
    if int(blur_mask.sum()) < min_keep:
        keep_n = max(min_keep, min(total, max_count))
        top_sharp_idx = np.argsort(sharps)[::-1][:keep_n]
        blur_mask = np.zeros(total, dtype=bool)
        blur_mask[top_sharp_idx] = True

    # 2. Exposure Gate: lọc cháy sáng vùng mặt/nền và tối sập vùng mặt
    exp_mask = (
        (lumas >= 42.0)
        & (lumas <= 178.0)
        & (face_his <= 0.030)
        & (face_los <= 0.35)
        & ~((lumas > 148.0) & (crop_his > 0.16))
    )
    valid_mask = blur_mask & exp_mask

    if int(valid_mask.sum()) >= min_keep:
        valid_lumas = lumas[valid_mask]
        luma_span = float(np.percentile(valid_lumas, 90) - np.percentile(valid_lumas, 10))
        # Chỉ cắt đỉnh chói sáng khi video thực sự có dao động ngược sáng/đèn cửa sổ mạnh (> 148)
        if float(valid_lumas.max()) > 148.0 and luma_span > 24.0:
            base_luma = float(np.percentile(valid_lumas, 35))
            anti_glare = valid_mask & (lumas <= min(148.0, base_luma + 20.0))
            if int(anti_glare.sum()) >= min_keep:
                valid_mask = anti_glare
    else:
        # Fallback khi toàn bộ video đều quá sáng hoặc quá tối: ưu tiên giữ các frame ít bão hòa nhất trong nhóm đủ nét
        target_luma = float(np.clip(np.percentile(lumas[blur_mask], 35), 90.0, 142.0))
        penalty = (
            np.abs(lumas - target_luma)
            + 450.0 * face_his
            + 220.0 * crop_his
            + 300.0 * face_los
        )
        penalty[~blur_mask] = 1e9
        keep_n = min(int(blur_mask.sum()), max(min_keep, max_count))
        best_idx = np.argsort(penalty)[:keep_n]
        valid_mask = np.zeros(total, dtype=bool)
        valid_mask[best_idx] = True

    cand_indices = np.where(valid_mask)[0]  # Bảo toàn thứ tự thời gian tăng dần
    if len(cand_indices) <= max_count:
        return [history[int(i)] for i in cand_indices]

    # 3. Chia thành max_count khoảng thời gian và chọn frame có chất lượng tổng hợp tốt nhất trong mỗi khoảng
    median_luma = float(np.median(lumas[cand_indices]))
    quality_scores = (
        np.log1p(sharps)
        - 0.025 * np.abs(lumas - median_luma)
        - 8.0 * face_his
        - 4.0 * crop_his
    )
    selected = []
    for bin_indices in np.array_split(cand_indices, max_count):
        best_pos = int(bin_indices[int(np.argmax(quality_scores[bin_indices]))])
        selected.append(history[best_pos])
    return selected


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
    """Vẽ trực tiếp bounding box đã làm mượt và nhãn REAL/FAKE lên video kết quả."""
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
    for boxes, prob in zip(track_boxes, track_probs):
        box_map = _build_dense_box_lookup(boxes)
        is_fake = prob >= threshold
        color = (0, 0, 255) if is_fake else (0, 255, 0)
        text = "FAKE" if is_fake else "REAL"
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
