import cv2
import numpy as np
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment

# Mẫu 5 điểm mốc chuẩn ArcFace (2 mắt, chóp mũi, 2 khóe miệng) trên khung 112x112
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

LARGE_COST = 1e6


def compute_box_iou(box_a, box_b):
    """Tính độ chồng lấn IoU giữa 2 bounding box định dạng (x1, y1, x2, y2)."""
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return float(inter_area / max(area_a + area_b - inter_area, 1e-6))


class MobileFaceNetReID:
    """Bộ trích xuất vector đặc trưng khuôn mặt 512-D bằng MobileFaceNet ONNX để khóa danh tính (Re-ID)."""

    def __init__(self, onnx_path, providers=None):
        if providers is None:
            available = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )

        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def _align_face(frame, box, landmarks):
        """Căn chỉnh khuôn mặt về 112x112 theo 5 điểm mốc; fallback sang cắt trực tiếp nếu biến đổi suy biến."""
        if landmarks is not None and len(landmarks) == 5:
            src_pts = np.asarray(landmarks, dtype=np.float32)
            matrix, _ = cv2.estimateAffinePartial2D(src_pts, ARCFACE_TEMPLATE, method=cv2.LMEDS)
            if matrix is not None:
                return cv2.warpAffine(frame, matrix, (112, 112), borderValue=0)

        img_h, img_w = frame.shape[:2]
        x1 = max(0, int(box[0]))
        y1 = max(0, int(box[1]))
        x2 = min(img_w, int(box[2]))
        y2 = min(img_h, int(box[3]))
        if x2 <= x1 or y2 <= y1:
            return None
        return cv2.resize(frame[y1:y2, x1:x2], (112, 112), interpolation=cv2.INTER_LINEAR)

    def extract(self, frame, box, landmarks=None):
        """Trả về vector đặc trưng L2-normalized (512-D) cho một khuôn mặt."""
        aligned = self._align_face(frame, box, landmarks)
        if aligned is None:
            return None

        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32)
        tensor = ((rgb - 127.5) / 127.5)[None, ...]
        embedding = self.session.run(None, {self.input_name: tensor})[0][0]
        norm = float(np.linalg.norm(embedding))
        if norm <= 1e-8:
            return None
        return (embedding / norm).astype(np.float32)


class KalmanBoxFilter:
    """Bộ lọc Kalman vận tốc không đổi 8 chiều [cx, cy, w, h, vx, vy, vw, vh] dự đoán quỹ đạo box."""

    def __init__(self, box):
        cx, cy, w, h = self._to_center(box)
        self.state = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.cov = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0]).astype(np.float32)
        self.measure_matrix = np.eye(4, 8, dtype=np.float32)
        self.measure_noise = np.diag([4.0, 4.0, 4.0, 4.0]).astype(np.float32)

    @staticmethod
    def _to_center(box):
        x1, y1, x2, y2 = box
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        return float(x1) + 0.5 * w, float(y1) + 0.5 * h, w, h

    def current_box(self):
        cx, cy, w, h = self.state[:4]
        w = max(1.0, float(w))
        h = max(1.0, float(h))
        return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

    def predict(self, step=1.0):
        """Dự đoán vị trí bounding box ở frame tiếp theo dựa trên vận tốc ước lượng."""
        transition = np.eye(8, dtype=np.float32)
        for i in range(4):
            transition[i, i + 4] = float(step)

        scale = max(float(self.state[2]), float(self.state[3]), 32.0) * 0.02
        process_noise = np.diag(
            [scale, scale, scale, scale, scale * 2.0, scale * 2.0, scale * 0.5, scale * 0.5]
        ).astype(np.float32)

        self.state = transition @ self.state
        self.cov = transition @ self.cov @ transition.T + process_noise
        return self.current_box()

    def update(self, box):
        """Cập nhật trạng thái Kalman bằng tọa độ box mới phát hiện."""
        measurement = np.array(self._to_center(box), dtype=np.float32)
        proj_cov = self.measure_matrix @ self.cov @ self.measure_matrix.T + self.measure_noise
        kalman_gain = self.cov @ self.measure_matrix.T @ np.linalg.inv(proj_cov)
        residual = measurement - (self.measure_matrix @ self.state)

        self.state = self.state + kalman_gain @ residual
        identity = np.eye(8, dtype=np.float32)
        self.cov = (identity - kalman_gain @ self.measure_matrix) @ self.cov

    def reset(self, box):
        """Khởi tạo lại vị trí/vận tốc khi khôi phục track sau thời gian bị che khuất dài."""
        cx, cy, w, h = self._to_center(box)
        self.state = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


class EmaBoxSmoother:
    """Bộ lọc thông thấp EMA làm mượt 4 tọa độ [x1, y1, x2, y2] để chống rung viền khi crop và vẽ."""

    def __init__(self, box, alpha=0.65):
        self.alpha = float(alpha)
        self.value = np.array(box, dtype=np.float32)

    def update(self, box, reset=False):
        target = np.array(box, dtype=np.float32)
        if reset:
            self.value = target
        else:
            self.value = self.alpha * target + (1.0 - self.alpha) * self.value
        return tuple(int(round(v)) for v in self.value)


class TrackState:
    """Lưu trữ trạng thái của 1 nhân vật: quỹ đạo Kalman, vector Re-ID, bộ làm mượt EMA và lịch sử frame."""

    def __init__(self, track_id, frame_idx, box, embedding, ema_alpha=0.65):
        self.track_id = track_id
        self.kalman = KalmanBoxFilter(box)
        self.smoother = EmaBoxSmoother(box, alpha=ema_alpha)
        self.predicted_box = tuple(float(v) for v in box)

        self.anchor_embedding = embedding
        self.embedding = embedding
        self.last_reid_frame = frame_idx

        self.last_seen_frame = frame_idx
        self.lost_frames = 0
        self.history = [(frame_idx, tuple(int(round(v)) for v in box))]

    def cosine_distance(self, candidate_embedding):
        """Tính khoảng cách Cosine nhỏ nhất so với cả vector gốc lúc tạo ID và vector cập nhật gần nhất."""
        if candidate_embedding is None or self.embedding is None:
            return None
        sim_recent = float(np.dot(self.embedding, candidate_embedding))
        sim_anchor = float(np.dot(self.anchor_embedding, candidate_embedding))
        best_sim = max(sim_recent, sim_anchor)
        return max(0.0, 1.0 - best_sim)

    def update_embedding(self, new_embedding, frame_idx):
        """Cập nhật nhẹ vector Re-ID bằng EMA để thích nghi góc mặt nhưng không trôi khỏi danh tính gốc."""
        if new_embedding is None:
            return
        if self.embedding is None:
            self.anchor_embedding = new_embedding
            self.embedding = new_embedding
        else:
            blended = 0.80 * self.embedding + 0.20 * new_embedding
            norm = float(np.linalg.norm(blended))
            if norm > 1e-8:
                self.embedding = (blended / norm).astype(np.float32)
        self.last_reid_frame = frame_idx


class FaceReIDTracker:
    """
    Bộ theo dõi khuôn mặt chống nhảy ID kết hợp:
      - Bước 3: Kalman Filter + MobileFaceNet Re-ID (chạy thưa) + Hungarian Matching.
      - Bước 4: Lost Buffer (đóng băng track khi bị che khuất 30-45 frames) + EMA Box Smoothing.
    """

    def __init__(
        self,
        reid_extractor=None,
        iou_weight=0.45,
        max_cosine_dist=0.52,
        min_active_iou=0.10,
        reid_interval=12,
        max_lost_frames=40,
        ema_alpha=0.65,
    ):
        self.reid = reid_extractor
        self.iou_weight = float(iou_weight)
        self.max_cosine_dist = float(max_cosine_dist)
        self.min_active_iou = float(min_active_iou)
        self.reid_interval = int(reid_interval)
        self.max_lost_frames = int(max_lost_frames)
        self.ema_alpha = float(ema_alpha)

        self.tracks = []
        self.finished_tracks = []
        self.next_id = 1
        self.prev_frame_idx = None

    def _needs_reid_for_matching(self, detections):
        """Chỉ chạy Re-ID khi có nguy cơ nhảy ID (nhiều người, khôi phục từ Lost Buffer, hoặc IoU thấp)."""
        if self.reid is None or not detections or not self.tracks:
            return False
        if len(detections) > 1 or len(self.tracks) > 1:
            return True
        track = self.tracks[0]
        if track.lost_frames > 0:
            return True
        return compute_box_iou(track.predicted_box, detections[0]["box"]) < 0.55

    def step(self, frame_idx, frame, detections):
        """
        Cập nhật danh sách track tại frame_idx.
        Mỗi phần tử trong detections là dict: {"box": (x1,y1,x2,y2), "landmarks": (5,2), "symmetry": float}.
        """
        frame_step = 1 if self.prev_frame_idx is None else max(1, frame_idx - self.prev_frame_idx)
        self.prev_frame_idx = frame_idx

        # 1. Dự đoán vị trí mới bằng Kalman cho các track đang hoạt động; đóng băng box của track trong Lost Buffer
        still_alive = []
        for track in self.tracks:
            if track.lost_frames == 0:
                track.predicted_box = track.kalman.predict(step=frame_step)
            track.lost_frames += frame_step
            if track.lost_frames <= self.max_lost_frames:
                still_alive.append(track)
            else:
                self.finished_tracks.append(track)
        self.tracks = still_alive

        if not detections:
            return

        # 2. Trích xuất Re-ID thưa: chỉ tính ngay khi có nhiều người / che khuất / nguy cơ nhảy ID
        det_embeddings = [None] * len(detections)
        if self._needs_reid_for_matching(detections):
            for idx, det in enumerate(detections):
                det_embeddings[idx] = self.reid.extract(frame, det["box"], det.get("landmarks"))

        # 3. Lập ma trận chi phí kết hợp IoU + Cosine Distance và giải bằng Hungarian Matching
        matched_tracks = set()
        matched_dets = set()

        if self.tracks:
            cost_matrix = np.full((len(self.tracks), len(detections)), LARGE_COST, dtype=np.float32)
            for t_idx, track in enumerate(self.tracks):
                was_occluded = track.lost_frames > frame_step
                iou_map = compute_box_iou

                for d_idx, det in enumerate(detections):
                    iou = iou_map(track.predicted_box, det["box"])
                    cos_dist = track.cosine_distance(det_embeddings[d_idx])

                    # Cấm ghép cặp nếu khoảng cách Cosine vượt ngưỡng (khác người) dù 2 box chồng lấn nhau
                    if cos_dist is not None and cos_dist > self.max_cosine_dist:
                        continue

                    if was_occluded:
                        # Khôi phục từ Lost Buffer: bắt buộc khớp danh tính Re-ID (hoặc IoU cao nếu không có model Re-ID)
                        if cos_dist is not None:
                            cost_matrix[t_idx, d_idx] = (
                                0.20 * (1.0 - iou) + 0.80 * cos_dist
                            )
                        elif iou >= 0.30:
                            cost_matrix[t_idx, d_idx] = 1.0 - iou
                    else:
                        # Track đang bám liên tục: kết hợp Cost = lambda * (1 - IoU) + (1 - lambda) * CosineDistance
                        if iou < self.min_active_iou and (cos_dist is None or cos_dist > 0.38):
                            continue
                        if cos_dist is not None:
                            cost_matrix[t_idx, d_idx] = (
                                self.iou_weight * (1.0 - iou) + (1.0 - self.iou_weight) * cos_dist
                            )
                        else:
                            cost_matrix[t_idx, d_idx] = 1.0 - iou

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for t_idx, d_idx in zip(row_ind, col_ind):
                if cost_matrix[t_idx, d_idx] >= LARGE_COST * 0.5:
                    continue

                track = self.tracks[t_idx]
                det = detections[d_idx]
                recovered = track.lost_frames > frame_step * 2

                if recovered:
                    track.kalman.reset(det["box"])
                else:
                    track.kalman.update(det["box"])
                track.predicted_box = track.kalman.current_box()

                # Làm mượt tọa độ box bằng EMA; nếu vừa khôi phục sau che khuất thì neo lại ngay vào mặt mới
                smooth_box = track.smoother.update(det["box"], reset=recovered)
                track.history.append((frame_idx, smooth_box))
                track.last_seen_frame = frame_idx
                track.lost_frames = 0

                # Cập nhật định kỳ vector Re-ID mỗi 10-15 frame khi khuôn mặt đủ chính diện
                need_periodic_refresh = (
                    self.reid is not None
                    and (frame_idx - track.last_reid_frame) >= self.reid_interval
                    and det.get("symmetry", 0.0) >= 0.58
                )
                if det_embeddings[d_idx] is not None and det.get("symmetry", 0.0) >= 0.58:
                    track.update_embedding(det_embeddings[d_idx], frame_idx)
                elif need_periodic_refresh:
                    refreshed = self.reid.extract(frame, det["box"], det.get("landmarks"))
                    dist = track.cosine_distance(refreshed)
                    if dist is None or dist <= self.max_cosine_dist:
                        track.update_embedding(refreshed, frame_idx)

                matched_tracks.add(t_idx)
                matched_dets.add(d_idx)

        # 4. Cấp ID mới cho các khuôn mặt chưa khớp với bất kỳ track nào (trích xuất Re-ID 1 lần lúc khởi tạo)
        for d_idx, det in enumerate(detections):
            if d_idx in matched_dets:
                continue

            init_emb = det_embeddings[d_idx]
            if init_emb is None and self.reid is not None:
                init_emb = self.reid.extract(frame, det["box"], det.get("landmarks"))

            # Kiểm tra lần cuối với các track trong Lost Buffer hoặc đã tạm ngưng để không tạo trùng ID cho cùng 1 người
            restored_track = None
            restored_from_finished = False
            if init_emb is not None:
                best_dist = self.max_cosine_dist
                for t_idx, track in enumerate(self.tracks):
                    if t_idx in matched_tracks:
                        continue
                    dist = track.cosine_distance(init_emb)
                    if dist is not None and dist <= best_dist:
                        best_dist = dist
                        restored_track = (t_idx, track)

                if restored_track is None:
                    best_dormant_dist = min(0.45, self.max_cosine_dist)
                    for f_idx, track in enumerate(self.finished_tracks):
                        dist = track.cosine_distance(init_emb)
                        if dist is not None and dist <= best_dormant_dist:
                            best_dormant_dist = dist
                            restored_track = (f_idx, track)
                            restored_from_finished = True

            if restored_track is not None:
                idx_found, track = restored_track
                if restored_from_finished:
                    self.finished_tracks.pop(idx_found)
                    self.tracks.append(track)
                    matched_tracks.add(len(self.tracks) - 1)
                else:
                    matched_tracks.add(idx_found)

                track.kalman.reset(det["box"])
                track.predicted_box = track.kalman.current_box()
                smooth_box = track.smoother.update(det["box"], reset=True)
                track.history.append((frame_idx, smooth_box))
                track.last_seen_frame = frame_idx
                track.lost_frames = 0
                if det.get("symmetry", 0.0) >= 0.58:
                    track.update_embedding(init_emb, frame_idx)
                continue

            new_track = TrackState(
                track_id=self.next_id,
                frame_idx=frame_idx,
                box=det["box"],
                embedding=init_emb,
                ema_alpha=self.ema_alpha,
            )
            self.next_id += 1
            self.tracks.append(new_track)

    def collect_tracks(self, min_track_len=3):
        """Gom toàn bộ các track hợp lệ (đang hoạt động + đã kết thúc) và sắp xếp theo độ dài giảm dần."""
        all_tracks = self.finished_tracks + self.tracks
        valid = [t for t in all_tracks if len(t.history) >= min_track_len]
        valid.sort(key=lambda t: len(t.history), reverse=True)
        return valid
