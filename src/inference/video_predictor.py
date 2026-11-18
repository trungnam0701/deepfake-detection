import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.models.wavelet_layers import DWT6ChannelPacker
from src.models.wavelet_net import WaveletContrastiveNet


class WaveletVideoPredictor:
    """In-memory video inference pipeline: Video -> Sample Frames -> YOLO Crop -> DWT -> Classifier."""

    def __init__(
        self,
        ckpt_path,
        yolo_path,
        device=None,
        num_frames=10,
        min_face_size=80,
        margin_ratio=0.10,
        conf_thresh=0.5,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_frames = num_frames
        self.min_face_size = min_face_size
        self.margin_ratio = margin_ratio
        self.conf_thresh = conf_thresh

        self.yolo = YOLO(str(yolo_path))
        self.packer = DWT6ChannelPacker().to(self.device).eval()
        self.model = WaveletContrastiveNet(in_channels=6, proj_dim=128, pretrained=False).to(self.device)
        state = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def _sample_frames(self, video_path):
        """Sample evenly-spaced BGR frames in memory without writing to disk."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []

        frames = []
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                while len(frames) < self.num_frames:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(frame)
                return frames

            target_indices = {
                int((i + 0.5) * total_frames / self.num_frames)
                for i in range(self.num_frames)
            }
            idx = 0
            while idx < total_frames and len(frames) < len(target_indices):
                if idx in target_indices:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(frame)
                elif not cap.grab():
                    break
                idx += 1
        finally:
            cap.release()
        return frames

    def _crop_largest_faces(self, frames):
        """Detect and crop the largest valid face (>= min_face_size) per frame."""
        if not frames:
            return []

        results = self.yolo(frames, conf=self.conf_thresh, verbose=False)
        faces = []
        for res in results:
            if len(res.boxes) == 0:
                continue

            best_box = None
            max_area = 0
            for box in res.boxes.xyxy:
                x1, y1, x2, y2 = map(int, box)
                w, h = x2 - x1, y2 - y1
                if w < self.min_face_size or h < self.min_face_size:
                    continue
                if w * h > max_area:
                    max_area = w * h
                    best_box = (x1, y1, x2, y2)

            if best_box is None:
                continue

            x1, y1, x2, y2 = best_box
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            half = int((max(x2 - x1, y2 - y1) * (1.0 + self.margin_ratio)) / 2)
            img_h, img_w = res.orig_img.shape[:2]

            nx1, ny1 = max(0, cx - half), max(0, cy - half)
            nx2, ny2 = min(img_w, cx + half), min(img_h, cy + half)
            if nx2 <= nx1 or ny2 <= ny1:
                continue

            crop = cv2.resize(res.orig_img[ny1:ny2, nx1:nx2], (224, 224), interpolation=cv2.INTER_AREA)
            faces.append(crop)
        return faces

    @torch.no_grad()
    def predict_video(self, video_path):
        """Return mean fake probability [0.0, 1.0] for a video, or None if no valid face found."""
        frames = self._sample_frames(video_path)
        faces = self._crop_largest_faces(frames)
        if not faces:
            return None

        batch_bgr = np.stack(faces, axis=0)
        tensor_bgr = torch.from_numpy(batch_bgr).permute(0, 3, 1, 2).float() / 255.0
        tensor_bgr = tensor_bgr.to(self.device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
            dwt_feats = self.packer(tensor_bgr)
            logits = self.model(dwt_feats).squeeze(1)
            probs = torch.sigmoid(logits).float().cpu().numpy()

        return float(probs.mean())

