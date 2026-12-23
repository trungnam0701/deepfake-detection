import numpy as np


def build_video_sequences(features, frame_labels, meta_df, max_frames=32):
    """Gom đặc trưng cấp frame (N, 640) về chuỗi cố định cấp video (V, max_frames, 640) kèm mask hợp lệ."""
    groups = meta_df.groupby(["method", "video_id"], sort=False).indices
    num_videos = len(groups)
    feat_dim = features.shape[1]

    seqs = np.zeros((num_videos, max_frames, feat_dim), dtype=np.float32)
    masks = np.zeros((num_videos, max_frames), dtype=bool)
    labels = np.zeros(num_videos, dtype=np.int32)

    for i, idx in enumerate(groups.values()):
        count = min(len(idx), max_frames)
        seqs[i, :count] = features[idx[:count]]
        masks[i, :count] = True
        labels[i] = int(frame_labels[idx[0]])

    return seqs, masks, labels


def _l2_normalize_1d(vec, eps=1e-12):
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, eps)


def build_video_features(seqs, masks, mode="643d_robust", consensus_tau=0.25):
    """
    Tổng hợp đặc trưng cấp video từ chuỗi frame L2-normalized (V, T, 640):
      - "643d_robust" (mặc định cho v5):
          1. Tính trọng số đồng thuận softmax(cos(u_t, anchor) / tau) để giảm nhiễu từ vài frame bị vỡ khối C40.
          2. Chuẩn hóa L2 lại vector trung bình về đúng mặt cầu đơn vị (||mean_dir|| = 1.0), triệt tiêu lỗi
             co chuẩn ||mean_vec|| khi nhân vật di chuyển ngoài trời kết hợp nén nặng (như Google DFD _c40).
          3. Ghép 3 thống kê biến thiên ổn định theo khoảng cách cosine (mean_step, p75_step, dispersion) thay cho max(diffs) dễ nhảy vọt.
      - "640d_robust": chỉ lấy vector tâm đồng thuận chuẩn hóa L2 (640-D), hoàn toàn độc lập biến thiên thời gian.
      - "643d_legacy": giữ nguyên công thức v4 [mean_unnorm(640), mean(d), max(d), std(d)] để đối chiếu ablation.
    """
    if mode not in ("643d_robust", "640d_robust", "643d_legacy"):
        raise ValueError(f"Chế độ đặc trưng video không hợp lệ: {mode}")

    num_videos, _, feat_dim = seqs.shape
    out_dim = feat_dim if mode == "640d_robust" else feat_dim + 3
    feats = np.zeros((num_videos, out_dim), dtype=np.float32)

    for i in range(num_videos):
        valid = seqs[i][masks[i]]
        if len(valid) == 0:
            continue

        if mode == "643d_legacy":
            mean_vec = valid.mean(axis=0)
            if len(valid) > 1:
                diffs = np.linalg.norm(valid[1:] - valid[:-1], axis=1)
                diff_stats = np.array([diffs.mean(), diffs.max(), diffs.std()], dtype=np.float32)
            else:
                diff_stats = np.zeros(3, dtype=np.float32)
            feats[i] = np.concatenate([mean_vec, diff_stats])
            continue

        # 1. Tâm đồng thuận trên mặt cầu đơn vị (Consensus Hypersphere Centroid)
        anchor = _l2_normalize_1d(valid.mean(axis=0))
        sim_to_anchor = valid @ anchor  # (L,)
        scaled = (sim_to_anchor - sim_to_anchor.max()) / max(consensus_tau, 1e-4)
        weights = np.exp(scaled)
        weights = weights / max(float(weights.sum()), 1e-12)

        weighted_mean = (valid * weights[:, None]).sum(axis=0)
        norm_mean = _l2_normalize_1d(weighted_mean).astype(np.float32)

        if mode == "640d_robust":
            feats[i] = norm_mean
        else:
            # 2. Thống kê biến thiên kháng ngoại lai (dựa trên cosine distance bị chặn trong [0, 2])
            dispersion = float((1.0 - (valid @ norm_mean)).mean())
            if len(valid) > 1:
                step_cos_dist = 1.0 - np.sum(valid[1:] * valid[:-1], axis=1)
                step_mean = float(step_cos_dist.mean())
                step_p75 = float(np.percentile(step_cos_dist, 75))
            else:
                step_mean = 0.0
                step_p75 = 0.0
            temporal_stats = np.array([step_mean, step_p75, dispersion], dtype=np.float32)
            feats[i] = np.concatenate([norm_mean, temporal_stats])

    return feats


def compute_c23_c40_invariance_report(c23_feats, c40_feats, frame_labels, meta_df, max_frames=32):
    """Đo độ đồng nhất Cosine giữa C23 và C40 ở cả cấp độ từng frame và cấp độ tâm video 640-D."""
    frame_cos = np.sum(c23_feats * c40_feats, axis=1)
    real_mask = frame_labels == 0
    fake_mask = frame_labels == 1

    seq23, m23, vid_y = build_video_sequences(c23_feats, frame_labels, meta_df, max_frames=max_frames)
    seq40, m40, _ = build_video_sequences(c40_feats, frame_labels, meta_df, max_frames=max_frames)

    v23 = build_video_features(seq23, m23, mode="640d_robust")
    v40 = build_video_features(seq40, m40, mode="640d_robust")
    vid_cos = np.sum(v23 * v40, axis=1)

    return {
        "frame_cos_real": float(frame_cos[real_mask].mean()) if real_mask.any() else 0.0,
        "frame_cos_fake": float(frame_cos[fake_mask].mean()) if fake_mask.any() else 0.0,
        "video_cos_real": float(vid_cos[vid_y == 0].mean()) if (vid_y == 0).any() else 0.0,
        "video_cos_fake": float(vid_cos[vid_y == 1].mean()) if (vid_y == 1).any() else 0.0,
    }
