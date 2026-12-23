import numpy as np
from torch.utils.data import Sampler


class BalancedBatchSampler(Sampler):
    """
    Chia batch theo tỷ lệ cố định Real:Fake (mặc định real_ratio=0.25 -> 1 Real : 3 Fake,
    ví dụ 32 Real / 96 Fake trong batch 128) để vừa đủ cặp positive cho SupCon,
    vừa giảm tần suất lặp lại ảnh Real và duyệt được nhiều ảnh Fake hơn mỗi epoch.
    """

    def __init__(self, labels, batch_size=128, real_ratio=0.25):
        self.num_real = int(round(batch_size * real_ratio))
        self.num_fake = batch_size - self.num_real
        assert self.num_real >= 2 and self.num_fake >= 2, "Mỗi lớp trong batch cần tối thiểu 2 mẫu để tạo cặp positive."

        self.real_indices = np.where(labels == 0)[0]
        self.fake_indices = np.where(labels == 1)[0]

        # Giới hạn số batch theo lớp hết mẫu trước (với FF++ 1:5 thì đi qua đúng 1 lần tập Real và 60% tập Fake mỗi epoch)
        self.num_batches = min(
            len(self.real_indices) // self.num_real,
            len(self.fake_indices) // self.num_fake,
        )

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        real_perm = np.random.permutation(self.real_indices)
        fake_perm = np.random.permutation(self.fake_indices)

        for i in range(self.num_batches):
            r_start = i * self.num_real
            f_start = i * self.num_fake
            batch = np.concatenate([
                real_perm[r_start : r_start + self.num_real],
                fake_perm[f_start : f_start + self.num_fake],
            ])
            np.random.shuffle(batch)
            yield batch.tolist()


class VideoAwareBalancedBatchSampler(Sampler):
    """
    Sampler cân bằng lớp nhận biết cấp độ video dành cho SupCon v5 (Paired C23+C40):
      1. Mỗi batch gồm batch_size cặp (mặc định 64 cặp = 128 ảnh khi đi qua 2 nhánh C23 & C40),
         giữ tỷ lệ 1 Real : 3 Fake (16 cặp Real + 48 cặp Fake).
      2. Chia theo từng vòng (frames_per_video vòng/epoch): trong mỗi vòng, mỗi video chỉ góp đúng 1 frame ngẫu nhiên.
         Nhờ đó KHÔNG BAO GIỜ có 2 frame của cùng một video/bối cảnh xuất hiện chung 1 batch, chặn hoàn toàn
         shortcut học thuộc danh tính & phông nền FF++ khiến mô hình overfit sớm ở Epoch 2.
    """

    def __init__(self, df, batch_size=64, real_ratio=0.25, frames_per_video=8):
        self.num_real = int(round(batch_size * real_ratio))
        self.num_fake = batch_size - self.num_real
        self.frames_per_video = max(1, int(frames_per_video))
        assert self.num_real >= 2 and self.num_fake >= 2, "Mỗi lớp trong batch cần tối thiểu 2 cặp mẫu."

        real_df = df[df["labels"] == 0]
        fake_df = df[df["labels"] == 1]

        self.real_videos = [
            np.asarray(idx, dtype=np.int64)
            for idx in real_df.groupby(["method", "video_id"], sort=False).indices.values()
        ]
        self.fake_videos = [
            np.asarray(idx, dtype=np.int64)
            for idx in fake_df.groupby(["method", "video_id"], sort=False).indices.values()
        ]

        # Chuyển chỉ số tương đối trong real_df/fake_df về chỉ số dòng gốc của df
        real_row_pos = np.flatnonzero(df["labels"].to_numpy() == 0)
        fake_row_pos = np.flatnonzero(df["labels"].to_numpy() == 1)
        self.real_videos = [real_row_pos[g] for g in self.real_videos]
        self.fake_videos = [fake_row_pos[g] for g in self.fake_videos]

        self.batches_per_round = min(
            len(self.real_videos) // self.num_real,
            len(self.fake_videos) // self.num_fake,
        )
        assert self.batches_per_round >= 1, "Số lượng video không đủ tạo 1 batch không trùng video."
        self.num_batches = self.frames_per_video * self.batches_per_round

    def __len__(self):
        return self.num_batches

    @staticmethod
    def _sample_video_rounds(video_groups, num_rounds):
        """Chọn trước num_rounds frame ngẫu nhiên cho từng video (ưu tiên không lặp lại nếu video đủ frame)."""
        picks = np.empty((len(video_groups), num_rounds), dtype=np.int64)
        for vid_idx, frames in enumerate(video_groups):
            replace = len(frames) < num_rounds
            picks[vid_idx] = np.random.choice(frames, size=num_rounds, replace=replace)
        return picks

    def __iter__(self):
        real_picks = self._sample_video_rounds(self.real_videos, self.frames_per_video)
        fake_picks = self._sample_video_rounds(self.fake_videos, self.frames_per_video)

        num_real_vids = len(self.real_videos)
        num_fake_vids = len(self.fake_videos)

        for r in range(self.frames_per_video):
            real_vid_order = np.random.permutation(num_real_vids)
            fake_vid_order = np.random.permutation(num_fake_vids)

            for b in range(self.batches_per_round):
                r_vids = real_vid_order[b * self.num_real : (b + 1) * self.num_real]
                f_vids = fake_vid_order[b * self.num_fake : (b + 1) * self.num_fake]

                batch = np.concatenate([real_picks[r_vids, r], fake_picks[f_vids, r]])
                np.random.shuffle(batch)
                yield batch.tolist()
