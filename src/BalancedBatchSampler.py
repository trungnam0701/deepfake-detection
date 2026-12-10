import numpy as np
from torch.utils.data import ConcatDataset, DataLoader, Sampler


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