import numpy as np
from torch.utils.data import ConcatDataset, DataLoader, Sampler


class BalancedBatchSampler(Sampler):
    def __init__(self, labels, batch_size=64):
        assert batch_size % 2 == 0
        self.half_batch = batch_size // 2
        self.real_indices = np.where(labels == 0)[0]
        self.fake_indices = np.where(labels == 1)[0]
        self.num_batches = len(self.real_indices) // self.half_batch

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        real_perm = np.random.permutation(self.real_indices)
        fake_perm = np.random.permutation(self.fake_indices)

        for i in range(self.num_batches):
            start = i * self.half_batch
            end = start + self.half_batch
            batch = np.concatenate([real_perm[start:end], fake_perm[start:end]])
            np.random.shuffle(batch)
            yield batch.tolist()