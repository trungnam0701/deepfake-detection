import torch
import torch.nn as nn
import torch.nn.functional as F

class BatchWaveletExtractor(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.in_channels = in_channels
        
        # 3 bộ lọc dải tần cao của Haar Wavelet: LH, HL, HH
        lh = torch.tensor([[0.5, -0.5], [0.5, -0.5]])
        hl = torch.tensor([[0.5, 0.5], [-0.5, -0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        
        filters = torch.stack([lh, hl, hh], dim=0) # Shape: (3, 2, 2)
        
        # Depthwise conv: mỗi kênh màu dùng 3 bộ lọc -> 9 filters tổng cộng
        weights = filters.repeat(in_channels, 1, 1).unsqueeze(1) # Shape: (9, 1, 2, 2)
        
        # Đăng ký weight cố định (không cập nhật gradient)
        self.register_buffer("weights", weights)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Tensor batch ảnh đầu vào (B, 3, H, W) trên GPU
        Output: Tensor đặc trưng (B, 36) trên GPU
        """
        B = x.shape[0]
        # 1. 2D-DWT qua Depthwise Conv: (B, 9, H/2, W/2)
        subbands = F.conv2d(x, self.weights, stride=2, groups=self.in_channels)
        
        # 2. Tính 4 moment thống kê song song trên GPU theo chiều không gian (H/2, W/2)
        mu = subbands.mean(dim=(-2, -1)) # (B, 9)
        std = subbands.std(dim=(-2, -1), unbiased=False) + 1e-7 # (B, 9)
        
        # Chuẩn hóa để tính Skewness và Kurtosis
        diff = (subbands - mu.unsqueeze(-1).unsqueeze(-1)) / std.unsqueeze(-1).unsqueeze(-1)
        skew = (diff ** 3).mean(dim=(-2, -1)) # (B, 9)
        kurt = (diff ** 4).mean(dim=(-2, -1)) - 3.0 # (B, 9) (Fisher kurtosis)
        
        # 3. Gom lại thành vector 36 chiều: (B, 9 subbands * 4 moments) = (B, 36)
        features = torch.stack([mu, std, skew, kurt], dim=-1).flatten(start_dim=1)
        return features