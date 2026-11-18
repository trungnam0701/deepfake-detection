import torch
import torch.nn as nn
import torch.nn.functional as F


class HaarDWT2d_GPU(nn.Module):
    """
    Lớp tính toán 2D Haar DWT trực tiếp bằng PyTorch Conv2D (tương thích GPU/VRAM).
    """
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        kernel = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer("kernel", kernel)

    def forward(self, x):
        if x.device != self.kernel.device:
            x = x.to(self.kernel.device)
        return F.conv2d(x, self.kernel, stride=2)


class DWT6ChannelPacker(nn.Module):
    """
    Module đóng gói 6 kênh đặc trưng kết hợp Per-band Normalization:
    Đầu vào: Tensor ảnh BGR (B, 3, 224, 224) trên GPU/CPU [0, 1]
    Đầu ra: Tensor đặc trưng 6 kênh (B, 6, 112, 112) đồng đều biên độ [0, 1]
    """
    def __init__(self):
        super().__init__()
        self.dwt = HaarDWT2d_GPU()

    def forward(self, img_bgr_tensor):
        # Tự động đồng bộ device với bộ lọc DWT
        target_device = self.dwt.kernel.device
        if img_bgr_tensor.device != target_device:
            img_bgr_tensor = img_bgr_tensor.to(target_device)
            
        b_ch = img_bgr_tensor[:, 0:1]
        g_ch = img_bgr_tensor[:, 1:2]
        r_ch = img_bgr_tensor[:, 2:3]
        
        # Chuyển đổi sang YCbCr trên GPU
        y = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
        cb = 0.564 * (b_ch - y) + 0.5
        cr = 0.713 * (r_ch - y) + 0.5
        
        # Phân rã 2D DWT trên kênh Y: (B, 4, H/2, W/2)
        dwt_y = self.dwt(y)
        ll = dwt_y[:, 0:1] / 2.0  # Chuẩn hóa LL về [0, 1]
        lh = dwt_y[:, 1:2]
        hl = dwt_y[:, 2:3]
        hh = dwt_y[:, 3:4]
        
        # Tính bản đồ năng lượng cao tần tổng hợp
        e_hf = torch.sqrt(lh**2 + hl**2 + hh**2 + 1e-8)
        
        # Per-band Normalization: Đưa biên độ của từng dải cao tần về thang [0, 1]
        lh_norm = torch.abs(lh) / (torch.amax(torch.abs(lh), dim=(-2, -1), keepdim=True) + 1e-6)
        hl_norm = torch.abs(hl) / (torch.amax(torch.abs(hl), dim=(-2, -1), keepdim=True) + 1e-6)
        hh_norm = torch.abs(hh) / (torch.amax(torch.abs(hh), dim=(-2, -1), keepdim=True) + 1e-6)
        e_hf_norm = e_hf / (torch.amax(e_hf, dim=(-2, -1), keepdim=True) + 1e-6)
        
        # Downsample kênh màu sắc để có cùng kích thước 112x112
        h_half, w_half = ll.shape[-2], ll.shape[-1]
        chroma = F.adaptive_avg_pool2d((cb + cr) / 2.0, (h_half, w_half))
        
        # Ghép thành tensor 6 kênh (B, 6, 112, 112)
        out = torch.cat([ll, lh_norm, hl_norm, hh_norm, e_hf_norm, chroma], dim=1)
        return out