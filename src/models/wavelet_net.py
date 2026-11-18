import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class WaveletContrastiveNet(nn.Module):
    """
    Kiến trúc mạng Deepfake Wavelet Kháng nén (Compression-Invariant Wavelet Net).
    Gồm 3 khối thành phần chính:
      1. Wavelet Backbone/Encoder f(.): ResNet-50 với Conv1 tùy biến nhận 6 kênh DWT (warm-start pretrained).
      2. Projection Head g(.): 2-layer MLP (2048 -> 2048 -> 128) với L2-normalization theo chuẩn DeepfakeUCL.
      3. Classifier Head: Mạng phân loại nhị phân (2048 -> 256 -> 1) dự đoán Real / Fake.
    """
    def __init__(self, in_channels=6, proj_dim=128, pretrained=True):
        super().__init__()
        # Nạp backbone ResNet-50 với trọng số ImageNet
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        
        # 1. Tùy biến lớp Conv1 để nhận đa kênh Wavelet (mặc định 6 kênh) thay vì 3 kênh RGB
        orig_conv1 = resnet.conv1
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=orig_conv1.out_channels,
            kernel_size=orig_conv1.kernel_size,
            stride=orig_conv1.stride,
            padding=orig_conv1.padding,
            bias=False
        )
        
        # Warm-start transfer: sao chép và điều chỉnh tỉ lệ trọng số từ ImageNet (bảo toàn phương sai)
        if pretrained:
            with torch.no_grad():
                w_orig = orig_conv1.weight
                repeat_factor = (in_channels + 2) // 3
                w_new = w_orig.repeat(1, repeat_factor, 1, 1)[:, :in_channels, :, :]
                w_new = w_new * (3.0 / in_channels)
                self.conv1.weight.copy_(w_new)
                
        # Các tầng trích xuất đặc trưng của ResNet-50
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        
        feat_dim = resnet.fc.in_features # 2048
        
        # 2. Đầu chiếu đối lập (Projection Head g(.)): 2-layer MLP
        self.projection_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, proj_dim)
        )
        
        # 3. Bộ phân loại xuôi dòng (Classifier Head)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, 1)
        )

    def extract_features(self, x):
        """Trích xuất vector biểu diễn h in R^2048."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        h = torch.flatten(x, 1)
        return h

    def forward_projection(self, h):
        """Ánh xạ h sang không gian tiềm ẩn z in R^128 và chuẩn hóa L2."""
        z = self.projection_head(h)
        z = F.normalize(z, p=2, dim=-1)
        return z

    def forward(self, x_raw, x_comp=None):
        """
        Forward linh hoạt:
        - Chế độ Suy luận (Inference): x_comp is None -> chỉ chạy qua Classifier, bỏ qua Projection Head.
        - Chế độ Huấn luyện (Training): truyền cả x_raw và x_comp -> trả về dict đầy đủ (h, z, logits).
        """
        h_raw = self.extract_features(x_raw)
        logits_raw = self.classifier(h_raw)
        
        if x_comp is None:
            return logits_raw
            
        h_comp = self.extract_features(x_comp)
        logits_comp = self.classifier(h_comp)
        
        z_raw = self.forward_projection(h_raw)
        z_comp = self.forward_projection(h_comp)
        
        return {
            "h_raw": h_raw,
            "h_comp": h_comp,
            "z_raw": z_raw,
            "z_comp": z_comp,
            "logits_raw": logits_raw,
            "logits_comp": logits_comp
        }