import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.io import ImageReadMode, decode_jpeg, encode_jpeg, read_image

class RandomDownscale:
    """Mô phỏng mặt ở xa bị phóng to: thu nhỏ ngẫu nhiên rồi resize lại về out_size."""

    def __init__(self, min_size=64, max_size=144, out_size=224):
        self.min_size = min_size
        self.max_size = max_size
        self.out_size = out_size

    def __call__(self, image):
        size = int(torch.randint(self.min_size, self.max_size + 1, (1,)).item())
        small = transforms.functional.resize(image, [size, size], antialias=True)
        return transforms.functional.resize(small, [self.out_size, self.out_size], antialias=True)


class RandomJPEGCompression:
    """Mô phỏng nén ảnh/video ngoài thực tế (mạng xã hội) ở mức chất lượng ngẫu nhiên [min_quality, max_quality]."""

    def __init__(self, min_quality=40, max_quality=95):
        self.min_quality = min_quality
        self.max_quality = max_quality

    def __call__(self, image):
        quality = int(torch.randint(self.min_quality, self.max_quality + 1, (1,)).item())
        # Đảm bảo tensor uint8 liên tục trong bộ nhớ (tránh lỗi stride âm sau bước lật ngang)
        jpeg_bytes = encode_jpeg(image.contiguous(), quality=quality)
        return decode_jpeg(jpeg_bytes, mode=ImageReadMode.RGB)


def create_transform(mean, std, is_train=False):
    # Chuẩn hóa ảnh uint8 [0, 255] -> float32 [0, 1] -> chuẩn ImageNet (dùng cho val/test/extract)
    base_steps = [
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean=mean, std=std),
    ]

    if not is_train:
        return transforms.Compose(base_steps)

    # Bộ augmentation áp dụng đồng đều cho cả Real & Fake: mở rộng cụm đặc trưng OOD mà không tạo shortcut học vẹt
    aug_steps = [
        transforms.RandomHorizontalFlip(p=0.5),
        # Đổi sáng/tương phản nhẹ mô phỏng môi trường đèn tối hoặc ngược sáng
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05)],
            p=0.5,
        ),
        
        # Xoay/dịch/zoom nhẹ giúp bền vững trước sai lệch nhỏ của khung cắt mặt
        transforms.RandomApply(
            [transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1))],
            p=0.4,
        ),
        
        # Thu nhỏ rồi phóng to lại mô phỏng mặt quay xa bị mờ
        transforms.RandomApply([RandomDownscale(min_size=64, max_size=144, out_size=224)], p=0.3),
        
        # Làm mờ nhẹ mô phỏng motion blur khi nhân vật di chuyển
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.25),

        # Nén JPEG ngẫu nhiên (40-95) giúp giảm học thuộc nhiễu nền FF++ khi ảnh Real lặp lại qua nhiều epoch
        transforms.RandomApply([RandomJPEGCompression(min_quality=40, max_quality=95)], p=0.4),
    ]

    # Che khuất ngẫu nhiên vùng nhỏ sau Normalize (value=0 tương ứng màu trung bình ImageNet) chống học thuộc cục bộ
    post_norm_steps = [
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0.0),
    ]
    
    return transforms.Compose(aug_steps + base_steps + post_norm_steps)
    
class FaceDataset(Dataset):
    def __init__(self, df, image_dir, transform):
        self.image_dir = image_dir
        self.paths = [
            f"{method}/{video_id}_frame_{frame_id:02d}.jpg"
            for method, video_id, frame_id in zip(df["method"], df["video_id"], df["frame_id"])
        ]
        self.labels = df["labels"].to_numpy(dtype=np.float32)
        self.transform = transform
        
    def __len__(self):
        return len(self.paths)
    
    def __getitem__(self, index):
        self.full_path = self.image_dir / str(self.paths[index])
        images = read_image(str(self.full_path), ImageReadMode.RGB)
        images = self.transform(images)
        labels = torch.tensor(self.labels[index], dtype=torch.float32)
        
        return images, labels

def create_loader(
    df, image_dir, transform, batch_size=64, num_workers=4, is_train=False, drop_last=False
):
    dataset = FaceDataset(df, image_dir, transform)
    loader_args = {
        "batch_size": batch_size, 
        "shuffle": is_train, 
        "drop_last":drop_last, 
        "num_workers":num_workers, 
        "pin_memory":False
    }
    
    if num_workers > 0:
        loader_args["num_workers"] = 4
        
    return DataLoader(dataset, **loader_args)