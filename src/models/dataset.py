import torch
import torch.nn.functional as F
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
    """Mô phỏng nén ảnh/video ở mức chất lượng ngẫu nhiên [min_quality, max_quality]."""

    def __init__(self, min_quality=40, max_quality=95):
        self.min_quality = min_quality
        self.max_quality = max_quality

    def __call__(self, image):
        quality = int(torch.randint(self.min_quality, self.max_quality + 1, (1,)).item())
        jpeg_bytes = encode_jpeg(image.contiguous(), quality=quality)
        return decode_jpeg(jpeg_bytes, mode=ImageReadMode.RGB)


class RandomChromaSubsampling:
    """
    Mô phỏng giảm mẫu màu YUV420p (4:2:0) đặc trưng của chuẩn nén video H.264/H.265 (ffmpeg -pix_fmt yuv420p):
    giữ nguyên kênh độ sáng Y nhưng giảm phân giải kênh màu Cb/Cr đi 2x-4x để mô hình không phụ thuộc nhiễu màu tần số cao.
    """

    def __init__(self, subsampling_factors=(2, 4)):
        self.subsampling_factors = subsampling_factors

    def __call__(self, image):
        _, h, w = image.shape
        factor_idx = int(torch.randint(0, len(self.subsampling_factors), (1,)).item())
        factor = self.subsampling_factors[factor_idx]
        low_h, low_w = max(8, h // factor), max(8, w // factor)

        rgb = image.to(torch.float32)
        r, g, b = rgb[0], rgb[1], rgb[2]

        # Chuyển đổi RGB -> YCbCr (ITU-R BT.601)
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

        chroma = torch.stack([cb, cr], dim=0).unsqueeze(0)
        chroma_low = F.interpolate(chroma, size=(low_h, low_w), mode="area")
        chroma_up = F.interpolate(chroma_low, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)

        cb_sub = chroma_up[0] - 128.0
        cr_sub = chroma_up[1] - 128.0

        r_out = y + 1.402 * cr_sub
        g_out = y - 0.344136 * cb_sub - 0.714136 * cr_sub
        b_out = y + 1.772 * cb_sub

        out = torch.stack([r_out, g_out, b_out], dim=0).clamp_(0.0, 255.0).round_()
        return out.to(torch.uint8)


class RandomH264BlockSimulation:
    """
    Mô phỏng chuỗi suy giảm chất lượng của video nén nặng H.264 (CRF 35-42) và nén chồng (double compression):
      1. Giảm mẫu sắc độ YUV 4:2:0.
      2. Hạ phân giải không gian rồi phóng lại (mất chi tiết biên khuôn mặt khi video bị hạ bitrate/độ phân giải).
      3. Lượng tử hóa DCT mạnh qua JPEG chất lượng thấp [min_quality, max_quality].
      4. Lọc làm mượt nhẹ mô phỏng bộ lọc khử khối (in-loop deblocking filter) của bộ giải mã H.264.
    """

    def __init__(self, min_size=52, max_size=136, out_size=224, min_quality=18, max_quality=52):
        self.chroma_sub = RandomChromaSubsampling(subsampling_factors=(2, 4))
        self.downscale = RandomDownscale(min_size=min_size, max_size=max_size, out_size=out_size)
        self.jpeg = RandomJPEGCompression(min_quality=min_quality, max_quality=max_quality)
        self.deblock_blur = transforms.GaussianBlur(kernel_size=3, sigma=(0.35, 1.25))

    def __call__(self, image):
        out = self.chroma_sub(image)
        if torch.rand(1).item() < 0.75:
            out = self.downscale(out)
        out = self.jpeg(out)
        if torch.rand(1).item() < 0.55:
            out = self.deblock_blur(out)
        return out


def create_transform(mean, std, is_train=False):
    """Chuẩn hóa ảnh uint8 [0, 255] -> float32 [0, 1] -> chuẩn ImageNet (dùng cho val/test/extract)."""
    if is_train:
        raise ValueError("Nhánh huấn luyện đơn đã loại bỏ; hãy dùng create_paired_transforms cho SupCon v5.")
    return transforms.Compose([
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean=mean, std=std),
    ])


def create_paired_transforms(mean, std, is_train=False):
    """
    Tạo cặp transform cho huấn luyện SupCon v5 bất biến theo mức nén:
      - Nhánh C23 (clean/moderate anchor): biến đổi màu & hình học vừa phải để giữ cấu trúc chuẩn.
      - Nhánh C40 (heavy/double-compressed view): đặt chồng mô phỏng H.264 CRF 35-42 lên ảnh C40 thật (xác suất 70%)
        để dạy mô hình kháng hiện tượng nén chồng khi video ngoài (Google DFD, Celeb-DF) bị nén lại bằng ffmpeg.
    """
    base_steps = [
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean=mean, std=std),
    ]
    if not is_train:
        eval_tf = transforms.Compose(base_steps)
        return eval_tf, eval_tf

    c23_aug = [
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.16, hue=0.03)],
            p=0.45,
        ),
        transforms.RandomApply(
            [transforms.RandomAffine(degrees=8, translate=(0.04, 0.04), scale=(0.92, 1.08))],
            p=0.35,
        ),
        transforms.RandomApply([RandomJPEGCompression(min_quality=55, max_quality=95)], p=0.25),
    ]
    c23_post = [
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0.0),
    ]

    c40_aug = [
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.22, hue=0.04)],
            p=0.50,
        ),
        transforms.RandomApply(
            [transforms.RandomAffine(degrees=8, translate=(0.04, 0.04), scale=(0.90, 1.10))],
            p=0.35,
        ),
        transforms.RandomApply(
            [RandomH264BlockSimulation(min_size=52, max_size=136, out_size=224, min_quality=18, max_quality=52)],
            p=0.70,
        ),
    ]
    c40_post = [
        transforms.RandomErasing(p=0.20, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0.0),
    ]

    return (
        transforms.Compose(c23_aug + base_steps + c23_post),
        transforms.Compose(c40_aug + base_steps + c40_post),
    )


class FaceDataset(Dataset):
    def __init__(self, df, image_dir, transform):
        self.image_dir = image_dir
        self.paths = [
            f"{method}/{video_id}_frame_{frame_id:02d}.jpg"
            for method, video_id, frame_id in zip(df["method"], df["video_id"], df["frame_id"])
        ]
        self.labels = df["labels"].to_numpy(dtype="float32")
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        full_path = self.image_dir / str(self.paths[index])
        images = read_image(str(full_path), ImageReadMode.RGB)
        images = self.transform(images)
        labels = torch.tensor(self.labels[index], dtype=torch.float32)
        return images, labels


class PairedFaceDataset(Dataset):
    """Dataset trả về đúng cặp 1-1 (ảnh C23, ảnh C40 hoặc C23 nén lại) của cùng một frame khuôn mặt kèm nhãn."""

    def __init__(
        self,
        df,
        c23_dir,
        c40_dir,
        c23_transform,
        c40_transform,
        sync_flip=True,
        c23_recompress_prob=0.0,
    ):
        self.c23_dir = c23_dir
        self.c40_dir = c40_dir
        self.paths = [
            f"{method}/{video_id}_frame_{frame_id:02d}.jpg"
            for method, video_id, frame_id in zip(df["method"], df["video_id"], df["frame_id"])
        ]
        self.labels = df["labels"].to_numpy(dtype="float32")
        self.c23_transform = c23_transform
        self.c40_transform = c40_transform
        self.sync_flip = sync_flip
        self.c23_recompress_prob = float(c23_recompress_prob)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        rel_path = str(self.paths[index])
        img_c23 = read_image(str(self.c23_dir / rel_path), ImageReadMode.RGB)
        if self.c23_recompress_prob > 0.0 and torch.rand(1).item() < self.c23_recompress_prob:
            img_c40 = img_c23.clone()
        else:
            img_c40 = read_image(str(self.c40_dir / rel_path), ImageReadMode.RGB)

        if self.sync_flip and torch.rand(1).item() < 0.5:
            img_c23 = transforms.functional.hflip(img_c23)
            img_c40 = transforms.functional.hflip(img_c40)

        view_c23 = self.c23_transform(img_c23)
        view_c40 = self.c40_transform(img_c40)
        label = torch.tensor(self.labels[index], dtype=torch.float32)
        return view_c23, view_c40, label


def create_loader(df, image_dir, transform, batch_size=64, num_workers=4, is_train=False, drop_last=False):
    dataset = FaceDataset(df, image_dir, transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        drop_last=drop_last,
        num_workers=4 if num_workers > 0 else 0,
        pin_memory=False,
    )


def create_paired_val_loader(df, c23_dir, c40_dir, mean, std, batch_size=64, num_workers=4, drop_last=False):
    """Tạo DataLoader cặp (C23, C40) không augmentation để đo độ khớp Cosine 640-D và Val AUC trên tập Validation."""
    eval_c23_tf, eval_c40_tf = create_paired_transforms(mean, std, is_train=False)
    dataset = PairedFaceDataset(
        df,
        c23_dir=c23_dir,
        c40_dir=c40_dir,
        c23_transform=eval_c23_tf,
        c40_transform=eval_c40_tf,
        sync_flip=False,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=drop_last,
        num_workers=4 if num_workers > 0 else 0,
        pin_memory=False,
    )
