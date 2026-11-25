import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.io import read_image, ImageReadMode

def create_transform(mean, std):
    return transforms.Compose([
        transforms.ConvertImageDtype(torch.float32), 
        transforms.Normalize(mean=mean, std=std)
    ])
    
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