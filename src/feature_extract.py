import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for extra_dir in (SRC_DIR, SCRIPTS_DIR):
    if str(extra_dir) not in sys.path:
        sys.path.insert(0, str(extra_dir))

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from main import MEAN, STD
from models.dataset import create_loader, create_transform
from video_features import compute_c23_c40_invariance_report

PARQUET_DIR = ROOT / "dataset/metadata"
C23_IMAGES_DIR = ROOT / "dataset/extract_face/c23"
C40_IMAGES_DIR = ROOT / "dataset/extract_face/c40"
MODELS_DIR = ROOT / "models"

DEFAULT_CHECKPOINT = ROOT / "checkpoints/convnext_nano_supcon_v5.pt"
DEFAULT_OUT_ROOT = ROOT / "feature_v5"
MAX_FRAMES = 32
FEAT_DIM = 640

CROSS_DATASETS = {
    "google_dfd": (ROOT / "dataset/google_dfd", "dfd_100_videos.csv"),
    "celeb_df_v2": (ROOT / "dataset/celeb_df_v2", "celeb_df_100_videos.csv"),
}

TRANSFORM = create_transform(MEAN, STD, is_train=False)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_parquet_data(parquet_path):
    return pd.read_parquet(parquet_path)


def load_backbone(checkpoint_path, device):
    model = timm.create_model("convnext_nano", pretrained=False, num_classes=1)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def summary_loader(train, val, test, images_dir, transform, batch_size=128):
    train_loader = create_loader(train, images_dir, transform, batch_size=batch_size, is_train=False, drop_last=False)
    val_loader = create_loader(val, images_dir, transform, batch_size=batch_size, is_train=False, drop_last=False)
    test_loader = create_loader(test, images_dir, transform, batch_size=batch_size, is_train=False, drop_last=False)
    return train_loader, val_loader, test_loader


@torch.inference_mode()
def feature_extracted(model, loader, device):
    model.eval()
    use_amp = device == "cuda"
    all_deep_features = []
    all_labels = []

    for images, labels in tqdm(loader, desc="Extracting 640-D", leave=False):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device, enabled=use_amp):
            feats = model.forward_features(images)
            pooled = model.forward_head(feats, pre_logits=True)
        norm_deep = F.normalize(pooled.float(), p=2, dim=1)

        all_deep_features.append(norm_deep.cpu().numpy())
        all_labels.append(labels.numpy())

    x_deep = np.concatenate(all_deep_features, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return x_deep, y


def save_features(save_dir, split_name, x_deep, y):
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{split_name}.npz"
    np.savez_compressed(save_path, features=x_deep, labels=y)
    size_mb = save_path.stat().st_size / (1024 * 1024)
    print(f"[✓] Đã lưu {save_path} | Deep: {x_deep.shape}, y: {y.shape} | {size_mb:.2f} MB")


@torch.inference_mode()
def extract_cross_datasets(model, out_cross_dir, track_stride=2, gpu_batch_size=128):
    """
    Trích xuất chuỗi đặc trưng cross-dataset đồng bộ với pipeline YuNet + Re-ID + Quality Gate trên Web.
    (Mặc định track_stride=2 để sát với stride=1 của scripts/web.py hơn so với stride=4 cũ.)
    """
    from face_extract.yunet_face import YuNetFaceExtractor

    face_extractor = YuNetFaceExtractor(
        yunet_onnx_path=MODELS_DIR / "face_detection_yunet.onnx",
        reid_onnx_path=MODELS_DIR / "mobilefacenet.onnx",
        face_size=224,
        max_frames=MAX_FRAMES,
        min_face_size=40,
        margin_ratio=0.30,
        frontal_only=True,
        min_symmetry=0.45,
        min_track_len=8,
        secondary_min_ratio=0.15,
        track_stride=track_stride,
        max_tracks=2,
    )
    out_cross_dir.mkdir(parents=True, exist_ok=True)
    use_amp = DEVICE == "cuda"

    for dataset_name, (dataset_dir, csv_name) in CROSS_DATASETS.items():
        if not dataset_dir.exists():
            print(f"[!] Bỏ qua {dataset_name}: không tìm thấy thư mục {dataset_dir}")
            continue

        meta_candidates = [
            dataset_dir / csv_name,
            PARQUET_DIR / csv_name,
            dataset_dir / f"{Path(csv_name).stem}.parquet",
            PARQUET_DIR / f"{dataset_name}.parquet",
        ]
        meta_path = next((p for p in meta_candidates if p.exists()), None)
        if meta_path is None:
            print(f"[!] Bỏ qua {dataset_name}: không tìm thấy file metadata {csv_name}")
            continue

        df = pd.read_parquet(meta_path) if meta_path.suffix == ".parquet" else pd.read_csv(meta_path)
        label_col = "label" if "label" in df.columns else "labels"
        mp4_map = {p.name: p for p in dataset_dir.rglob("*.mp4")}

        seq_list, mask_list, label_list, video_id_list, video_name_list = [], [], [], [], []
        valid_video_idx = 0
        skipped = 0

        for video_name, label in tqdm(
            list(zip(df["video_name"], df[label_col])),
            desc=f"Extract {dataset_name} (stride={track_stride})",
        ):
            direct_path = dataset_dir / str(video_name)
            video_path = direct_path if direct_path.exists() else mp4_map.get(Path(str(video_name)).name)
            if video_path is None or not Path(video_path).exists():
                skipped += 1
                continue

            tracks = face_extractor.extract_tracks(video_path)
            if not tracks and face_extractor.frontal_only:
                try:
                    face_extractor.frontal_only = False
                    tracks = face_extractor.extract_tracks(video_path)
                finally:
                    face_extractor.frontal_only = True

            tracks = [tr[:MAX_FRAMES] for tr in tracks if len(tr) > 0]
            if not tracks:
                skipped += 1
                continue

            for tr in tracks:
                tensor = TRANSFORM(torch.from_numpy(np.ascontiguousarray(tr)))
                feats_chunks = []
                for start in range(0, len(tensor), gpu_batch_size):
                    chunk = tensor[start : start + gpu_batch_size].to(DEVICE, non_blocking=True)
                    with torch.amp.autocast(DEVICE, enabled=use_amp):
                        pooled = model.forward_head(model.forward_features(chunk), pre_logits=True)
                    feats_chunks.append(F.normalize(pooled.float(), p=2, dim=1).cpu().numpy())

                track_feats = np.concatenate(feats_chunks, axis=0)
                count = len(track_feats)
                seq = np.zeros((MAX_FRAMES, FEAT_DIM), dtype=np.float32)
                mask = np.zeros(MAX_FRAMES, dtype=bool)
                seq[:count] = track_feats
                mask[:count] = True

                seq_list.append(seq)
                mask_list.append(mask)
                label_list.append(int(label))
                video_id_list.append(valid_video_idx)
                video_name_list.append(str(video_name))

            valid_video_idx += 1

        if not seq_list:
            print(f"[!] {dataset_name}: không trích xuất được video hợp lệ nào.")
            continue

        save_path = out_cross_dir / f"{dataset_name}.npz"
        np.savez_compressed(
            save_path,
            seqs=np.stack(seq_list, axis=0),
            masks=np.stack(mask_list, axis=0),
            labels=np.asarray(label_list, dtype=np.int32),
            video_ids=np.asarray(video_id_list, dtype=np.int32),
            video_names=np.asarray(video_name_list),
        )
        print(
            f"[✓] [{dataset_name}] Đã lưu {save_path} | Videos: {valid_video_idx} | "
            f"Tracks: {len(label_list)} | Skipped: {skipped}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Trích xuất đặc trưng 640-D từ backbone SupCon v5")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Đường dẫn file .pt của backbone")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT, help="Thư mục gốc lưu đặc trưng (mặc định: feature_v5)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size khi trích xuất ảnh FF++")
    parser.add_argument("--with-cross", action="store_true", help="Trích xuất luôn Google DFD & Celeb-DF v2 hiện có trong dataset/")
    parser.add_argument("--track-stride", type=int, default=2, help="Bước nhảy frame khi chạy YuNet trên video cross-dataset")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy checkpoint: {args.checkpoint}. Hãy chạy `uv run python src/SupConLearning/finetune.py` trước."
        )

    print(f"Device: {DEVICE} | Checkpoint: {args.checkpoint} | Out Dir: {args.out_dir}")
    train_df = load_parquet_data(PARQUET_DIR / "train_data.parquet")
    val_df = load_parquet_data(PARQUET_DIR / "val_data.parquet")
    test_df = load_parquet_data(PARQUET_DIR / "test_data.parquet")
    split_dfs = {"train": train_df, "val": val_df, "test": test_df}

    c23_loaders = summary_loader(train_df, val_df, test_df, C23_IMAGES_DIR, TRANSFORM, batch_size=args.batch_size)
    c40_loaders = summary_loader(train_df, val_df, test_df, C40_IMAGES_DIR, TRANSFORM, batch_size=args.batch_size)

    model = load_backbone(args.checkpoint, DEVICE)
    c23_out_dir = args.out_dir / "c23"
    c40_out_dir = args.out_dir / "c40"

    splits = ["train", "val", "test"]
    extracted_c23 = {}
    extracted_c40 = {}

    print("\n--- TRÍCH XUẤT FF++ C23 ---")
    for split_name, loader in zip(splits, c23_loaders):
        print(f"Đang trích xuất C23 {split_name}...")
        features, labels = feature_extracted(model, loader, DEVICE)
        save_features(c23_out_dir, split_name, features, labels)
        extracted_c23[split_name] = (features, labels)

    print("\n--- TRÍCH XUẤT FF++ C40 ---")
    for split_name, loader in zip(splits, c40_loaders):
        print(f"Đang trích xuất C40 {split_name}...")
        features, labels = feature_extracted(model, loader, DEVICE)
        save_features(c40_out_dir, split_name, features, labels)
        extracted_c40[split_name] = (features, labels)

    print("\n--- BÁO CÁO ĐỘ BẤT BIẾN NÉN C23 <-> C40 (640-D COSINE SIMILARITY) ---")
    for split_name in ("val", "test"):
        f23, y23 = extracted_c23[split_name]
        f40, _ = extracted_c40[split_name]
        rep = compute_c23_c40_invariance_report(f23, f40, y23, split_dfs[split_name], max_frames=MAX_FRAMES)
        print(
            f"[{split_name.upper():4s}] Frame Cos -> Real: {rep['frame_cos_real']:.4f}, Fake: {rep['frame_cos_fake']:.4f} | "
            f"Video Centroid Cos -> Real: {rep['video_cos_real']:.4f}, Fake: {rep['video_cos_fake']:.4f}"
        )

    if args.with_cross:
        print("\n--- TRÍCH XUẤT CROSS-DATASET (YUNET + RE-ID + QUALITY GATE) ---")
        extract_cross_datasets(
            model,
            out_cross_dir=args.out_dir / "cross_dataset",
            track_stride=args.track_stride,
            gpu_batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
