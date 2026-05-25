import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import numpy as np
import cv2
import logging
from sklearn.model_selection import train_test_split
from .image_preprocessor import get_train_transforms, get_val_transforms

logger = logging.getLogger(__name__)


class ImageDataset(Dataset):
    """
    PyTorch Dataset for face images.
    Loads from data/processed/faces/ or data/raw/images/

    Label: 0 = Real, 1 = Fake
    """

    def __init__(self, file_paths: list, labels: list, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        label = self.labels[idx]

        # Load image
        img = cv2.imread(str(img_path))
        if img is None:
            # Return black image if file is corrupted
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img_pil = Image.fromarray(img)

        if self.transform:
            img_tensor = self.transform(img_pil)
        else:
            img_tensor = torch.tensor(
                np.array(img_pil).transpose(2, 0, 1),
                dtype=torch.float32
            ) / 255.0

        return img_tensor, torch.tensor(label, dtype=torch.long)


class SpectrogramDataset(Dataset):
    """
    PyTorch Dataset for mel spectrograms.
    Loads .npy files from data/processed/spectrograms/

    Label: 0 = Real, 1 = Fake
    """

    def __init__(self, file_paths: list, labels: list, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        spec_path = self.file_paths[idx]
        label = self.labels[idx]

        spec = np.load(str(spec_path))  # shape: (n_mels, time)

        # Stack to 3 channels for CNN
        spec_3ch = np.stack([spec, spec, spec], axis=0)
        spec_tensor = torch.tensor(spec_3ch, dtype=torch.float32)

        return spec_tensor, torch.tensor(label, dtype=torch.long)


def build_image_dataloaders(config: dict, use_processed=True):
    """
    Build train/val/test DataLoaders for image data.

    Args:
        config: loaded config.yaml dict
        use_processed: if True, use data/processed/faces/
                       if False, use data/raw/images/ directly

    Returns:
        dict with 'train', 'val', 'test' DataLoaders
    """
    if use_processed:
        base_dir = Path(config['data']['processed_dir']) / 'faces'
    else:
        base_dir = Path(config['data']['raw_image_dir'])

    # Collect all file paths and labels
    all_paths = []
    all_labels = []

    for label_name, label_idx in [('real', 0), ('fake', 1)]:
        label_dir = base_dir / label_name
        if not label_dir.exists():
            logger.warning(f"Directory not found: {label_dir}")
            continue
        files = list(label_dir.glob('*.jpg')) + \
                list(label_dir.glob('*.jpeg')) + \
                list(label_dir.glob('*.png'))
        all_paths.extend(files)
        all_labels.extend([label_idx] * len(files))

    if len(all_paths) == 0:
        raise ValueError("No images found! Run preprocessing first.")

    logger.info(f"Total images: {len(all_paths)}")
    logger.info(f"Real: {all_labels.count(0)}  Fake: {all_labels.count(1)}")

    # Split into train/val/test
    train_split = config['training']['train_split']
    val_split = config['training']['val_split']

    X_train, X_temp, y_train, y_temp = train_test_split(
        all_paths, all_labels,
        test_size=(1 - train_split),
        random_state=42,
        stratify=all_labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp
    )

    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # Create datasets
    train_dataset = ImageDataset(X_train, y_train, get_train_transforms())
    val_dataset   = ImageDataset(X_val,   y_val,   get_val_transforms())
    test_dataset  = ImageDataset(X_test,  y_test,  get_val_transforms())

    batch_size = config['training']['batch_size']

    loaders = {
        'train': DataLoader(
            train_dataset, batch_size=batch_size,
            shuffle=True, num_workers=0, pin_memory=True
        ),
        'val': DataLoader(
            val_dataset, batch_size=batch_size,
            shuffle=False, num_workers=0, pin_memory=True
        ),
        'test': DataLoader(
            test_dataset, batch_size=batch_size,
            shuffle=False, num_workers=0, pin_memory=True
        ),
    }


    return loaders
class VideoFrameDataset(Dataset):
    """
    PyTorch Dataset for video frame sequences.
    Loads pre-extracted frames from data/processed/frames/

    Each sample = 16 frames from one video as a tensor sequence.
    Label: 0 = Real, 1 = Fake

    If no videos are available, generates synthetic data for testing.
    """

    def __init__(self, video_dirs: list, labels: list,
                 num_frames: int = 16, transform=None):
        self.video_dirs = video_dirs
        self.labels = labels
        self.num_frames = num_frames
        self.transform = transform or get_val_transforms()

    def __len__(self):
        return len(self.video_dirs)

    def __getitem__(self, idx):
        video_dir = Path(self.video_dirs[idx])
        label = self.labels[idx]

        # Get all frames in this video directory
        frame_files = sorted(video_dir.glob("*.jpg"))

        if len(frame_files) == 0:
            # Return synthetic data if no frames found
            frames = torch.zeros(self.num_frames, 3, 224, 224)
            return frames, torch.tensor(label, dtype=torch.long)

        # Sample exactly num_frames uniformly
        indices = torch.linspace(
            0, len(frame_files) - 1, self.num_frames
        ).long()
        selected = [frame_files[i] for i in indices]

        frames = []
        for fp in selected:
            img = cv2.imread(str(fp))
            if img is None:
                img = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img)
            frame_tensor = self.transform(img_pil)
            frames.append(frame_tensor)

        # Stack frames: (num_frames, 3, 224, 224)
        frames_tensor = torch.stack(frames, dim=0)
        return frames_tensor, torch.tensor(label, dtype=torch.long)


def build_video_dataloaders(config: dict):
    """
    Build DataLoaders for video data.
    Uses processed frames from data/processed/frames/
    Falls back to synthetic data if no videos available.
    """
    frames_dir = Path(config['data']['processed_dir']) / 'frames'
    batch_size = max(1, config['training']['batch_size'] // 4)

    all_dirs = []
    all_labels = []

    for label_name, label_idx in [('real', 0), ('fake', 1)]:
        label_dir = frames_dir / label_name
        if label_dir.exists():
            video_subdirs = [d for d in label_dir.iterdir() if d.is_dir()]
            all_dirs.extend(video_subdirs)
            all_labels.extend([label_idx] * len(video_subdirs))

    if len(all_dirs) == 0:
        logger.warning("No video data found — using synthetic data for testing")
        # Create synthetic dataset for pipeline testing
        return _build_synthetic_video_loaders(config, batch_size)

    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        all_dirs, all_labels, test_size=0.2,
        random_state=42, stratify=all_labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5,
        random_state=42, stratify=y_temp
    )

    loaders = {
        'train': DataLoader(
            VideoFrameDataset(X_train, y_train,
                            config['data']['frames_per_video'],
                            get_train_transforms()),
            batch_size=batch_size, shuffle=True, num_workers=0
        ),
        'val': DataLoader(
            VideoFrameDataset(X_val, y_val,
                            config['data']['frames_per_video'],
                            get_val_transforms()),
            batch_size=batch_size, shuffle=False, num_workers=0
        ),
        'test': DataLoader(
            VideoFrameDataset(X_test, y_test,
                            config['data']['frames_per_video'],
                            get_val_transforms()),
            batch_size=batch_size, shuffle=False, num_workers=0
        ),
    }
    logger.info(f"Video loaders: Train={len(X_train)} Val={len(X_val)} Test={len(X_test)}")
    return loaders


def _build_synthetic_video_loaders(config: dict, batch_size: int):
    """Synthetic video data for pipeline testing without real videos."""
    import torch
    from torch.utils.data import TensorDataset

    n_samples = 200
    num_frames = config['data']['frames_per_video']

    X = torch.randn(n_samples, num_frames, 3, 224, 224)
    y = torch.randint(0, 2, (n_samples,))

    dataset = TensorDataset(X, y)
    train_size = int(0.8 * n_samples)
    val_size = (n_samples - train_size) // 2
    test_size = n_samples - train_size - val_size

    train_ds, val_ds, test_ds = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )

    return {
        'train': DataLoader(train_ds, batch_size=batch_size,
                           shuffle=True, num_workers=0),
        'val':   DataLoader(val_ds,   batch_size=batch_size,
                           shuffle=False, num_workers=0),
        'test':  DataLoader(test_ds,  batch_size=batch_size,
                           shuffle=False, num_workers=0),
    }


if __name__ == "__main__":
    import yaml
    logging.basicConfig(level=logging.INFO)

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Test with raw images (no preprocessing needed)
    print("Building dataloaders from raw images...")
    loaders = build_image_dataloaders(config, use_processed=False)

    # Test one batch
    batch_imgs, batch_labels = next(iter(loaders['train']))
    print(f"Batch image shape : {batch_imgs.shape}")
    print(f"Batch label shape : {batch_labels.shape}")
    print(f"Label distribution: {batch_labels.sum().item()} fake / "
          f"{(batch_labels==0).sum().item()} real in this batch")
    print(f"Pixel value range : [{batch_imgs.min():.3f}, {batch_imgs.max():.3f}]")
    print("Dataset builder test PASSED!")