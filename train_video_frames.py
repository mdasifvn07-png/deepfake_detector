import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from tqdm import tqdm
import logging
import time
import json
import sys

sys.path.insert(0, ".")
Path("logs").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/video_training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


if __name__ == "__main__":
    from src.image_model.robust_model import build_robust_model
    from src.preprocessing.dataset_builder import (
        ImageDataset, build_image_dataloaders
    )
    from src.preprocessing.image_preprocessor import (
        get_train_transforms, get_val_transforms
    )
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    logger.info("=" * 55)
    logger.info("  VIDEO FRAME MODEL TRAINING")
    logger.info("  Dataset: FaceForensics face images")
    logger.info("=" * 55)

    raw_dir = Path(config['data']['raw_video_dir'])
    all_paths = []
    all_labels = []

    for label_name, label_idx in [('real', 0), ('fake', 1)]:
        label_dir = raw_dir / label_name
        if label_dir.exists():
            files = (list(label_dir.glob('*.jpg')) +
                     list(label_dir.glob('*.png')))
            all_paths.extend(files)
            all_labels.extend([label_idx] * len(files))

    if len(all_paths) == 0:
        logger.error("No video frames found in data/raw/video/real or fake")
        exit()

    logger.info(f"Total frames: {len(all_paths)}")
    logger.info(f"Real: {all_labels.count(0)}  Fake: {all_labels.count(1)}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        all_paths, all_labels, test_size=0.2,
        random_state=42, stratify=all_labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5,
        random_state=42, stratify=y_temp
    )
    logger.info(f"Train: {len(X_train)} Val: {len(X_val)} Test: {len(X_test)}")

    batch_size = config['training']['batch_size']
    loaders = {
        'train': DataLoader(
            ImageDataset(X_train, y_train, get_train_transforms()),
            batch_size=batch_size, shuffle=True, num_workers=0
        ),
        'val': DataLoader(
            ImageDataset(X_val, y_val, get_val_transforms()),
            batch_size=batch_size, shuffle=False, num_workers=0
        ),
        'test': DataLoader(
            ImageDataset(X_test, y_test, get_val_transforms()),
            batch_size=batch_size, shuffle=False, num_workers=0
        ),
    }

    model = build_robust_model(config, str(device))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    epochs = config['training']['epochs']

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training']['weight_decay']
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = 0.0
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc':  [], 'val_acc':  []
    }
    ckpt_dir = Path('models/checkpoints')

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()

        for imgs, labels in tqdm(
            loaders['train'],
            desc=f"Epoch {epoch}/{epochs}",
            leave=False
        ):
            imgs = imgs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            preds = out.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        tr_loss = total_loss / len(loaders['train'])
        tr_acc = correct / total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for imgs, labels in loaders['val']:
                imgs = imgs.to(device)
                labels = labels.to(device)
                out = model(imgs)
                val_loss += criterion(out, labels).item()
                val_correct += (out.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(loaders['val'])
        val_acc = val_correct / val_total

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(val_acc)

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'config': config
            }, ckpt_dir / 'video_model_best.pth')
            logger.info(f"New best! Val acc: {val_acc*100:.2f}%")

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'val_acc': val_acc,
            'config': config
        }, ckpt_dir / f'video_model_epoch{epoch:02d}.pth')

    with open(ckpt_dir / 'video_training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    logger.info("=" * 55)
    logger.info("Video training complete!")
    logger.info(f"Best Val Accuracy: {best_val_acc*100:.2f}%")
    logger.info("Saved: models/checkpoints/video_model_best.pth")
    logger.info("=" * 55)