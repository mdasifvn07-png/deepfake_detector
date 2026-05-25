import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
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
        logging.FileHandler("logs/robust_training_resume.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


if __name__ == "__main__":
    from src.image_model.robust_model import build_robust_model
    from src.preprocessing.advanced_augmentation import (
        MixUpAugmentation, CutMixAugmentation
    )
    from src.preprocessing.dataset_builder import ImageDataset
    from src.preprocessing.advanced_augmentation import get_robust_train_transforms
    from src.preprocessing.image_preprocessor import get_val_transforms
    from sklearn.model_selection import train_test_split

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Build dataloaders
    raw_dir = Path(config['data']['raw_image_dir'])
    all_paths = []
    all_labels = []
    for label_name, label_idx in [('real', 0), ('fake', 1)]:
        label_dir = raw_dir / label_name
        if label_dir.exists():
            files = list(label_dir.glob('*.jpg'))
            all_paths.extend(files)
            all_labels.extend([label_idx] * len(files))

    X_train, X_temp, y_train, y_temp = train_test_split(
        all_paths, all_labels, test_size=0.2,
        random_state=42, stratify=all_labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5,
        random_state=42, stratify=y_temp
    )

    loaders = {
        'train': DataLoader(
            ImageDataset(X_train, y_train, get_robust_train_transforms()),
            batch_size=config['training']['batch_size'],
            shuffle=True, num_workers=0
        ),
        'val': DataLoader(
            ImageDataset(X_val, y_val, get_val_transforms()),
            batch_size=config['training']['batch_size'],
            shuffle=False, num_workers=0
        ),
    }

    # Build model
    model = build_robust_model(config, str(device))

    # Load checkpoint from epoch 7
    ck_path = Path('models/checkpoints/robust_model_best.pth')
    start_epoch = 1
    best_val_acc = 0.0

    if ck_path.exists():
        logger.info(f"Loading checkpoint: {ck_path}")
        ck = torch.load(str(ck_path), map_location=device)
        model.load_state_dict(ck['model_state_dict'])
        start_epoch = ck['epoch'] + 1
        best_val_acc = ck['val_acc']
        logger.info(f"Resuming from epoch {ck['epoch']}")
        logger.info(f"Best val acc so far: {best_val_acc*100:.2f}%")
    else:
        logger.warning("No checkpoint found — starting from scratch")

    total_epochs = config['training']['epochs']
    logger.info(f"Continuing from epoch {start_epoch} to {total_epochs}")
    logger.info("=" * 55)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    mixup = MixUpAugmentation(alpha=0.2)
    cutmix = CutMixAugmentation(alpha=1.0, prob=0.3)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training']['weight_decay']
    )
    remaining = total_epochs - start_epoch + 1
    scheduler = CosineAnnealingLR(
        optimizer, T_max=max(remaining, 1), eta_min=1e-6
    )

    # Load history if exists
    history_path = Path('models/checkpoints/robust_history.json')
    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)
        logger.info(f"Loaded history with {len(history['train_loss'])} epochs")
    else:
        history = {
            'train_loss': [], 'val_loss': [],
            'train_acc':  [], 'val_acc':  []
        }

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()

        for imgs, labels in tqdm(
            loaders['train'],
            desc=f"Epoch {epoch}/{total_epochs}",
            leave=False
        ):
            imgs = imgs.to(device)
            labels = labels.to(device)

            r = torch.rand(1).item()
            if r < 0.3:
                imgs, la, lb, lam = mixup(imgs, labels)
                optimizer.zero_grad()
                out = model(imgs)
                loss = lam * criterion(out, la) + (1-lam) * criterion(out, lb)
            elif r < 0.5:
                imgs, la, lb, lam = cutmix(imgs, labels)
                optimizer.zero_grad()
                out = model(imgs)
                loss = lam * criterion(out, la) + (1-lam) * criterion(out, lb)
            else:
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

        # Validation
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
            f"Epoch {epoch:02d}/{total_epochs} | "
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
            }, 'models/checkpoints/robust_model_best.pth')
            logger.info(f"New best! Val acc: {val_acc*100:.2f}%")

        # Save every epoch
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'val_acc': val_acc,
            'config': config
        }, f'models/checkpoints/robust_model_epoch{epoch:02d}.pth')

        # Save history after every epoch
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)

    logger.info("=" * 55)
    logger.info("Training complete!")
    logger.info(f"Best Val Accuracy: {best_val_acc*100:.2f}%")
    logger.info("Saved: models/checkpoints/robust_model_best.pth")
    logger.info("=" * 55)