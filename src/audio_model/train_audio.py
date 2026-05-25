import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import yaml
import logging
import time
import json
import sys
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.audio_model.audio_model import build_audio_model, SpectrogramAugmentation
from src.preprocessing.dataset_builder import SpectrogramDataset
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def build_audio_dataloaders(config: dict):
    """
    Build DataLoaders for audio spectrogram data.
    Falls back to synthetic data if no audio available.
    """
    spec_dir = Path(config['data']['processed_dir']) / 'spectrograms'
    batch_size = config['training']['batch_size']

    all_paths = []
    all_labels = []

    for label_name, label_idx in [('real', 0), ('fake', 1)]:
        label_dir = spec_dir / label_name
        if label_dir.exists():
            files = list(label_dir.glob('*.npy'))
            all_paths.extend(files)
            all_labels.extend([label_idx] * len(files))

    if len(all_paths) == 0:
        logger.warning("No audio data found — using synthetic spectrograms")
        return _build_synthetic_audio_loaders(config, batch_size)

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
            SpectrogramDataset(X_train, y_train),
            batch_size=batch_size, shuffle=True, num_workers=0
        ),
        'val': DataLoader(
            SpectrogramDataset(X_val, y_val),
            batch_size=batch_size, shuffle=False, num_workers=0
        ),
        'test': DataLoader(
            SpectrogramDataset(X_test, y_test),
            batch_size=batch_size, shuffle=False, num_workers=0
        ),
    }
    logger.info(f"Audio loaders: Train={len(X_train)} Val={len(X_val)}")
    return loaders


def _build_synthetic_audio_loaders(config: dict, batch_size: int):
    """Synthetic spectrogram data for pipeline testing."""
    n_samples = 400
    n_mels = config['data']['n_mels']

    X = torch.randn(n_samples, 3, n_mels, 126)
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


class AudioTrainer:
    """Training pipeline for audio deepfake detector."""

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device(
            config.get('device', 'cuda')
            if torch.cuda.is_available() else 'cpu'
        )
        self.epochs = min(config['training']['epochs'], 15)
        self.checkpoint_dir = Path('models/checkpoints')
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc':  [], 'val_acc':  []
        }
        self.best_val_acc = 0.0
        self.augment = SpectrogramAugmentation(
            freq_mask=20, time_mask=20, num_masks=2
        ).to(self.device)
        logger.info(f"AudioTrainer initialized on: {self.device}")

    def train_epoch(self, model, loader, optimizer, criterion):
        model.train()
        self.augment.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(loader, desc="Training", leave=False)
        for specs, labels in pbar:
            specs  = specs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            specs = self.augment(specs)

            optimizer.zero_grad()
            outputs = model(specs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc':  f"{correct/total:.4f}"
            })

        return total_loss / len(loader), correct / total

    @torch.no_grad()
    def evaluate(self, model, loader, criterion):
        model.eval()
        self.augment.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for specs, labels in tqdm(loader, desc="Evaluating", leave=False):
            specs  = specs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            outputs = model(specs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return total_loss / len(loader), correct / total

    def save_checkpoint(self, model, epoch, val_acc, is_best=False):
        ck = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'val_acc': val_acc,
            'config': self.config
        }
        torch.save(ck,
                  self.checkpoint_dir / f'audio_model_epoch{epoch:02d}.pth')
        if is_best:
            torch.save(ck, self.checkpoint_dir / 'audio_model_best.pth')
            logger.info(f"New best audio model! Val acc: {val_acc:.4f}")

    def run(self):
        logger.info("=" * 55)
        logger.info("  AUDIO MODEL TRAINING - EfficientNet on Spectrograms")
        logger.info("=" * 55)

        loaders = build_audio_dataloaders(self.config)
        model = build_audio_model(self.config, str(self.device))
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config['training']['lr'],
            weight_decay=self.config['training']['weight_decay']
        )
        scheduler = CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=1e-6
        )

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = self.train_epoch(
                model, loaders['train'], optimizer, criterion
            )
            val_loss, val_acc = self.evaluate(
                model, loaders['val'], criterion
            )
            scheduler.step()

            self.history['train_loss'].append(tr_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(tr_acc)
            self.history['val_acc'].append(val_acc)

            elapsed = time.time() - t0
            logger.info(
                f"Epoch {epoch:02d}/{self.epochs} | "
                f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
            self.save_checkpoint(model, epoch, val_acc, is_best)

        with open(self.checkpoint_dir / 'audio_training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)

        logger.info("=" * 55)
        logger.info("Audio training complete!")
        logger.info(f"Best Val Accuracy: {self.best_val_acc:.4f}")
        logger.info("=" * 55)
        return model, self.history