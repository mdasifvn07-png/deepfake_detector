import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import yaml
import logging
import time
import json
import sys
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.video_model.cnn_lstm_model import build_video_model
from src.preprocessing.dataset_builder import build_video_dataloaders

logger = logging.getLogger(__name__)


class VideoTrainer:
    """Training pipeline for CNN-LSTM video deepfake detector."""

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
        logger.info(f"VideoTrainer initialized on: {self.device}")

    def train_epoch(self, model, loader, optimizer, criterion):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(loader, desc="Training", leave=False)
        for frames, labels in pbar:
            frames = frames.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(frames)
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
        total_loss = 0.0
        correct = 0
        total = 0

        for frames, labels in tqdm(loader, desc="Evaluating", leave=False):
            frames = frames.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            outputs = model(frames)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return total_loss / len(loader), correct / total

    def save_checkpoint(self, model, epoch, val_acc, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'val_acc': val_acc,
            'config': self.config
        }
        torch.save(checkpoint,
                  self.checkpoint_dir / f'video_model_epoch{epoch:02d}.pth')
        if is_best:
            torch.save(checkpoint,
                      self.checkpoint_dir / 'video_model_best.pth')
            logger.info(f"New best video model! Val acc: {val_acc:.4f}")

    def run(self):
        logger.info("=" * 55)
        logger.info("  VIDEO MODEL TRAINING - CNN-LSTM")
        logger.info("=" * 55)

        loaders = build_video_dataloaders(self.config)
        model = build_video_model(self.config, str(self.device))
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

        history_path = self.checkpoint_dir / 'video_training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        logger.info("=" * 55)
        logger.info("Video training complete!")
        logger.info(f"Best Val Accuracy: {self.best_val_acc:.4f}")
        logger.info("=" * 55)
        return model, self.history