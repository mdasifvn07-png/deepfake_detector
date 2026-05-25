import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import yaml
import logging
import time
import sys
import json
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.image_model.efficientnet_model import build_model
from src.preprocessing.dataset_builder import build_image_dataloaders

logger = logging.getLogger(__name__)


class ImageTrainer:
    """
    Complete training pipeline for the image deepfake detector.

    Strategy:
        Phase 1 (epochs 1-5):  Freeze backbone, train head only
        Phase 2 (epochs 6-30): Unfreeze last 3 blocks + fine-tune
    """

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device(
            config.get('device', 'cuda')
            if torch.cuda.is_available() else 'cpu'
        )
        self.epochs = config['training']['epochs']
        self.checkpoint_dir = Path('models/checkpoints')
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc':  [], 'val_acc':  []
        }
        self.best_val_acc = 0.0

        logger.info(f"Trainer initialized on: {self.device}")

    def train_epoch(self, model, loader, optimizer, criterion):
        """Run one full training epoch."""
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(loader, desc="Training", leave=False)
        for batch_imgs, batch_labels in pbar:
            batch_imgs   = batch_imgs.to(self.device, non_blocking=True)
            batch_labels = batch_labels.to(self.device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(batch_imgs)
            loss = criterion(outputs, batch_labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == batch_labels).sum().item()
            total += batch_labels.size(0)

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc':  f"{correct/total:.4f}"
            })

        return total_loss / len(loader), correct / total

    @torch.no_grad()
    def evaluate(self, model, loader, criterion):
        """Evaluate model on val or test loader."""
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds  = []
        all_labels = []

        for batch_imgs, batch_labels in tqdm(loader, desc="Evaluating", leave=False):
            batch_imgs   = batch_imgs.to(self.device, non_blocking=True)
            batch_labels = batch_labels.to(self.device, non_blocking=True)

            outputs = model(batch_imgs)
            loss    = criterion(outputs, batch_labels)

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == batch_labels).sum().item()
            total   += batch_labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())

        return total_loss / len(loader), correct / total, all_preds, all_labels

    def save_checkpoint(self, model, epoch, val_acc, is_best=False):
        """Save model checkpoint to disk."""
        checkpoint = {
            'epoch':            epoch,
            'model_state_dict': model.state_dict(),
            'val_acc':          val_acc,
            'config':           self.config,
            'history':          self.history
        }
        path = self.checkpoint_dir / f'image_model_epoch{epoch:02d}.pth'
        torch.save(checkpoint, path)

        if is_best:
            best_path = self.checkpoint_dir / 'image_model_best.pth'
            torch.save(checkpoint, best_path)
            logger.info(f"New best model saved! Val acc: {val_acc:.4f}")

    def run(self):
        """Full two-phase training pipeline."""
        logger.info("=" * 55)
        logger.info("  IMAGE MODEL TRAINING - EfficientNet-B4")
        logger.info("=" * 55)

        # ── Load data ───────────────────────────────────────────
        logger.info("Loading datasets...")
        loaders = build_image_dataloaders(self.config, use_processed=False)

        # ── Build model ─────────────────────────────────────────
        model = build_model(self.config, str(self.device))

        # Label smoothing reduces overconfidence
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # ── PHASE 1: Train classifier head only (epochs 1-5) ───
        logger.info("\nPhase 1: Training classifier head only (5 epochs)")
        model.freeze_backbone()

        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-3,
            weight_decay=0.01
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=5, eta_min=1e-5)

        for epoch in range(1, 2):
            t0 = time.time()

            tr_loss, tr_acc = self.train_epoch(
                model, loaders['train'], optimizer, criterion
            )
            val_loss, val_acc, _, _ = self.evaluate(
                model, loaders['val'], criterion
            )
            scheduler.step()

            self.history['train_loss'].append(tr_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(tr_acc)
            self.history['val_acc'].append(val_acc)

            elapsed = time.time() - t0
            logger.info(
                f"Epoch {epoch:02d}/05 | "
                f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
            self.save_checkpoint(model, epoch, val_acc, is_best)

        # ── PHASE 2: Fine-tune last 3 blocks (epochs 6-30) ─────
        logger.info("\nPhase 2: Fine-tuning last 3 backbone blocks")
        model.unfreeze_last_n_blocks(n=3)

        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config['training']['lr'],
            weight_decay=self.config['training']['weight_decay']
        )
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.epochs - 5,
            eta_min=1e-6
        )

        for epoch in range(6, self.epochs + 1):
            t0 = time.time()

            tr_loss, tr_acc = self.train_epoch(
                model, loaders['train'], optimizer, criterion
            )
            val_loss, val_acc, _, _ = self.evaluate(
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

        # ── Save history ────────────────────────────────────────
        history_path = self.checkpoint_dir / 'image_training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        logger.info("=" * 55)
        logger.info("Training complete!")
        logger.info(f"Best Val Accuracy : {self.best_val_acc:.4f}")
        logger.info(f"Best model saved  : models/checkpoints/image_model_best.pth")
        logger.info("=" * 55)

        return model, self.history