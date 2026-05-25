import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, TensorDataset
import yaml
import logging
import time
import json
import sys
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.fusion.fusion_model import build_fusion_model

logger = logging.getLogger(__name__)


class MultimodalDataset(Dataset):
    """
    Dataset that returns (image, video, audio, label) tuples.
    Uses synthetic data when real multimodal data is unavailable.
    """

    def __init__(self, n_samples=500, num_frames=16,
                 n_mels=128, mode='train'):
        self.n_samples = n_samples
        self.num_frames = num_frames
        self.n_mels = n_mels

        # Synthetic multimodal data
        torch.manual_seed(42 if mode == 'train' else 99)
        self.images = torch.randn(n_samples, 3, 224, 224)
        self.videos = torch.randn(n_samples, num_frames, 3, 224, 224)
        self.audios = torch.randn(n_samples, 3, n_mels, 126)
        self.labels = torch.randint(0, 2, (n_samples,))

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return (
            self.images[idx],
            self.videos[idx],
            self.audios[idx],
            self.labels[idx]
        )


class FusionTrainer:
    """
    Training pipeline for the multimodal fusion model.

    Strategy:
        Phase 1: Freeze branches, train only fusion MLP (fast)
        Phase 2: Unfreeze all, end-to-end fine-tuning (thorough)
    """

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device(
            config.get('device', 'cuda')
            if torch.cuda.is_available() else 'cpu'
        )
        self.epochs = min(config['training']['epochs'], 10)
        self.checkpoint_dir = Path('models/checkpoints')
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_acc = 0.0
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc':  [], 'val_acc':  []
        }
        logger.info(f"FusionTrainer initialized on: {self.device}")

    def build_loaders(self):
        batch_size = max(2, self.config['training']['batch_size'] // 8)
        train_ds = MultimodalDataset(
            n_samples=200,
            num_frames=self.config['data']['frames_per_video'],
            n_mels=self.config['data']['n_mels'],
            mode='train'
        )
        val_ds = MultimodalDataset(
            n_samples=40,
            num_frames=self.config['data']['frames_per_video'],
            n_mels=self.config['data']['n_mels'],
            mode='val'
        )
        return {
            'train': DataLoader(train_ds, batch_size=batch_size,
                               shuffle=True, num_workers=0),
            'val':   DataLoader(val_ds,   batch_size=batch_size,
                               shuffle=False, num_workers=0),
        }

    def train_epoch(self, model, loader, optimizer, criterion):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, videos, audios, labels in tqdm(
            loader, desc="Training", leave=False
        ):
            images = images.to(self.device)
            videos = videos.to(self.device)
            audios = audios.to(self.device)
            labels = labels.to(self.device)

            optimizer.zero_grad()
            outputs = model(image=images, video=videos, audio=audios)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return total_loss / len(loader), correct / total

    @torch.no_grad()
    def evaluate(self, model, loader, criterion):
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, videos, audios, labels in loader:
            images = images.to(self.device)
            videos = videos.to(self.device)
            audios = audios.to(self.device)
            labels = labels.to(self.device)

            outputs = model(image=images, video=videos, audio=audios)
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
                  self.checkpoint_dir / f'fusion_model_epoch{epoch:02d}.pth')
        if is_best:
            torch.save(ck, self.checkpoint_dir / 'fusion_model_best.pth')
            logger.info(f"New best fusion model! Val acc: {val_acc:.4f}")

    def run(self):
        logger.info("=" * 55)
        logger.info("  FUSION MODEL TRAINING - Multimodal")
        logger.info("=" * 55)

        loaders = self.build_loaders()
        model = build_fusion_model(
            self.config, str(self.device), load_pretrained=True
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # Phase 1: Train fusion layer only
        logger.info("Phase 1: Training fusion layer (branches frozen)")
        model.freeze_branches()

        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-3, weight_decay=0.01
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=5, eta_min=1e-5)

        for epoch in range(1, 6):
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

            logger.info(
                f"Epoch {epoch:02d}/05 | "
                f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} | "
                f"Time: {time.time()-t0:.1f}s"
            )
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
            self.save_checkpoint(model, epoch, val_acc, is_best)

        # Phase 2: Fine-tune everything
        logger.info("Phase 2: End-to-end fine-tuning")
        model.unfreeze_branches()

        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config['training']['lr'] / 10,
            weight_decay=self.config['training']['weight_decay']
        )
        scheduler = CosineAnnealingLR(
            optimizer, T_max=self.epochs - 5, eta_min=1e-6
        )

        for epoch in range(6, self.epochs + 1):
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

            logger.info(
                f"Epoch {epoch:02d}/{self.epochs} | "
                f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} | "
                f"Time: {time.time()-t0:.1f}s"
            )
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
            self.save_checkpoint(model, epoch, val_acc, is_best)

        with open(self.checkpoint_dir / 'fusion_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)

        logger.info("=" * 55)
        logger.info("Fusion training complete!")
        logger.info(f"Best Val Accuracy: {self.best_val_acc:.4f}")
        logger.info(f"Model saved: models/checkpoints/fusion_model_best.pth")
        logger.info("=" * 55)
        return model, self.history