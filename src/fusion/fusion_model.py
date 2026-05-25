import torch
import torch.nn as nn
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.image_model.efficientnet_model import DeepfakeImageDetector
from src.video_model.cnn_lstm_model import DeepfakeVideoDetector
from src.audio_model.audio_model import DeepfakeAudioDetector

logger = logging.getLogger(__name__)


class MultimodalFusionModel(nn.Module):
    """
    Late Fusion Multimodal Deepfake Detector.

    Architecture:
        Image  branch → EfficientNet-B4 → 1792-dim features
        Video  branch → CNN-LSTM        → 1024-dim features
        Audio  branch → EfficientNet-B0 → 1280-dim features
                                    ↓
                    Concatenate all features → 4096-dim
                                    ↓
                         MLP Fusion Classifier
                                    ↓
                              Real / Fake

    Why Late Fusion?
        Each modality is independently meaningful.
        Late fusion lets each branch specialize fully before combining.
        More robust — if one modality is missing, others compensate.
    """

    def __init__(self, config: dict, pretrained_paths: dict = None):
        super(MultimodalFusionModel, self).__init__()

        num_classes = config['model']['num_classes']
        dropout = config['model']['dropout']

        # ── Individual branches ──────────────────────────────────
        self.image_branch = DeepfakeImageDetector(
            num_classes=num_classes,
            dropout=dropout,
            pretrained=True
        )
        self.video_branch = DeepfakeVideoDetector(
            num_classes=num_classes,
            dropout=dropout,
            pretrained=True
        )
        self.audio_branch = DeepfakeAudioDetector(
            num_classes=num_classes,
            dropout=dropout,
            pretrained=True
        )

        # Load pretrained weights if provided
        if pretrained_paths:
            self._load_pretrained(pretrained_paths)

        # Feature dimensions from each branch
        image_dim = self.image_branch.feature_dim   # 1792
        video_dim = self.video_branch.hidden_size * 2  # 1024
        audio_dim = self.audio_branch.feature_dim   # 1280
        total_dim = image_dim + video_dim + audio_dim  # 4096

        # ── Fusion MLP ───────────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),

            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),

            nn.Linear(256, num_classes)
        )

        # Learnable modality weights (attention over modalities)
        self.modality_weights = nn.Parameter(
            torch.ones(3) / 3.0
        )

        self._log_info(image_dim, video_dim, audio_dim, total_dim)

    def _log_info(self, img_dim, vid_dim, aud_dim, total):
        logger.info("MultimodalFusionModel initialized")
        logger.info(f"Image features : {img_dim}")
        logger.info(f"Video features : {vid_dim}")
        logger.info(f"Audio features : {aud_dim}")
        logger.info(f"Total features : {total}")

    def _load_pretrained(self, paths: dict):
        """Load pretrained weights for each branch."""
        device = next(self.parameters()).device

        if 'image' in paths and Path(paths['image']).exists():
            ck = torch.load(paths['image'], map_location='cpu')
            self.image_branch.load_state_dict(
                ck['model_state_dict'], strict=False
            )
            logger.info(f"Loaded image weights from epoch {ck['epoch']}")

        if 'video' in paths and Path(paths['video']).exists():
            ck = torch.load(paths['video'], map_location='cpu')
            self.video_branch.load_state_dict(
                ck['model_state_dict'], strict=False
            )
            logger.info(f"Loaded video weights from epoch {ck['epoch']}")

        if 'audio' in paths and Path(paths['audio']).exists():
            ck = torch.load(paths['audio'], map_location='cpu')
            self.audio_branch.load_state_dict(
                ck['model_state_dict'], strict=False
            )
            logger.info(f"Loaded audio weights from epoch {ck['epoch']}")

    def freeze_branches(self):
        """Freeze individual branches — only train fusion layer."""
        for branch in [self.image_branch,
                       self.video_branch,
                       self.audio_branch]:
            for param in branch.parameters():
                param.requires_grad = False
        logger.info("All branches frozen — training fusion layer only")

    def unfreeze_branches(self):
        """Unfreeze all branches for end-to-end fine-tuning."""
        for branch in [self.image_branch,
                       self.video_branch,
                       self.audio_branch]:
            for param in branch.parameters():
                param.requires_grad = True
        logger.info("All branches unfrozen")

    def forward(self, image=None, video=None, audio=None):
        """
        Forward pass — handles missing modalities gracefully.

        Args:
            image: (batch, 3, 224, 224) or None
            video: (batch, T, 3, 224, 224) or None
            audio: (batch, 3, n_mels, time) or None

        Returns:
            logits: (batch, 2)
        """
        features = []
        weights = torch.softmax(self.modality_weights, dim=0)

        # Image features
        if image is not None:
            img_feat = self.image_branch.get_features(image)
            features.append(img_feat * weights[0])
        else:
            # Zero padding if modality missing
            batch = (video or audio).shape[0]
            device = next(self.parameters()).device
            features.append(
                torch.zeros(batch, self.image_branch.feature_dim).to(device)
            )

        # Video features
        if video is not None:
            vid_feat = self.video_branch.get_features(video)
            features.append(vid_feat * weights[1])
        else:
            batch = image.shape[0] if image is not None else audio.shape[0]
            device = next(self.parameters()).device
            features.append(
                torch.zeros(batch,
                           self.video_branch.hidden_size * 2).to(device)
            )

        # Audio features
        if audio is not None:
            aud_feat = self.audio_branch.get_features(audio)
            features.append(aud_feat * weights[2])
        else:
            batch = image.shape[0] if image is not None else video.shape[0]
            device = next(self.parameters()).device
            features.append(
                torch.zeros(batch,
                           self.audio_branch.feature_dim).to(device)
            )

        # Concatenate and classify
        combined = torch.cat(features, dim=1)  # (batch, 4096)
        logits = self.fusion(combined)
        return logits

    def predict(self, image=None, video=None, audio=None):
        """
        Inference with probabilities.
        Returns: (prediction, confidence, probabilities)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(image, video, audio)
            probs = torch.softmax(logits, dim=1)
            pred = probs.argmax(dim=1)
            confidence = probs.max(dim=1).values
        return pred, confidence, probs

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters()
                       if p.requires_grad)
        return total, trainable


def build_fusion_model(config: dict, device: str = 'cuda',
                       load_pretrained: bool = True):
    """Build fusion model and optionally load pretrained branch weights."""

    pretrained_paths = None
    if load_pretrained:
        pretrained_paths = {
            'image': 'models/checkpoints/image_model_best.pth',
            'video': 'models/checkpoints/video_model_best.pth',
            'audio': 'models/checkpoints/audio_model_best.pth',
        }

    model = MultimodalFusionModel(config, pretrained_paths)
    model = model.to(device)

    total, trainable = model.count_parameters()
    logger.info(f"Fusion model total params    : {total:,}")
    logger.info(f"Fusion model trainable params: {trainable:,}")

    return model


if __name__ == "__main__":
    import yaml
    logging.basicConfig(level=logging.INFO)

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = build_fusion_model(config, device, load_pretrained=True)
    model.eval()

    # Test with all three modalities
    dummy_image = torch.randn(2, 3, 224, 224).to(device)
    dummy_video = torch.randn(2, 16, 3, 224, 224).to(device)
    dummy_audio = torch.randn(2, 3, 128, 126).to(device)

    with torch.no_grad():
        # Full multimodal
        out_full = model(image=dummy_image,
                        video=dummy_video,
                        audio=dummy_audio)
        print(f"Full output shape    : {out_full.shape}")

        # Image only
        out_img = model(image=dummy_image)
        print(f"Image-only output    : {out_img.shape}")

        # Prediction
        pred, conf, probs = model.predict(image=dummy_image)
        print(f"Predictions          : {pred}")
        print(f"Confidence           : {conf}")

    total, trainable = model.count_parameters()
    print(f"Total params         : {total:,}")
    print(f"Trainable params     : {trainable:,}")
    print("Fusion model test PASSED!")