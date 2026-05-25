import torch
import torch.nn as nn
import timm
import numpy as np
import logging
from PIL import Image
import cv2

logger = logging.getLogger(__name__)


class FrequencyBranch(nn.Module):
    """
    Extracts frequency domain features using FFT.
    Runs in parallel with the spatial CNN branch.

    Real vs fake images differ significantly in their
    frequency spectra — this branch explicitly learns
    these frequency-domain patterns.
    """

    def __init__(self, output_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(8),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 8 * 8, output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        # Compute FFT magnitude spectrum
        x_freq = torch.fft.fft2(x, norm='ortho')
        x_mag = torch.abs(x_freq)
        x_mag = torch.log(x_mag + 1e-8)

        # Normalize to [0, 1] per image
        b = x_mag.shape[0]
        mn = x_mag.view(b, -1).min(1)[0].view(b, 1, 1, 1)
        mx = x_mag.view(b, -1).max(1)[0].view(b, 1, 1, 1)
        x_mag = (x_mag - mn) / (mx - mn + 1e-8)

        feats = self.conv(x_mag)
        feats = feats.view(feats.size(0), -1)
        return self.fc(feats)


class RobustDeepfakeDetector(nn.Module):
    """
    Dual-branch deepfake detector for cross-dataset generalization.

    Branch 1: EfficientNet-B4 spatial branch
              Detects pixel-level GAN artifacts

    Branch 2: FFT frequency branch
              Detects frequency-domain GAN artifacts

    Both branches are concatenated → final classifier

    Why this generalizes better:
        Different GAN types (StyleGAN, Stable Diffusion, FaceSwap)
        all leave frequency artifacts, even when their pixel artifacts
        differ. The frequency branch provides a GAN-type-agnostic signal.
    """

    def __init__(self, num_classes=2, dropout=0.3, pretrained=True):
        super().__init__()

        # Spatial branch
        self.spatial = timm.create_model(
            'efficientnet_b4',
            pretrained=pretrained,
            num_classes=0,
            global_pool='avg'
        )
        spatial_dim = self.spatial.num_features  # 1792

        # Frequency branch
        self.frequency = FrequencyBranch(output_dim=256)

        # Combined classifier
        combined_dim = spatial_dim + 256
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(combined_dim),
            nn.Dropout(p=dropout),
            nn.Linear(combined_dim, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

        self.feature_dim = combined_dim
        logger.info("RobustDeepfakeDetector initialized")
        logger.info(f"Spatial dim: {spatial_dim} + Frequency dim: 256")
        logger.info(f"Combined dim: {combined_dim}")

    def forward(self, x):
        spatial_feat = self.spatial(x)
        freq_feat = self.frequency(x)
        combined = torch.cat([spatial_feat, freq_feat], dim=1)
        return self.classifier(combined)

    def get_features(self, x):
        spatial_feat = self.spatial(x)
        freq_feat = self.frequency(x)
        return torch.cat([spatial_feat, freq_feat], dim=1)

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters()
                       if p.requires_grad)
        return total, trainable


class TTAPredictor:
    """
    Fix 4: Test-Time Augmentation predictor.

    Instead of predicting once, predict 5 times with
    different augmentations and average the probabilities.
    This makes predictions much more robust and stable
    on unseen data distributions.
    """

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()

    def predict(self, image_np):
        """
        Predict with TTA — returns averaged probabilities.
        image_np: RGB numpy array
        """
        from src.preprocessing.advanced_augmentation import get_tta_transforms
        tta_transforms = get_tta_transforms()

        all_probs = []
        img_pil = Image.fromarray(image_np)

        with torch.no_grad():
            for transform in tta_transforms:
                tensor = transform(img_pil).unsqueeze(0).to(self.device)
                output = self.model(tensor)
                probs = torch.softmax(output, dim=1)[0]
                all_probs.append(probs.cpu().numpy())

        # Average probabilities across all TTA versions
        avg_probs = np.mean(all_probs, axis=0)
        pred = int(np.argmax(avg_probs))
        confidence = float(avg_probs[pred])

        return pred, confidence, avg_probs


class CalibratedPredictor:
    """
    Fix 5: Temperature scaling for confidence calibration.

    Neural networks are often overconfident — they say
    99% confident when they should say 70%. Temperature
    scaling adjusts the confidence to be more realistic
    on unseen data, giving better threshold decisions.
    """

    def __init__(self, model, temperature=1.5):
        self.model = model
        self.temperature = nn.Parameter(
            torch.ones(1) * temperature
        )

    def predict(self, tensor):
        with torch.no_grad():
            logits = self.model(tensor)
            calibrated = logits / self.temperature
            probs = torch.softmax(calibrated, dim=1)
        return probs


def build_robust_model(config: dict, device: str = 'cuda'):
    """Build the robust dual-branch model."""
    model = RobustDeepfakeDetector(
        num_classes=config['model']['num_classes'],
        dropout=config['model']['dropout'],
        pretrained=True
    )
    model = model.to(device)
    total, trainable = model.count_parameters()
    logger.info(f"Total params    : {total:,}")
    logger.info(f"Trainable params: {trainable:,}")
    return model


if __name__ == "__main__":
    import yaml
    logging.basicConfig(level=logging.INFO)

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = build_robust_model(config, device)

    dummy = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        out = model(dummy)

    print(f"Input  : {dummy.shape}")
    print(f"Output : {out.shape}")

    total, trainable = model.count_parameters()
    print(f"Params : {total:,}")
    print("Robust model test PASSED!")