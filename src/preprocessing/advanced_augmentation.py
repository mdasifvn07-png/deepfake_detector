import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import transforms
from PIL import Image
import random


class FrequencyAugmentation(nn.Module):
    """
    Frequency domain augmentation.
    Teaches the model to look at DCT/FFT artifacts
    rather than just pixel-level patterns.

    Why this works:
        All GAN architectures leave specific patterns in the
        frequency spectrum. By training with frequency-domain
        augmentation, the model learns frequency artifacts
        that generalize across GAN types.
    """

    def __init__(self, prob=0.5):
        super().__init__()
        self.prob = prob

    def forward(self, x):
        if random.random() > self.prob:
            return x
        # Convert to numpy for frequency analysis
        if isinstance(x, torch.Tensor):
            img = x.permute(1, 2, 0).numpy()
        else:
            img = np.array(x)

        # Apply DCT-based augmentation
        img = self._dct_augment(img)

        if isinstance(x, torch.Tensor):
            return torch.from_numpy(img).permute(2, 0, 1)
        return Image.fromarray(img.astype(np.uint8))

    def _dct_augment(self, img):
        """Add subtle frequency domain noise."""
        img_float = img.astype(np.float32)
        for c in range(img_float.shape[2]):
            dct = cv2.dct(img_float[:, :, c])
            noise = np.random.normal(0, 0.5, dct.shape).astype(np.float32)
            dct += noise
            img_float[:, :, c] = cv2.idct(dct)
        return np.clip(img_float, 0, 255).astype(np.uint8)


class TextureAugmentation(nn.Module):
    """
    Texture-based augmentation for cross-dataset generalization.

    GAN images have characteristic texture patterns.
    This augmentation simulates different compression
    and processing artifacts to make the model robust.
    """

    def __init__(self, prob=0.5):
        super().__init__()
        self.prob = prob

    def forward(self, x):
        if random.random() > self.prob:
            return x

        if isinstance(x, torch.Tensor):
            img = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            result = self._apply(img)
            return torch.from_numpy(result).float().permute(2, 0, 1) / 255.0
        else:
            img = np.array(x)
            return Image.fromarray(self._apply(img))

    def _apply(self, img):
        """Apply random texture transformations."""
        choice = random.randint(0, 4)

        if choice == 0:
            # JPEG compression simulation
            quality = random.randint(50, 95)
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            _, enc = cv2.imencode('.jpg', img, encode_param)
            img = cv2.imdecode(enc, 1)

        elif choice == 1:
            # Gaussian blur (simulates compression)
            k = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)

        elif choice == 2:
            # Sharpening
            kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
            img = cv2.filter2D(img, -1, kernel)
            img = np.clip(img, 0, 255).astype(np.uint8)

        elif choice == 3:
            # Noise addition
            noise = np.random.normal(0, 5, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        elif choice == 4:
            # Downscale and upscale (simulates recompression)
            h, w = img.shape[:2]
            scale = random.uniform(0.5, 0.8)
            small = cv2.resize(img, (int(w*scale), int(h*scale)))
            img = cv2.resize(small, (w, h))

        return img


class MixUpAugmentation:
    """
    MixUp: blend two training images with their labels.
    Forces the model to learn smoother decision boundaries.
    Hugely effective for generalization.
    """

    def __init__(self, alpha=0.2):
        self.alpha = alpha

    def __call__(self, batch_imgs, batch_labels):
        if self.alpha <= 0:
            return batch_imgs, batch_labels

        lam = np.random.beta(self.alpha, self.alpha)
        batch_size = batch_imgs.size(0)
        index = torch.randperm(batch_size)

        mixed_imgs = lam * batch_imgs + (1 - lam) * batch_imgs[index]
        labels_a = batch_labels
        labels_b = batch_labels[index]

        return mixed_imgs, labels_a, labels_b, lam


class CutMixAugmentation:
    """
    CutMix: cut a patch from one image and paste into another.
    Creates harder training examples that prevent overfitting
    to specific GAN artifacts in specific image regions.
    """

    def __init__(self, alpha=1.0, prob=0.5):
        self.alpha = alpha
        self.prob = prob

    def __call__(self, batch_imgs, batch_labels):
        if random.random() > self.prob:
            return batch_imgs, batch_labels, batch_labels, 1.0

        lam = np.random.beta(self.alpha, self.alpha)
        batch_size = batch_imgs.size(0)
        index = torch.randperm(batch_size)

        _, _, H, W = batch_imgs.shape
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        cx = random.randint(0, W)
        cy = random.randint(0, H)

        x1 = max(0, cx - cut_w // 2)
        x2 = min(W, cx + cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        y2 = min(H, cy + cut_h // 2)

        mixed = batch_imgs.clone()
        mixed[:, :, y1:y2, x1:x2] = batch_imgs[index, :, y1:y2, x1:x2]
        lam = 1 - (x2-x1)*(y2-y1) / (W*H)

        return mixed, batch_labels, batch_labels[index], lam


def get_robust_train_transforms(img_size=224):
    """
    Aggressive augmentation pipeline for generalization.
    Much stronger than the basic pipeline.
    """
    return transforms.Compose([
        transforms.Resize((img_size + 20, img_size + 20)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.3,
            hue=0.1
        ),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        transforms.RandomErasing(
            p=0.3, scale=(0.02, 0.15),
            ratio=(0.3, 3.3)
        ),
    ])


def get_tta_transforms(img_size=224):
    """
    Test-Time Augmentation transforms.
    Returns list of transforms for TTA inference.
    """
    base_norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    return [
        transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(), base_norm
        ]),
        transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(), base_norm
        ]),
        transforms.Compose([
            transforms.Resize((img_size+20, img_size+20)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(), base_norm
        ]),
        transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(), base_norm
        ]),
        transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.GaussianBlur(3, sigma=1.0),
            transforms.ToTensor(), base_norm
        ]),
    ]