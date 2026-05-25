import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).

    How it works:
        1. Forward pass → get prediction
        2. Backward pass → compute gradients w.r.t. last conv layer
        3. Global average pool the gradients → importance weights
        4. Weighted sum of feature maps → heatmap
        5. Overlay heatmap on original image

    This shows WHICH regions of the face the model focused on
    when deciding Real vs Fake.
    """

    def __init__(self, model, target_layer_name: str = None):
        self.model = model
        self.gradients = None
        self.activations = None
        self.hooks = []

        # Auto-detect target layer if not specified
        target_layer = self._find_target_layer(target_layer_name)
        self._register_hooks(target_layer)
        logger.info(f"GradCAM initialized on layer: {target_layer}")

    def _find_target_layer(self, layer_name=None):
        """Find the last convolutional layer automatically."""
        if layer_name:
            for name, module in self.model.named_modules():
                if name == layer_name:
                    return module

        # Auto-find last conv layer in EfficientNet backbone
        target = None
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                target = module
        return target

    def _register_hooks(self, layer):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.hooks.append(layer.register_forward_hook(forward_hook))
        self.hooks.append(layer.register_full_backward_hook(backward_hook))

    def generate(self, input_tensor: torch.Tensor,
                 target_class: int = None):
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: (1, 3, H, W) image tensor
            target_class: 0=Real, 1=Fake (None=use predicted class)

        Returns:
            heatmap: numpy array (H, W) normalized to [0,1]
            prediction: predicted class index
            confidence: prediction confidence
        """
        self.model.eval()
        input_tensor.requires_grad_(True)

        # Forward pass
        output = self.model(input_tensor)
        probs = torch.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        confidence = probs[0][pred_class].item()

        if target_class is None:
            target_class = pred_class

        # Backward pass for target class
        self.model.zero_grad()
        output[0, target_class].backward()

        # Compute heatmap
        gradients = self.gradients[0]      # (C, H, W)
        activations = self.activations[0]  # (C, H, W)

        # Global average pool gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)

        # Weighted combination of activation maps
        # Weighted combination of activation maps
        heatmap = torch.zeros(activations.shape[1:]).to(activations.device)
        for i, w in enumerate(weights):
            heatmap += w * activations[i]
        # ReLU and normalize
        heatmap = torch.relu(heatmap)
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        heatmap = heatmap.cpu().numpy()
        return heatmap, pred_class, confidence

    def visualize(self, original_image: np.ndarray,
                  heatmap: np.ndarray,
                  prediction: int,
                  confidence: float,
                  save_path: str = None):
        """
        Overlay heatmap on original image.

        Args:
            original_image: RGB numpy array (H, W, 3)
            heatmap: normalized heatmap (h, w)
            prediction: 0=Real, 1=Fake
            confidence: prediction confidence [0,1]
            save_path: optional path to save the visualization
        """
        h, w = original_image.shape[:2]

        # Resize heatmap to image size
        heatmap_resized = cv2.resize(heatmap, (w, h))

        # Convert to color heatmap
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized),
            cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(
            heatmap_colored, cv2.COLOR_BGR2RGB
        )

        # Overlay on original image
        overlay = (0.6 * original_image +
                  0.4 * heatmap_colored).astype(np.uint8)

        # Create visualization figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        label = "FAKE" if prediction == 1 else "REAL"
        color = "red" if prediction == 1 else "green"

        fig.suptitle(
            f'Grad-CAM Analysis — Prediction: {label} '
            f'({confidence*100:.1f}% confidence)',
            fontsize=14, color=color, fontweight='bold'
        )

        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(heatmap_resized, cmap='jet')
        axes[1].set_title('Attention Heatmap')
        axes[1].axis('off')
        plt.colorbar(axes[1].images[0], ax=axes[1], fraction=0.046)

        axes[2].imshow(overlay)
        axes[2].set_title('Overlay')
        axes[2].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Grad-CAM saved to {save_path}")

        plt.close()
        return overlay

    def remove_hooks(self):
        """Clean up hooks after use."""
        for hook in self.hooks:
            hook.remove()


class BatchGradCAM:
    """Process multiple images and save grid visualization."""

    def __init__(self, model):
        self.gradcam = GradCAM(model)

    def process_batch(self, images: list, labels: list,
                      save_dir: str = 'logs',
                      transform=None):
        """
        Run Grad-CAM on a batch of images.

        Args:
            images: list of numpy arrays (RGB)
            labels: list of ground truth labels (0/1)
            save_dir: directory to save visualizations
            transform: preprocessing transform
        """
        from torchvision import transforms
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True)

        if transform is None:
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225]
                )
            ])

        device = next(self.gradcam.model.parameters()).device
        results = []

        for i, (img, label) in enumerate(zip(images, labels)):
            try:
                img_resized = cv2.resize(img, (224, 224))
                tensor = transform(img_resized).unsqueeze(0).to(device)

                heatmap, pred, conf = self.gradcam.generate(tensor)

                save_path = save_dir / f'gradcam_{i:03d}.png'
                self.gradcam.visualize(
                    img_resized, heatmap, pred, conf,
                    save_path=str(save_path)
                )

                results.append({
                    'index': i,
                    'true_label': label,
                    'prediction': pred,
                    'confidence': conf,
                    'correct': pred == label
                })

            except Exception as e:
                logger.warning(f"GradCAM failed for image {i}: {e}")

        correct = sum(r['correct'] for r in results)
        logger.info(f"GradCAM batch: {correct}/{len(results)} correct")
        return results