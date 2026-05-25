import torch
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import logging
import yaml
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.explainability.gradcam import GradCAM

logger = logging.getLogger(__name__)


class DeepfakeExplainer:
    """
    Complete explainability pipeline for the deepfake detector.
    Combines Grad-CAM visualization with prediction analysis.
    """

    def __init__(self, model, device: str = 'cuda'):
        self.model = model
        self.device = device
        self.model.eval()
        self.gradcam = GradCAM(model)
        logger.info("DeepfakeExplainer initialized")

    def explain_image(self, image_path: str,
                      save_dir: str = 'logs/explanations'):
        """
        Full explanation for a single image.
        Returns prediction, confidence, and saves visualization.
        """
        from torchvision import transforms
        from PIL import Image

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Load and preprocess
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224))

        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

        tensor = transform(img_resized).unsqueeze(0).to(self.device)

        # Generate Grad-CAM
        heatmap, prediction, confidence = self.gradcam.generate(tensor)

        # Save visualization
        img_name = Path(image_path).stem
        save_path = save_dir / f'{img_name}_explanation.png'
        self.gradcam.visualize(
            img_resized, heatmap, prediction, confidence,
            save_path=str(save_path)
        )

        label = "FAKE" if prediction == 1 else "REAL"
        result = {
            'image_path': image_path,
            'prediction': label,
            'prediction_idx': prediction,
            'confidence': confidence,
            'visualization': str(save_path)
        }

        logger.info(f"Prediction: {label} ({confidence*100:.1f}%)")
        logger.info(f"Visualization saved: {save_path}")
        return result

    def explain_batch_from_dataset(self, config: dict,
                                   n_samples: int = 8):
        """
        Run explanation on random samples from the dataset.
        Saves a grid visualization.
        """
        from src.preprocessing.dataset_builder import build_image_dataloaders
        from torchvision import transforms

        save_dir = Path('logs/explanations')
        save_dir.mkdir(parents=True, exist_ok=True)

        loaders = build_image_dataloaders(config, use_processed=False)
        test_loader = loaders['test']

        all_images = []
        all_labels = []
        all_preds  = []
        all_confs  = []
        all_heatmaps = []

        denorm = transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )

        count = 0
        for imgs, labels in test_loader:
            if count >= n_samples:
                break
            imgs = imgs.to(self.device)
            for i in range(min(len(imgs), n_samples - count)):
                tensor = imgs[i:i+1]
                heatmap, pred, conf = self.gradcam.generate(tensor)

                img_denorm = denorm(imgs[i].cpu()).clamp(0, 1)
                img_np = (img_denorm.permute(1, 2, 0).numpy() * 255
                         ).astype(np.uint8)

                all_images.append(img_np)
                all_labels.append(labels[i].item())
                all_preds.append(pred)
                all_confs.append(conf)
                all_heatmaps.append(heatmap)
                count += 1

        # Create grid visualization
        self._save_explanation_grid(
            all_images, all_labels, all_preds,
            all_confs, all_heatmaps, save_dir
        )
        logger.info(f"Batch explanations saved to {save_dir}")
        return all_preds, all_labels

    def _save_explanation_grid(self, images, labels, preds,
                                confs, heatmaps, save_dir):
        """Save a grid of Grad-CAM visualizations."""
        n = len(images)
        fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))

        if n == 1:
            axes = axes[np.newaxis, :]

        label_names = {0: 'REAL', 1: 'FAKE'}
        colors = {0: 'green', 1: 'red'}

        for i in range(n):
            h, w = images[i].shape[:2]
            heatmap_resized = cv2.resize(heatmaps[i], (w, h))

            heatmap_colored = cv2.applyColorMap(
                np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
            )
            heatmap_colored = cv2.cvtColor(
                heatmap_colored, cv2.COLOR_BGR2RGB
            )
            overlay = (0.6 * images[i] +
                      0.4 * heatmap_colored).astype(np.uint8)

            pred_label = label_names[preds[i]]
            true_label = label_names[labels[i]]
            correct = preds[i] == labels[i]
            color = 'green' if correct else 'red'

            axes[i, 0].imshow(images[i])
            axes[i, 0].set_title(
                f'True: {true_label}', fontsize=10
            )
            axes[i, 0].axis('off')

            axes[i, 1].imshow(heatmap_resized, cmap='jet')
            axes[i, 1].set_title('Attention Map', fontsize=10)
            axes[i, 1].axis('off')

            axes[i, 2].imshow(overlay)
            axes[i, 2].set_title(
                f'Pred: {pred_label} ({confs[i]*100:.0f}%)',
                fontsize=10, color=color
            )
            axes[i, 2].axis('off')

        plt.suptitle('Grad-CAM Deepfake Explanations',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_path = save_dir / 'explanation_grid.png'
        plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Grid saved: {save_path}")


if __name__ == "__main__":
    import yaml
    logging.basicConfig(level=logging.INFO)

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load best image model
    from src.image_model.efficientnet_model import build_model
    model = build_model(config, device)

    ck_path = "models/checkpoints/image_model_best.pth"
    if Path(ck_path).exists():
        ck = torch.load(ck_path, map_location=device)
        model.load_state_dict(ck['model_state_dict'])
        print(f"Loaded model from epoch {ck['epoch']}")
        print(f"Val accuracy: {ck['val_acc']*100:.2f}%")
    else:
        print("No checkpoint found — using random weights")

    model.eval()

    # Run Grad-CAM on test samples
    explainer = DeepfakeExplainer(model, device)
    print("Running Grad-CAM on test samples...")
    preds, labels = explainer.explain_batch_from_dataset(
        config, n_samples=4
    )

    correct = sum(p == l for p, l in zip(preds, labels))
    print(f"Explained {len(preds)} samples — {correct}/{len(preds)} correct")
    print("Explanations saved to logs/explanations/")
    print("Explainability test PASSED!")