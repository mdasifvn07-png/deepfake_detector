import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import json
import logging
import yaml

logger = logging.getLogger(__name__)


def load_best_model(checkpoint_path: str, config: dict, device: str):
    """Load the best saved checkpoint."""
    import sys
    sys.path.insert(0, '.')
    from src.image_model.efficientnet_model import build_model

    model = build_model(config, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    logger.info(f"Model loaded from epoch {checkpoint['epoch']}")
    logger.info(f"Saved val accuracy: {checkpoint['val_acc']:.4f}")
    return model


def compute_eer(fpr, tpr):
    """
    Compute Equal Error Rate (EER).
    EER = point where False Positive Rate = False Negative Rate
    Lower EER = better model.
    """
    fnr = 1 - tpr
    abs_diffs = np.abs(fpr - fnr)
    idx = np.argmin(abs_diffs)
    eer = (fpr[idx] + fnr[idx]) / 2
    return eer


def evaluate_model(model, test_loader, device, save_dir='logs'):
    """
    Full evaluation: accuracy, AUC, EER, confusion matrix.
    """
    from sklearn.metrics import roc_curve
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # Fake probability
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Core metrics
    accuracy = accuracy_score(all_labels, all_preds)
    auc      = roc_auc_score(all_labels, all_probs)
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    eer      = compute_eer(fpr, tpr)

    print("\n" + "="*55)
    print("  IMAGE MODEL EVALUATION RESULTS")
    print("="*55)
    print(f"  Accuracy  : {accuracy*100:.2f}%")
    print(f"  AUC-ROC   : {auc:.4f}")
    print(f"  EER       : {eer*100:.2f}%  (lower is better)")
    print("="*55)
    print("\nClassification Report:")
    print(classification_report(
        all_labels, all_preds,
        target_names=['Real', 'Fake']
    ))

    # Plot confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Confusion matrix plot
    im = axes[0].imshow(cm, cmap='Blues')
    axes[0].set_title('Confusion Matrix', fontsize=14)
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(['Real', 'Fake'])
    axes[0].set_yticklabels(['Real', 'Fake'])
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm[i, j]),
                        ha='center', va='center',
                        fontsize=16, fontweight='bold')

    # ROC curve plot
    axes[1].plot(fpr, tpr, 'b-', linewidth=2,
                label=f'ROC (AUC={auc:.3f})')
    axes[1].plot([0,1],[0,1],'r--', label='Random')
    axes[1].scatter(fpr[np.argmin(np.abs(fpr-(1-tpr)))],
                   tpr[np.argmin(np.abs(fpr-(1-tpr)))],
                   color='red', s=100, zorder=5,
                   label=f'EER={eer*100:.1f}%')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = save_dir / 'image_model_evaluation.png'
    plt.savefig(str(plot_path), dpi=150, bbox_inches='tight')
    plt.close()

    # Save metrics
    metrics = {
        'accuracy': float(accuracy),
        'auc': float(auc),
        'eer': float(eer)
    }
    with open(save_dir / 'image_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Evaluation plot saved to {plot_path}")
    return metrics


def plot_training_history(history_path: str, save_dir='logs'):
    """Plot loss and accuracy curves from training history."""
    with open(history_path) as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)

    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Train')
    axes[0].plot(epochs, history['val_loss'],   'r-o', label='Val')
    axes[0].set_title('Loss Curve')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history['train_acc'], 'b-o', label='Train')
    axes[1].plot(epochs, history['val_acc'],   'r-o', label='Val')
    axes[1].set_title('Accuracy Curve')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])

    plt.tight_layout()
    save_path = Path(save_dir) / 'training_curves.png'
    plt.savefig(str(save_path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {save_path}")