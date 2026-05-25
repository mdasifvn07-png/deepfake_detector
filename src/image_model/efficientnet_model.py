import torch
import torch.nn as nn
import timm
import logging

logger = logging.getLogger(__name__)


class DeepfakeImageDetector(nn.Module):
    """
    EfficientNet-B4 fine-tuned for deepfake detection.

    Architecture:
        EfficientNet-B4 backbone (pretrained on ImageNet)
        → Global Average Pooling
        → Dropout (0.3)
        → Custom classifier head
        → 2 outputs (Real / Fake)

    Why pretrained?
        ImageNet features (edges, textures, shapes) transfer well
        to detecting GAN artifacts and blending boundaries in fakes.
    """

    def __init__(self, num_classes=2, dropout=0.3, pretrained=True):
        super(DeepfakeImageDetector, self).__init__()

        # Load EfficientNet-B4 backbone from timm
        self.backbone = timm.create_model(
            'efficientnet_b4',
            pretrained=pretrained,
            num_classes=0,        # Remove original classifier
            global_pool='avg'     # Global average pooling
        )

        # Get feature dimension from backbone
        self.feature_dim = self.backbone.num_features  # 1792 for B4

        # Custom classification head
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(self.feature_dim),
            nn.Dropout(p=dropout),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes)
        )

        # Initialize classifier weights
        self._init_weights()

        logger.info(f"DeepfakeImageDetector initialized")
        logger.info(f"Backbone: EfficientNet-B4")
        logger.info(f"Feature dim: {self.feature_dim}")
        logger.info(f"Output classes: {num_classes}")

    def _init_weights(self):
        """Initialize classifier layer weights properly."""
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        """
        Forward pass.
        Input:  x — tensor of shape (batch, 3, 224, 224)
        Output: logits — tensor of shape (batch, 2)
        """
        features = self.backbone(x)      # (batch, 1792)
        logits = self.classifier(features)  # (batch, 2)
        return logits

    def get_features(self, x):
        """
        Extract features only — used for fusion layer.
        Returns: feature tensor (batch, 1792)
        """
        with torch.no_grad():
            features = self.backbone(x)
        return features

    def freeze_backbone(self):
        """Freeze backbone — only train classifier head."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        logger.info("Backbone frozen — training classifier head only")

    def unfreeze_backbone(self):
        """Unfreeze all layers for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("All layers unfrozen — full fine-tuning")

    def unfreeze_last_n_blocks(self, n=3):
        """
        Unfreeze only the last n blocks of EfficientNet.
        Good middle ground — faster than full fine-tuning.
        """
        self.freeze_backbone()
        blocks = list(self.backbone.blocks.children())
        for block in blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True
        logger.info(f"Last {n} backbone blocks unfrozen")

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters()
                       if p.requires_grad)
        return total, trainable


def build_model(config: dict, device: str = 'cuda'):
    """Factory function — builds and moves model to device."""
    model = DeepfakeImageDetector(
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
    print(f"Using device: {device}")

    # Build model
    model = build_model(config, device)

    # Test forward pass
    dummy_input = torch.randn(4, 3, 224, 224).to(device)
    with torch.no_grad():
        output = model(dummy_input)

    print(f"Input shape  : {dummy_input.shape}")
    print(f"Output shape : {output.shape}")
    print(f"Output sample: {output[0].cpu().numpy()}")

    # Test feature extraction
    features = model.get_features(dummy_input)
    print(f"Feature shape: {features.shape}")

    total, trainable = model.count_parameters()
    print(f"Total params    : {total:,}")
    print(f"Trainable params: {trainable:,}")
    print("EfficientNet model test PASSED!")