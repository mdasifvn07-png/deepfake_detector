import torch
import torch.nn as nn
import timm
import logging

logger = logging.getLogger(__name__)


class CNNFeatureExtractor(nn.Module):
    """
    EfficientNet-B0 used as per-frame feature extractor.
    Lighter than B4 since we process 16 frames per video.
    Input:  (batch, 3, 224, 224)
    Output: (batch, 1280) feature vector
    """

    def __init__(self, pretrained=True):
        super(CNNFeatureExtractor, self).__init__()
        self.backbone = timm.create_model(
            'efficientnet_b0',
            pretrained=pretrained,
            num_classes=0,
            global_pool='avg'
        )
        self.feature_dim = self.backbone.num_features  # 1280

    def forward(self, x):
        return self.backbone(x)


class DeepfakeVideoDetector(nn.Module):
    """
    CNN-LSTM architecture for video deepfake detection.

    Architecture:
        For each frame:
            EfficientNet-B0 → 1280-dim feature vector

        All frame features stacked → sequence (batch, 16, 1280)
            ↓
        Bidirectional LSTM → captures forward + backward temporal patterns
            ↓
        Attention mechanism → focus on most suspicious frames
            ↓
        Classifier → Real / Fake

    Why Bidirectional LSTM?
        Forward LSTM: sees frame 1→16 (normal temporal order)
        Backward LSTM: sees frame 16→1 (catches reverse artifacts)
        Together they catch subtle inconsistencies missed by either alone.
    """

    def __init__(self, num_classes=2, hidden_size=512,
                 num_layers=2, dropout=0.3, pretrained=True):
        super(DeepfakeVideoDetector, self).__init__()

        # Per-frame CNN feature extractor
        self.cnn = CNNFeatureExtractor(pretrained=pretrained)
        self.feature_dim = self.cnn.feature_dim  # 1280

        # Project CNN features to LSTM input size
        self.feature_proj = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout)
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        lstm_output_size = hidden_size * 2  # bidirectional

        # Temporal attention — learns which frames are most suspicious
        self.attention = nn.Sequential(
            nn.Linear(lstm_output_size, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

        self.hidden_size = hidden_size
        self._log_info(num_classes)

    def _log_info(self, num_classes):
        logger.info("DeepfakeVideoDetector initialized")
        logger.info("Architecture: EfficientNet-B0 + BiLSTM + Attention")
        logger.info(f"Output classes: {num_classes}")

    def extract_frame_features(self, frames):
        """
        Extract CNN features from all frames efficiently.
        frames: (batch, num_frames, 3, 224, 224)
        returns: (batch, num_frames, feature_dim)
        """
        batch_size, num_frames, C, H, W = frames.shape

        # Reshape to process all frames at once
        frames_flat = frames.view(batch_size * num_frames, C, H, W)

        # Extract features for all frames
        features_flat = self.cnn(frames_flat)  # (B*T, 1280)

        # Reshape back to sequence
        features = features_flat.view(batch_size, num_frames, -1)
        return features

    def temporal_attention(self, lstm_output):
        """
        Compute attention weights over time steps.
        lstm_output: (batch, num_frames, hidden*2)
        returns: (batch, hidden*2) weighted sum
        """
        # Compute attention scores
        scores = self.attention(lstm_output)  # (batch, num_frames, 1)
        weights = torch.softmax(scores, dim=1)  # normalize over time

        # Weighted sum over time dimension
        context = (weights * lstm_output).sum(dim=1)  # (batch, hidden*2)
        return context, weights

    def forward(self, x):
        """
        Forward pass.
        Input:  x — (batch, num_frames, 3, 224, 224)
        Output: logits — (batch, 2)
        """
        # Step 1: Extract per-frame CNN features
        frame_features = self.extract_frame_features(x)

        # Step 2: Project features
        projected = self.feature_proj(
            frame_features.view(-1, self.feature_dim)
        ).view(frame_features.shape[0], frame_features.shape[1], -1)

        # Step 3: Pass through BiLSTM
        lstm_out, _ = self.lstm(projected)  # (batch, T, hidden*2)

        # Step 4: Apply temporal attention
        context, attention_weights = self.temporal_attention(lstm_out)

        # Step 5: Classify
        logits = self.classifier(context)  # (batch, 2)

        return logits

    def get_features(self, x):
        """Extract features for fusion layer."""
        batch_size, num_frames, C, H, W = x.shape
        frame_features = self.extract_frame_features(x)
        projected = self.feature_proj(
            frame_features.view(-1, self.feature_dim)
        ).view(batch_size, num_frames, -1)
        lstm_out, _ = self.lstm(projected)
        context, _ = self.temporal_attention(lstm_out)
        return context

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters()
                       if p.requires_grad)
        return total, trainable


def build_video_model(config: dict, device: str = 'cuda'):
    """Factory function to build and move video model to device."""
    model = DeepfakeVideoDetector(
        num_classes=config['model']['num_classes'],
        hidden_size=512,
        num_layers=2,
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

    model = build_video_model(config, device)

    # Test with dummy video input
    # Shape: (batch=2, frames=16, channels=3, H=224, W=224)
    dummy_video = torch.randn(2, 16, 3, 224, 224).to(device)

    with torch.no_grad():
        output = model(dummy_video)
        features = model.get_features(dummy_video)

    print(f"Input shape   : {dummy_video.shape}")
    print(f"Output shape  : {output.shape}")
    print(f"Feature shape : {features.shape}")

    total, trainable = model.count_parameters()
    print(f"Total params  : {total:,}")
    print(f"Trainable     : {trainable:,}")
    print("Video model test PASSED!")