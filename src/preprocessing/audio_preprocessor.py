import numpy as np
import librosa
import librosa.display
from pathlib import Path
from tqdm import tqdm
import logging
import yaml
import torch

logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """
    Converts raw audio (.wav) → Mel spectrograms → saved as .npy
    These spectrograms are treated as images by the audio CNN.

    Why Mel spectrograms?
    - Humans perceive pitch on a mel (logarithmic) scale
    - Fake audio shows artifacts in frequency patterns
    - CNNs can detect these patterns visually in spectrograms
    """

    def __init__(self, config: dict):
        self.config = config
        self.sample_rate = config['data']['sample_rate']   # 16000 Hz
        self.n_mels = config['data']['n_mels']             # 128 mel bands
        self.hop_length = config['data']['hop_length']     # 512 samples
        self.duration = 4.0   # seconds per clip
        self.n_fft = 1024

        self.output_dir = Path(config['data']['processed_dir']) / 'spectrograms'
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def audio_to_melspectrogram(self, audio_path: str):
        """
        Load audio → compute mel spectrogram → normalize.
        Returns numpy array of shape (n_mels, time_steps).
        """
        # Load and resample audio
        y, sr = librosa.load(
            audio_path,
            sr=self.sample_rate,
            duration=self.duration,
            mono=True
        )

        # Pad if audio is shorter than duration
        target_length = int(self.sample_rate * self.duration)
        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)))

        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=y,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            fmax=8000
        )

        # Convert to log scale (decibels) — more perceptually meaningful
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Normalize to [0, 1]
        mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (
            mel_spec_db.max() - mel_spec_db.min() + 1e-8
        )

        return mel_spec_norm.astype(np.float32)

    def process_file(self, audio_path: Path, label: str):
        """Process a single audio file → save spectrogram."""
        out_dir = self.output_dir / label
        out_dir.mkdir(parents=True, exist_ok=True)

        out_path = out_dir / (audio_path.stem + '.npy')
        if out_path.exists():
            return True  # Skip already processed

        try:
            spec = self.audio_to_melspectrogram(str(audio_path))
            np.save(str(out_path), spec)
            return True
        except Exception as e:
            logger.warning(f"Failed {audio_path.name}: {e}")
            return False

    def run(self, max_files=None):
        """Process all audio in real/ and fake/ directories."""
        logger.info("="*50)
        logger.info("Starting Audio Preprocessing")
        logger.info("="*50)

        raw_dir = Path(self.config['data']['raw_audio_dir'])
        audio_extensions = ['.wav', '.flac', '.mp3']

        for label in ['real', 'fake']:
            audio_dir = raw_dir / label
            if not audio_dir.exists():
                logger.warning(f"Audio dir not found: {audio_dir} — skipping")
                continue

            files = []
            for ext in audio_extensions:
                files.extend(audio_dir.glob(f'*{ext}'))

            if max_files:
                files = files[:max_files]

            logger.info(f"Processing {len(files)} {label} audio files...")
            success = 0

            for audio_path in tqdm(files, desc=f"Audio ({label})"):
                if self.process_file(audio_path, label):
                    success += 1

            logger.info(f"{label}: {success}/{len(files)} processed")

        logger.info("Audio preprocessing complete!")

    def get_spectrogram_tensor(self, audio_path: str):
        """
        For inference: load audio → spectrogram → 3-channel tensor.
        Replicates the single channel 3x to match CNN input format.
        """
        spec = self.audio_to_melspectrogram(audio_path)
        # Stack to 3 channels: (3, n_mels, time)
        spec_3ch = np.stack([spec, spec, spec], axis=0)
        return torch.tensor(spec_3ch, dtype=torch.float32)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    preprocessor = AudioPreprocessor(config)

    # Test with a dummy signal
    dummy_audio = np.random.randn(16000 * 4).astype(np.float32)
    import tempfile, soundfile as sf
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        sf.write(tmp.name, dummy_audio, 16000)
        spec = preprocessor.audio_to_melspectrogram(tmp.name)
        print(f"Spectrogram shape: {spec.shape}")
        print(f"Value range: [{spec.min():.3f}, {spec.max():.3f}]")

    print("Audio preprocessor test PASSED!")