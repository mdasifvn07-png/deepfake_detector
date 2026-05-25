import torch
import yaml
import logging
from pathlib import Path

Path("logs").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def check_environment():
    logger.info("=" * 55)
    logger.info("  MULTIMODAL DEEPFAKE DETECTOR - System Check")
    logger.info("=" * 55)
    logger.info(f"PyTorch version : {torch.__version__}")
    if torch.cuda.is_available():
        logger.info(f"GPU detected    : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"VRAM            : {vram:.1f} GB")
    else:
        logger.warning("No GPU - CPU mode")
    import cv2
    logger.info(f"OpenCV version  : {cv2.__version__}")
    import librosa
    logger.info(f"Librosa version : {librosa.__version__}")
    import transformers
    logger.info(f"Transformers    : {transformers.__version__}")
    dirs = [
        "data/raw/video/real","data/raw/video/fake",
        "data/raw/audio/real","data/raw/audio/fake",
        "data/raw/images/real","data/raw/images/fake",
        "data/processed/frames","data/processed/faces",
        "data/processed/spectrograms",
        "models/checkpoints","models/final","logs"
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info("All directories : OK")
    logger.info("=" * 55)
    logger.info("Environment check PASSED - ready to build!")
    logger.info("=" * 55)

if __name__ == "__main__":
    config = load_config()
    check_environment()
    logger.info(f"Project: {config['project']['name']} v{config['project']['version']}")
