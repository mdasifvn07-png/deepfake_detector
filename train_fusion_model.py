import yaml
import logging
import sys
from pathlib import Path

sys.path.insert(0, ".")
Path("logs").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/fusion_training.log"),
        logging.StreamHandler()
    ]
)

if __name__ == "__main__":
    with open("config.yaml", "r", encoding="utf-8") as f:
        import yaml
        config = yaml.safe_load(f)
    from src.fusion.train_fusion import FusionTrainer
    trainer = FusionTrainer(config)
    model, history = trainer.run()