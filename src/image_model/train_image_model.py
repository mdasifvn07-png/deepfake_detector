import yaml
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/image_training.log"),
        logging.StreamHandler()
    ]
)

sys.path.insert(0, ".")

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

from src.image_model.train_image import ImageTrainer

trainer = ImageTrainer(config)
model, history = trainer.run()