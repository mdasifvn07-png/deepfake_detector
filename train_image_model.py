import yaml
import logging
import sys
from pathlib import Path

sys.path.insert(0, '.')
Path('logs').mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/image_training.log'),
        logging.StreamHandler()
    ]
)

with open('config.yaml', 'r', encoding='utf-8') as cf:
    config = yaml.safe_load(cf)

from src.image_model.train_image import ImageTrainer

trainer = ImageTrainer(config)
model, history = trainer.run()
