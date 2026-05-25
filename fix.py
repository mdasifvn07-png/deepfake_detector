with open("train_image_model.py", "w", encoding="utf-8") as f:
    lines = [
        "import yaml\n",
        "import logging\n",
        "import sys\n",
        "from pathlib import Path\n",
        "\n",
        "sys.path.insert(0, '.')\n",
        "Path('logs').mkdir(exist_ok=True)\n",
        "\n",
        "logging.basicConfig(\n",
        "    level=logging.INFO,\n",
        "    format='%(asctime)s - %(levelname)s - %(message)s',\n",
        "    handlers=[\n",
        "        logging.FileHandler('logs/image_training.log'),\n",
        "        logging.StreamHandler()\n",
        "    ]\n",
        ")\n",
        "\n",
        "if __name__ == '__main__':\n",
        "    with open('config.yaml', 'r', encoding='utf-8') as cf:\n",
        "        config = yaml.safe_load(cf)\n",
        "    from src.image_model.train_image import ImageTrainer\n",
        "    trainer = ImageTrainer(config)\n",
        "    model, history = trainer.run()\n",
    ]
    f.writelines(lines)

print("train_image_model.py updated!")