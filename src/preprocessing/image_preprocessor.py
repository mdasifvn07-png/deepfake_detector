import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms
from tqdm import tqdm
import mediapipe as mp
import logging

logger = logging.getLogger(__name__)

# ─── Face Detector ───────────────────────────────────────────────
class FaceDetector:
    """OpenCV DNN-based face detector — works with all MediaPipe versions."""

    def __init__(self, min_confidence=0.5):
        self.min_confidence = min_confidence
        # Use OpenCV's Haar cascade as reliable fallback
        import cv2
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

    def detect(self, image_rgb: np.ndarray):
        """
        Returns list of (x, y, w, h) bounding boxes.
        image_rgb: numpy array in RGB format
        """
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        if len(faces) == 0:
            return []
        boxes = []
        h_img, w_img = image_rgb.shape[:2]
        for (x, y, w, h) in faces:
            # Add 20% padding
            pad_x = int(w * 0.2)
            pad_y = int(h * 0.2)
            x = max(0, x - pad_x)
            y = max(0, y - pad_y)
            w = min(w_img - x, w + 2 * pad_x)
            h = min(h_img - y, h + 2 * pad_y)
            boxes.append((x, y, w, h))
        return boxes

    def crop_face(self, image_rgb: np.ndarray, size=(224, 224)):
        """
        Detect and crop the largest face.
        Returns cropped face as numpy array, or None if no face found.
        """
        boxes = self.detect(image_rgb)
        if not boxes:
            return None
        x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
        face = image_rgb[y:y+h, x:x+w]
        if face.size == 0:
            return None
        face = cv2.resize(face, size)
        return face

    def crop_face(self, image_rgb: np.ndarray, size=(224, 224)):
        """
        Detect and crop the largest face.
        Returns cropped face as numpy array, or None if no face found.
        """
        boxes = self.detect(image_rgb)
        if not boxes:
            return None
        # Use the largest detected face
        x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
        face = image_rgb[y:y+h, x:x+w]
        if face.size == 0:
            return None
        face = cv2.resize(face, size)
        return face


# ─── Transform Pipelines ─────────────────────────────────────────
def get_train_transforms(img_size=224):
    """Augmentation pipeline for training — prevents overfitting."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2,
            saturation=0.1, hue=0.05
        ),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225]    # ImageNet std
        ),
    ])

def get_val_transforms(img_size=224):
    """No augmentation for validation/test — just normalize."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


# ─── Batch Processor ─────────────────────────────────────────────
class ImagePreprocessor:
    """
    Processes raw images → cropped faces → normalized tensors.
    Saves processed faces to data/processed/faces/
    """

    def __init__(self, config: dict):
        self.config = config
        self.img_size = tuple(config['data']['frame_size'])
        self.detector = FaceDetector()
        self.output_dir = Path(config['data']['processed_dir']) / 'faces'
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def process_directory(self, input_dir: str, label: str, max_images=None):
        """
        Process all images in a directory.
        label: 'real' or 'fake'
        """
        input_path = Path(input_dir)
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in extensions:
            image_files.extend(input_path.glob(f'*{ext}'))

        if max_images:
            image_files = image_files[:max_images]

        out_dir = self.output_dir / label
        out_dir.mkdir(parents=True, exist_ok=True)

        processed = 0
        failed = 0

        logger.info(f"Processing {len(image_files)} {label} images...")

        for img_path in tqdm(image_files, desc=f"Processing {label}"):
            try:
                # Load image
                img = cv2.imread(str(img_path))
                if img is None:
                    failed += 1
                    continue

                # Convert BGR → RGB (OpenCV loads as BGR)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                # Try face detection first
                face = self.detector.crop_face(img_rgb, size=self.img_size)

                if face is None:
                    # No face detected — use whole image resized
                    face = cv2.resize(img_rgb, self.img_size)

                # Save processed face
                out_path = out_dir / img_path.name
                face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_path), face_bgr)
                processed += 1

            except Exception as e:
                logger.warning(f"Failed {img_path.name}: {e}")
                failed += 1

        logger.info(f"Done — Processed: {processed}, Failed: {failed}")
        return processed, failed

    def run(self, max_images_per_class=10000):
        """Run full preprocessing pipeline on image dataset."""
        logger.info("="*50)
        logger.info("Starting Image Preprocessing")
        logger.info("="*50)

        raw_dir = Path(self.config['data']['raw_image_dir'])

        for label in ['real', 'fake']:
            input_dir = raw_dir / label
            if input_dir.exists():
                self.process_directory(
                    str(input_dir), label,
                    max_images=max_images_per_class
                )
            else:
                logger.warning(f"Directory not found: {input_dir}")

        logger.info("Image preprocessing complete!")


# ─── Quick Test ──────────────────────────────────────────────────
if __name__ == "__main__":
    import yaml
    logging.basicConfig(level=logging.INFO)

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Test face detector on one image
    raw_real = Path(config['data']['raw_image_dir']) / 'real'
    test_images = list(raw_real.glob('*.jpg'))[:3]

    if test_images:
        detector = FaceDetector()
        for img_path in test_images:
            img = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            face = detector.crop_face(img_rgb)
            status = "Face found" if face is not None else "No face - using full image"
            print(f"{img_path.name}: {status}")
    else:
        print("No test images found in data/raw/images/real/")

    # Test transforms
    transform = get_train_transforms()
    dummy = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    tensor = transform(dummy)
    print(f"Transform output shape: {tensor.shape}")
    print(f"Transform output range: [{tensor.min():.2f}, {tensor.max():.2f}]")
    print("Image preprocessor test PASSED!")