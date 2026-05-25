import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging
import yaml

logger = logging.getLogger(__name__)


class VideoPreprocessor:
    """
    Extracts frames from videos, detects faces, saves as images.
    Input:  .mp4 / .avi videos in data/raw/video/real/ and /fake/
    Output: face frames in data/processed/frames/real/ and /fake/
    """

    def __init__(self, config: dict):
        self.config = config
        self.frames_per_video = config['data']['frames_per_video']
        self.img_size = tuple(config['data']['frame_size'])
        self.output_dir = Path(config['data']['processed_dir']) / 'frames'
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_frames(self, video_path: str, num_frames: int = 16):
        """
        Uniformly sample num_frames from a video.
        Returns list of numpy arrays (RGB frames).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning(f"Cannot open video: {video_path}")
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            return []

        # Uniformly sample frame indices
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        frames = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_resized = cv2.resize(frame_rgb, self.img_size)
                frames.append(frame_resized)

        cap.release()
        return frames

    def process_video(self, video_path: Path, label: str, video_idx: int):
        """Extract and save frames from a single video."""
        out_dir = self.output_dir / label / f"video_{video_idx:04d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        frames = self.extract_frames(
            str(video_path),
            num_frames=self.frames_per_video
        )

        if not frames:
            return 0

        for i, frame in enumerate(frames):
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out_path = out_dir / f"frame_{i:03d}.jpg"
            cv2.imwrite(str(out_path), frame_bgr,
                       [cv2.IMWRITE_JPEG_QUALITY, 95])

        return len(frames)

    def run(self, max_videos=None):
        """Process all videos in real/ and fake/ directories."""
        logger.info("="*50)
        logger.info("Starting Video Preprocessing")
        logger.info("="*50)

        raw_dir = Path(self.config['data']['raw_video_dir'])
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']

        for label in ['real', 'fake']:
            video_dir = raw_dir / label
            if not video_dir.exists():
                logger.warning(f"Video dir not found: {video_dir} — skipping")
                continue

            videos = []
            for ext in video_extensions:
                videos.extend(video_dir.glob(f'*{ext}'))

            if max_videos:
                videos = videos[:max_videos]

            logger.info(f"Processing {len(videos)} {label} videos...")
            total_frames = 0

            for idx, video_path in enumerate(
                tqdm(videos, desc=f"Videos ({label})")
            ):
                frames = self.process_video(video_path, label, idx)
                total_frames += frames

            logger.info(f"{label}: {total_frames} frames extracted")

        logger.info("Video preprocessing complete!")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    preprocessor = VideoPreprocessor(config)

    # Count available videos
    raw_dir = Path(config['data']['raw_video_dir'])
    for label in ['real', 'fake']:
        vid_dir = raw_dir / label
        if vid_dir.exists():
            vids = list(vid_dir.glob('*.mp4'))
            print(f"{label}: {len(vids)} videos found")
        else:
            print(f"{label}: directory not found (add videos later)")

    print("Video preprocessor ready!")