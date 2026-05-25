import shutil
from pathlib import Path

src = Path("data/raw/video")
real_dst = Path("data/raw/video/real")
fake_dst = Path("data/raw/video/fake")
real_dst.mkdir(exist_ok=True)
fake_dst.mkdir(exist_ok=True)

# Move files — adjust folder names based on what Kaggle downloaded
for folder in src.iterdir():
    if folder.is_dir() and folder.name not in ["real", "fake"]:
        name = folder.name.lower()
        if "real" in name or "original" in name:
            for f in folder.glob("*.mp4"):
                shutil.copy2(f, real_dst / f.name)
            print(f"Copied real videos from {folder.name}")
        elif "fake" in name or "deep" in name or "manipulated" in name:
            for f in folder.glob("*.mp4"):
                shutil.copy2(f, fake_dst / f.name)
            print(f"Copied fake videos from {folder.name}")

real_count = len(list(real_dst.glob("*.mp4")))
fake_count = len(list(fake_dst.glob("*.mp4")))
print(f"\nReal videos: {real_count}")
print(f"Fake videos: {fake_count}")