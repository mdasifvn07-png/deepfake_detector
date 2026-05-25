import shutil
from pathlib import Path

print("="*50)
print("  ORGANIZING FACEFORENSICS DATASET")
print("="*50)

src = Path("data/raw/video")
dst_real = Path("data/raw/video/real")
dst_fake = Path("data/raw/video/fake")
dst_real.mkdir(exist_ok=True)
dst_fake.mkdir(exist_ok=True)

real_count = 0
fake_count = 0

for folder in src.rglob("*"):
    if not folder.is_dir():
        continue
    if folder == dst_real or folder == dst_fake:
        continue

    name = folder.name.lower()
    path_str = str(folder).lower()

    is_real = any(w in name for w in [
        "real", "original", "authentic", "genuine", "pristine"
    ])
    is_fake = any(w in name for w in [
        "fake", "forged", "manipulated", "deepfake",
        "tampered", "altered", "synthesis", "neural"
    ])

    if not is_real and not is_fake:
        if "real" in path_str:
            is_real = True
        elif "fake" in path_str or "forged" in path_str:
            is_fake = True

    if is_real:
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            for f in folder.glob(ext):
                dst = dst_real / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)
                    real_count += 1
    elif is_fake:
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            for f in folder.glob(ext):
                dst = dst_fake / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)
                    fake_count += 1

print(f"Real frames copied: {real_count}")
print(f"Fake frames copied: {fake_count}")

# If nothing moved, show all folder names to debug
if real_count == 0 and fake_count == 0:
    print("\nNo files moved. Showing all folders found:")
    for folder in src.rglob("*"):
        if folder.is_dir() and folder != dst_real and folder != dst_fake:
            files = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))
            if files:
                print(f"  {folder.name} ({len(files)} files)")