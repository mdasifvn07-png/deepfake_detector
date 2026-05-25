import shutil
from pathlib import Path

def organize_kaggle_dataset(
    src="data/raw/images/real_vs_fake/real-vs-fake",
    dst="data/raw/images"
):
    src = Path(src)
    dst = Path(dst)

    if not src.exists():
        print(f"Source folder not found: {src}")
        print("Make sure the Kaggle dataset is downloaded and unzipped first.")
        return

    for split in ["train", "test", "valid"]:
        for label in ["real", "fake"]:
            src_folder = src / split / label
            dst_folder = dst / label
            dst_folder.mkdir(parents=True, exist_ok=True)
            if src_folder.exists():
                files = list(src_folder.glob("*.jpg")) + list(src_folder.glob("*.png"))
                for f in files:
                    shutil.copy2(f, dst_folder / f.name)
                print(f"Copied {len(files):>6} files  from {split}/{label}")

    real_count = len(list((dst/"real").glob("*")))
    fake_count = len(list((dst/"fake").glob("*")))
    print(f"\nDone! Real: {real_count}  Fake: {fake_count}")

if __name__ == "__main__":
    organize_kaggle_dataset()
