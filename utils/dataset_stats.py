from pathlib import Path


def dataset_report():
    print("\n" + "="*55)
    print("  DATASET READINESS REPORT")
    print("="*55)

    checks = {
        "Images - real": "data/raw/images/real",
        "Images - fake": "data/raw/images/fake",
        "Video  - real": "data/raw/video/real",
        "Video  - fake": "data/raw/video/fake",
        "Audio  - real": "data/raw/audio/real",
        "Audio  - fake": "data/raw/audio/fake",
    }

    extensions = {
        "Images": [".jpg", ".jpeg", ".png"],
        "Video":  [".mp4", ".avi", ".mov", ".jpg", ".jpeg", ".png"],
        "Audio":  [".wav", ".flac", ".mp3"],
    }

    total_files = 0
    total_size_mb = 0
    ready_count = 0

    for name, path_str in checks.items():
        path = Path(path_str)
        modality = name.split()[0]
        exts = extensions.get(modality, [])

        if not path.exists():
            print(f"  {name:<22} : MISSING folder")
            continue

        files = []
        for ext in exts:
            files.extend(path.glob(f"*{ext}"))

        count = len(files)
        size_mb = sum(f.stat().st_size for f in files) / 1e6
        status = "READY" if count > 0 else "EMPTY"
        if count > 0:
            ready_count += 1

        print(f"  {name:<22} : {count:>6} files  {size_mb:>8.1f} MB  [{status}]")
        total_files += count
        total_size_mb += size_mb

    print("-"*55)
    print(f"  Total files          : {total_files}")
    print(f"  Total size           : {total_size_mb/1024:.2f} GB")
    print(f"  Modalities ready     : {ready_count}/6")
    if ready_count >= 2:
        print("\n  STATUS: Enough data to begin training!")
    else:
        print("\n  STATUS: Need at least images/real + images/fake to start.")
    print("="*55 + "\n")


if __name__ == "__main__":
    dataset_report()