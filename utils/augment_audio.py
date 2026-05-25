import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
import shutil

def augment_audio(y, sr, aug_type):
    """Apply one augmentation to audio signal."""
    if aug_type == 'noise':
        noise = np.random.randn(len(y)) * 0.005
        return y + noise
    elif aug_type == 'pitch_up':
        return librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
    elif aug_type == 'pitch_down':
        return librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)
    elif aug_type == 'speed_up':
        return librosa.effects.time_stretch(y, rate=1.1)
    elif aug_type == 'speed_down':
        return librosa.effects.time_stretch(y, rate=0.9)
    elif aug_type == 'volume_up':
        return y * 1.3
    elif aug_type == 'volume_down':
        return y * 0.7
    elif aug_type == 'reverse':
        return y[::-1]
    return y

def augment_directory(src_dir, dst_dir, target_count=300):
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    files = list(src.glob('*.wav'))
    if not files:
        print(f"No wav files in {src_dir}")
        return 0

    print(f"Found {len(files)} files in {src.name} — augmenting to {target_count}...")

# Copy originals first (only if src and dst are different folders)
    if src.resolve() != dst.resolve():
        for f in files:
            shutil.copy2(f, dst / f.name)

    aug_types = ['noise','pitch_up','pitch_down','speed_up',
                 'speed_down','volume_up','volume_down','reverse']

    count = len(files)
    aug_idx = 0

    while count < target_count:
        src_file = files[aug_idx % len(files)]
        aug_type = aug_types[aug_idx % len(aug_types)]

        try:
            y, sr = librosa.load(str(src_file), sr=16000, duration=4.0)
            y_aug = augment_audio(y, sr, aug_type)
            y_aug = np.clip(y_aug, -1.0, 1.0)

            out_name = f"{src_file.stem}_{aug_type}_{aug_idx}.wav"
            sf.write(str(dst / out_name), y_aug, sr)
            count += 1
        except Exception as e:
            print(f"Skip {src_file.name}: {e}")

        aug_idx += 1

    print(f"Done — {count} files in {dst}")
    return count

if __name__ == "__main__":
    print("="*50)
    print("  AUDIO AUGMENTATION")
    print("="*50)

    real_count = augment_directory(
        "data/raw/audio/real",
        "data/raw/audio/real",
        target_count=300
    )
    fake_count = augment_directory(
        "data/raw/audio/fake",
        "data/raw/audio/fake",
        target_count=300
    )

    print()
    print(f"Real audio files: {real_count}")
    print(f"Fake audio files: {fake_count}")
    print("Augmentation complete!")
    print()
    print("Now run: python train_audio_model.py")