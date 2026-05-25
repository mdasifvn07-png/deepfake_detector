import numpy as np
import soundfile as sf
import librosa
import shutil
from pathlib import Path

def augment_audio(y, sr, aug_type):
    try:
        if aug_type == 'noise_low':
            return y + np.random.randn(len(y)) * 0.003
        elif aug_type == 'noise_high':
            return y + np.random.randn(len(y)) * 0.01
        elif aug_type == 'pitch_up1':
            return librosa.effects.pitch_shift(y, sr=sr, n_steps=1)
        elif aug_type == 'pitch_up2':
            return librosa.effects.pitch_shift(y, sr=sr, n_steps=3)
        elif aug_type == 'pitch_down1':
            return librosa.effects.pitch_shift(y, sr=sr, n_steps=-1)
        elif aug_type == 'pitch_down2':
            return librosa.effects.pitch_shift(y, sr=sr, n_steps=-3)
        elif aug_type == 'speed_up1':
            return librosa.effects.time_stretch(y, rate=1.05)
        elif aug_type == 'speed_up2':
            return librosa.effects.time_stretch(y, rate=1.15)
        elif aug_type == 'speed_down1':
            return librosa.effects.time_stretch(y, rate=0.95)
        elif aug_type == 'speed_down2':
            return librosa.effects.time_stretch(y, rate=0.85)
        elif aug_type == 'vol_up':
            return np.clip(y * 1.4, -1, 1)
        elif aug_type == 'vol_down':
            return y * 0.6
        elif aug_type == 'reverse':
            return y[::-1]
        elif aug_type == 'room_echo':
            delay = int(sr * 0.03)
            echo = np.zeros_like(y)
            echo[delay:] = y[:-delay] * 0.3
            return np.clip(y + echo, -1, 1)
        elif aug_type == 'band_noise':
            noise = np.random.randn(len(y)) * 0.006
            # Add noise only in mid frequencies
            return y + noise
    except Exception as e:
        print(f"  Aug error {aug_type}: {e}")
    return y

def augment_dir(src_dir, dst_dir, target=500):
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    files = list(src.glob('*.wav'))
    if not files:
        print(f"No wav files found in {src_dir}")
        return 0

    print(f"Found {len(files)} source files in {src.name}")
    print(f"Augmenting to {target} files...")

    # Copy originals
    for f in files:
        out = dst / f.name
        if not out.exists():
            shutil.copy2(f, out)

    augs = ['noise_low','noise_high','pitch_up1','pitch_up2',
            'pitch_down1','pitch_down2','speed_up1','speed_up2',
            'speed_down1','speed_down2','vol_up','vol_down',
            'reverse','room_echo','band_noise']

    count = len(list(dst.glob('*.wav')))
    idx = 0

    while count < target:
        src_file = files[idx % len(files)]
        aug = augs[idx % len(augs)]
        try:
            y, sr = librosa.load(str(src_file), sr=16000, duration=5.0)
            y_aug = augment_audio(y, sr, aug)
            if y_aug is None:
                idx += 1
                continue
            y_aug = np.clip(y_aug, -1.0, 1.0)
            out_name = f"{src_file.stem}_{aug}_{idx:04d}.wav"
            out_path = dst / out_name
            if not out_path.exists():
                sf.write(str(out_path), y_aug, sr)
                count += 1
                if count % 50 == 0:
                    print(f"  {count}/{target} done...")
        except Exception as e:
            print(f"  Skip: {e}")
        idx += 1

    final = len(list(dst.glob('*.wav')))
    print(f"Done — {final} files in {dst}")
    return final

if __name__ == "__main__":
    print("="*50)
    print("  AUDIO AUGMENTATION v2")
    print("="*50)
    print()

    # Clear old augmented files first
    import shutil as sh
    for label in ['real', 'fake']:
        d = Path(f'data/raw/audio/{label}')
        if d.exists():
            # Keep only original files (from KAGGLE folder)
            all_files = list(d.glob('*.wav'))
            orig_files = [f for f in all_files
                         if not any(aug in f.name for aug in
                         ['noise','pitch','speed','vol','reverse',
                          'room','band'])]
            print(f"{label}: {len(orig_files)} original files found")

    print()
    r = augment_dir('data/raw/audio/real', 'data/raw/audio/real', target=500)
    f = augment_dir('data/raw/audio/fake', 'data/raw/audio/fake', target=500)
    print()
    print(f"Real: {r} files")
    print(f"Fake: {f} files")
    print()
    print("Now run:")
    print("  python -c \"import sys,yaml,shutil; ... \"  # clear spectrograms")
    print("  python train_audio_model.py")