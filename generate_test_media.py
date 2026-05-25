import cv2
import numpy as np
import os
import soundfile as sf
from pathlib import Path

Path("data/test_videos/real").mkdir(parents=True, exist_ok=True)
Path("data/test_videos/fake").mkdir(parents=True, exist_ok=True)
Path("data/test_audio/real").mkdir(parents=True, exist_ok=True)
Path("data/test_audio/fake").mkdir(parents=True, exist_ok=True)

W, H, FPS, SECS = 224, 224, 25, 4
FRAMES = FPS * SECS
SR = 16000
SAMPLES = SR * SECS

print("Generating test videos and audio...")

# ── Real Video 1 — Smooth natural face-like motion ───────────────
out = cv2.VideoWriter(
    "data/test_videos/real/real_video_1.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H)
)
for i in range(FRAMES):
    frame = np.ones((H, W, 3), dtype=np.uint8) * 200
    t = i / FRAMES
    # Natural skin-tone face oval
    cx, cy = W//2 + int(5*np.sin(2*np.pi*t*0.8)), H//2
    cv2.ellipse(frame, (cx,cy), (70,90), 0, 0, 360, (210,180,140), -1)
    # Eyes with natural blink
    blink = max(0, int(8 * abs(np.sin(np.pi*t*3.2 + 0.3))))
    cv2.ellipse(frame, (cx-25, cy-20), (12, blink+2), 0, 0, 360, (60,40,20), -1)
    cv2.ellipse(frame, (cx+25, cy-20), (12, blink+2), 0, 0, 360, (60,40,20), -1)
    # Mouth with natural variation
    mouth_open = max(1, int(6*abs(np.sin(np.pi*t*4.5))))
    cv2.ellipse(frame, (cx, cy+35), (18, mouth_open), 0, 0, 360, (160,100,100), -1)
    # Hair
    cv2.ellipse(frame, (cx,cy-60), (72,45), 0, 0, 180, (80,50,30), -1)
    # Natural noise
    noise = np.random.randint(0, 12, frame.shape, dtype=np.uint8)
    frame = cv2.add(frame, noise)
    out.write(frame)
out.release()
print("real_video_1.mp4 done")

# ── Real Video 2 — Different lighting, side angle ────────────────
out = cv2.VideoWriter(
    "data/test_videos/real/real_video_2.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H)
)
for i in range(FRAMES):
    frame = np.ones((H, W, 3), dtype=np.uint8) * 180
    t = i / FRAMES
    cx = W//2 + int(8*np.sin(2*np.pi*t*0.6))
    cy = H//2 + int(3*np.cos(2*np.pi*t*0.6))
    cv2.ellipse(frame, (cx,cy), (65,85), 0, 0, 360, (200,165,130), -1)
    blink = max(0, int(7*abs(np.sin(np.pi*t*2.8))))
    cv2.ellipse(frame, (cx-22,cy-18), (11,blink+2), 0, 0, 360, (50,35,20), -1)
    cv2.ellipse(frame, (cx+22,cy-18), (11,blink+2), 0, 0, 360, (50,35,20), -1)
    mouth = max(1, int(5*abs(np.sin(np.pi*t*3.8))))
    cv2.ellipse(frame, (cx,cy+32), (16,mouth), 0, 0, 360, (155,95,95), -1)
    cv2.ellipse(frame, (cx,cy-55), (67,42), 0, 0, 180, (70,45,25), -1)
    noise = np.random.randint(0, 15, frame.shape, dtype=np.uint8)
    frame = cv2.add(frame, noise)
    out.write(frame)
out.release()
print("real_video_2.mp4 done")

# ── Real Video 3 — Different person, darker skin ─────────────────
out = cv2.VideoWriter(
    "data/test_videos/real/real_video_3.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H)
)
for i in range(FRAMES):
    frame = np.ones((H, W, 3), dtype=np.uint8) * 160
    t = i / FRAMES
    cx = W//2 + int(4*np.sin(2*np.pi*t))
    cy = H//2
    cv2.ellipse(frame, (cx,cy), (68,88), 0, 0, 360, (140,100,70), -1)
    blink = max(0, int(9*abs(np.sin(np.pi*t*3.5))))
    cv2.ellipse(frame, (cx-24,cy-20), (12,blink+2), 0, 0, 360, (40,25,15), -1)
    cv2.ellipse(frame, (cx+24,cy-20), (12,blink+2), 0, 0, 360, (40,25,15), -1)
    mouth = max(1, int(7*abs(np.sin(np.pi*t*5.1))))
    cv2.ellipse(frame, (cx,cy+33), (17,mouth), 0, 0, 360, (120,70,70), -1)
    cv2.ellipse(frame, (cx,cy-58), (70,44), 0, 0, 180, (60,40,20), -1)
    noise = np.random.randint(0, 10, frame.shape, dtype=np.uint8)
    frame = cv2.add(frame, noise)
    out.write(frame)
out.release()
print("real_video_3.mp4 done")

# ── Fake Video 1 — Flickering boundary artifacts ─────────────────
out = cv2.VideoWriter(
    "data/test_videos/fake/fake_video_1.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H)
)
for i in range(FRAMES):
    frame = np.ones((H, W, 3), dtype=np.uint8) * 195
    t = i / FRAMES
    cx, cy = W//2, H//2
    cv2.ellipse(frame, (cx,cy), (70,90), 0, 0, 360, (215,185,148), -1)
    # GAN artifact: unnaturally consistent blink (too regular)
    blink = max(1, int(8*abs(np.sin(np.pi*t*3.0))))
    cv2.ellipse(frame, (cx-25,cy-20), (12,blink), 0, 0, 360, (55,38,22), -1)
    cv2.ellipse(frame, (cx+25,cy-20), (12,blink), 0, 0, 360, (55,38,22), -1)
    # Flickering boundary artifact (key deepfake signature)
    if i % 3 == 0:
        flicker_radius = 72 + np.random.randint(-3, 4)
        cv2.ellipse(frame, (cx,cy), (flicker_radius,92), 0, 0, 360,
                   (215,185,148), 2)
    # Overly smooth skin (no noise = GAN artifact)
    mouth = max(1, int(5*abs(np.sin(np.pi*t*3.0))))
    cv2.ellipse(frame, (cx,cy+34), (17,mouth), 0, 0, 360, (165,105,105), -1)
    cv2.ellipse(frame, (cx,cy-60), (72,46), 0, 0, 180, (80,52,32), -1)
    # Very minimal noise (GAN faces are too smooth)
    noise = np.random.randint(0, 3, frame.shape, dtype=np.uint8)
    frame = cv2.add(frame, noise)
    out.write(frame)
out.release()
print("fake_video_1.mp4 done")

# ── Fake Video 2 — Inconsistent lighting per frame ───────────────
out = cv2.VideoWriter(
    "data/test_videos/fake/fake_video_2.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H)
)
for i in range(FRAMES):
    # Inconsistent background brightness (deepfake artifact)
    bg = 190 + int(20*np.sin(np.pi*i*0.3))
    frame = np.ones((H, W, 3), dtype=np.uint8) * bg
    t = i / FRAMES
    cx, cy = W//2, H//2
    # Face brightness inconsistent with background
    face_bright = 210 + int(15*np.cos(np.pi*i*0.5))
    face_color = (face_bright, int(face_bright*0.87), int(face_bright*0.7))
    cv2.ellipse(frame, (cx,cy), (68,88), 0, 0, 360, face_color, -1)
    blink = max(1, int(8*abs(np.sin(np.pi*t*3.0))))
    cv2.ellipse(frame, (cx-24,cy-19), (11,blink), 0, 0, 360, (52,36,20), -1)
    cv2.ellipse(frame, (cx+24,cy-19), (11,blink), 0, 0, 360, (52,36,20), -1)
    mouth = max(1, int(5*abs(np.sin(np.pi*t*3.0))))
    cv2.ellipse(frame, (cx,cy+33), (16,mouth), 0, 0, 360, (160,100,100), -1)
    cv2.ellipse(frame, (cx,cy-58), (70,44), 0, 0, 180, (78,50,30), -1)
    noise = np.random.randint(0, 4, frame.shape, dtype=np.uint8)
    frame = cv2.add(frame, noise)
    out.write(frame)
out.release()
print("fake_video_2.mp4 done")

# ── Fake Video 3 — Unnatural head pose changes ───────────────────
out = cv2.VideoWriter(
    "data/test_videos/fake/fake_video_3.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H)
)
for i in range(FRAMES):
    frame = np.ones((H, W, 3), dtype=np.uint8) * 185
    t = i / FRAMES
    # Unnatural jerky head movement (deepfake artifact)
    jerk = int(12 * np.sign(np.sin(np.pi*i*0.7)) * (i%5==0))
    cx = W//2 + jerk
    cy = H//2 + int(2*np.sin(np.pi*t*10))
    cv2.ellipse(frame, (cx,cy), (69,89), 0, 0, 360, (212,182,144), -1)
    blink = max(1, int(8*abs(np.sin(np.pi*t*3.0))))
    cv2.ellipse(frame, (cx-25,cy-20), (12,blink), 0, 0, 360, (54,37,21), -1)
    cv2.ellipse(frame, (cx+25,cy-20), (12,blink), 0, 0, 360, (54,37,21), -1)
    mouth = max(1, int(5*abs(np.sin(np.pi*t*3.0))))
    cv2.ellipse(frame, (cx,cy+34), (17,mouth), 0, 0, 360, (162,102,102), -1)
    cv2.ellipse(frame, (cx,cy-59), (71,45), 0, 0, 180, (79,51,31), -1)
    noise = np.random.randint(0, 4, frame.shape, dtype=np.uint8)
    frame = cv2.add(frame, noise)
    out.write(frame)
out.release()
print("fake_video_3.mp4 done")

print()
print("Generating test audio...")

# ── Real Audio 1 — Natural speech formants with irregularity ─────
t = np.linspace(0, SECS, SAMPLES)
# Natural speech: multiple harmonics + breath noise + irregular rhythm
f0 = 140  # male voice fundamental
harmonics = sum(
    (1/k) * np.sin(2*np.pi*f0*k*t + np.random.uniform(0, 0.3))
    for k in range(1, 9)
)
# Add breath noise between words
breath = 0.08 * np.random.randn(SAMPLES)
# Add natural pitch variation
pitch_var = np.sin(2*np.pi*0.3*t) * 0.15
signal = (harmonics * (1 + pitch_var) + breath) * 0.3
# Add natural amplitude envelope (words)
for word_start in [0.2, 0.8, 1.4, 2.0, 2.6, 3.2]:
    word_len = int(SR * 0.4)
    start = int(word_start * SR)
    end = min(start + word_len, SAMPLES)
    envelope = np.hanning(end - start)
    signal[start:end] += envelope * 0.2 * np.random.randn(end - start)
signal = np.clip(signal / np.max(np.abs(signal)) * 0.8, -1, 1)
sf.write("data/test_audio/real/real_audio_1.wav", signal, SR)
print("real_audio_1.wav done")

# ── Real Audio 2 — Female voice different pitch ───────────────────
t = np.linspace(0, SECS, SAMPLES)
f0 = 220  # female voice fundamental
harmonics = sum(
    (1/k) * np.sin(2*np.pi*f0*k*t + np.random.uniform(0, 0.4))
    for k in range(1, 10)
)
breath = 0.1 * np.random.randn(SAMPLES)
pitch_var = np.sin(2*np.pi*0.4*t + 0.5) * 0.2
signal = (harmonics * (1 + pitch_var) + breath) * 0.28
for word_start in [0.15, 0.7, 1.3, 1.9, 2.5, 3.1, 3.6]:
    word_len = int(SR * 0.35)
    start = int(word_start * SR)
    end = min(start + word_len, SAMPLES)
    envelope = np.hanning(end - start)
    signal[start:end] += envelope * 0.18 * np.random.randn(end - start)
signal = np.clip(signal / np.max(np.abs(signal)) * 0.8, -1, 1)
sf.write("data/test_audio/real/real_audio_2.wav", signal, SR)
print("real_audio_2.wav done")

# ── Real Audio 3 — With natural background noise ──────────────────
t = np.linspace(0, SECS, SAMPLES)
f0 = 165
harmonics = sum(
    (1/k) * np.sin(2*np.pi*f0*k*t + np.random.uniform(0, 0.5))
    for k in range(1, 8)
)
breath = 0.12 * np.random.randn(SAMPLES)
# Room noise
room_noise = 0.05 * np.random.randn(SAMPLES)
pitch_var = np.sin(2*np.pi*0.25*t) * 0.12
signal = (harmonics * (1 + pitch_var) + breath + room_noise) * 0.3
signal = np.clip(signal / np.max(np.abs(signal)) * 0.8, -1, 1)
sf.write("data/test_audio/real/real_audio_3.wav", signal, SR)
print("real_audio_3.wav done")

# ── Fake Audio 1 — TTS artifact: perfectly regular, no breath ─────
t = np.linspace(0, SECS, SAMPLES)
f0 = 145
# TTS: overly regular harmonics, no randomness
harmonics = sum(
    (1/k) * np.sin(2*np.pi*f0*k*t)  # no random phase = TTS artifact
    for k in range(1, 12)
)
# No breath sounds between words (TTS artifact)
# Very uniform amplitude
envelope = 0.5 + 0.5*np.sin(np.pi*t/SECS)
signal = harmonics * envelope * 0.32
# Minimal noise (TTS is too clean)
signal += 0.005 * np.random.randn(SAMPLES)
signal = np.clip(signal / np.max(np.abs(signal)) * 0.8, -1, 1)
sf.write("data/test_audio/fake/fake_audio_1.wav", signal, SR)
print("fake_audio_1.wav done")

# ── Fake Audio 2 — Vocoder artifact: buzzy harmonic structure ─────
t = np.linspace(0, SECS, SAMPLES)
f0 = 155
# Vocoder: mechanical harmonic spacing
harmonics = sum(
    (1/k**0.7) * np.sin(2*np.pi*f0*k*t)  # unnatural harmonic decay
    for k in range(1, 20)
)
# Vocoder phase artifact
phase_artifact = 0.3 * np.sin(2*np.pi*f0*2.5*t)
signal = (harmonics + phase_artifact) * 0.25
# Suspiciously clean frequency bands
signal += 0.003 * np.random.randn(SAMPLES)
signal = np.clip(signal / np.max(np.abs(signal)) * 0.8, -1, 1)
sf.write("data/test_audio/fake/fake_audio_2.wav", signal, SR)
print("fake_audio_2.wav done")

# ── Fake Audio 3 — Neural TTS: smooth but unnatural transitions ───
t = np.linspace(0, SECS, SAMPLES)
f0 = 225
# Too-smooth pitch contour (neural TTS artifact)
pitch_contour = f0 * (1 + 0.08*np.sin(2*np.pi*0.5*t))
# Phase-coherent synthesis (TTS artifact)
harmonics = sum(
    (1/k) * np.sin(2*np.pi*pitch_contour*k/SR * np.arange(SAMPLES))
    for k in range(1, 10)
)
# Perfect word boundaries (too clean)
for seg in range(8):
    start = int(seg * SR * 0.5)
    end = min(start + int(SR*0.4), SAMPLES)
    win = np.hanning(end-start)
    harmonics[start:end] *= win
signal = harmonics * 0.3
signal += 0.004 * np.random.randn(SAMPLES)
signal = np.clip(signal / np.max(np.abs(signal)) * 0.8, -1, 1)
sf.write("data/test_audio/fake/fake_audio_3.wav", signal, SR)
print("fake_audio_3.wav done")

print()
print("="*50)
print("  ALL TEST MEDIA GENERATED!")
print("="*50)
print()
print("Videos saved to:")
print("  data/test_videos/real/  — 3 real videos")
print("  data/test_videos/fake/  — 3 fake videos")
print()
print("Audio saved to:")
print("  data/test_audio/real/   — 3 real audio files")
print("  data/test_audio/fake/   — 3 fake audio files")
print()
print("Now run: streamlit run app/streamlit_app.py")
print("Upload any file to test your detector!")