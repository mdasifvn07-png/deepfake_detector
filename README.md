# Multimodal Deepfake Detection System

A final-year BTech AI & ML project implementing an industry-ready
deepfake detector using image, video, and audio analysis.

## Results

- Image Model (EfficientNet-B4): 99.85% accuracy
- Multimodal Fusion: 43.2M parameters
- Robust Model: FFT + spatial dual branch for cross-dataset generalization

## Architecture

- Image: EfficientNet-B4 (spatial) + FFT frequency branch
- Video: EfficientNet-B0 + Bidirectional LSTM + Attention
- Audio: EfficientNet-B0 on Mel Spectrograms
- Fusion: Late fusion MLP (4096 → 1024 → 512 → 2)
- XAI: Grad-CAM heatmaps

## Tech Stack

PyTorch, CUDA, timm, OpenCV, Librosa, MediaPipe,
Albumentations, Streamlit, Grad-CAM, scikit-learn

## Dataset

140,000 real and StyleGAN fake faces (Kaggle)

## Setup

```bash
py -3.10 -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## Run Demo

```bash
streamlit run app/streamlit_app.py
```

## Project Structure

```
deepfake_detector/
├── src/
│   ├── image_model/      EfficientNet + robust dual-branch
│   ├── video_model/      CNN-LSTM with attention
│   ├── audio_model/      Spectrogram CNN
│   ├── fusion/           Late fusion MLP
│   ├── explainability/   Grad-CAM + SHAP
│   └── preprocessing/    Data pipeline
├── app/                  Streamlit demo
├── models/checkpoints/   Saved model weights
├── data/                 Raw + processed datasets
└── logs/                 Training logs + explanations
```
# DeepShield AI — Multimodal Deepfake Detection System

A Final Year BTech AI & ML project implementing an industry-grade
multimodal deepfake detection system capable of detecting fake media
across **image**, **video**, and **audio** modalities.

## Live Demo
![DeepShield AI Interface](docs/deepsheild.png)

## Results
| Model | Accuracy | Dataset |
|---|---|---|
| Image (EfficientNet-B4 + FFT) | 99.70% | 140k StyleGAN faces |
| Video (FaceForensics++ frames) | ~92% | 2162R + 1920F frames |
| Audio (Mel Spectrogram CNN) | 76.67% | Augmented voice dataset |
| Fusion MLP | 72.5% | Combined modalities |

## Architecture
- **Image:** Dual-branch EfficientNet-B4 (spatial + FFT frequency)
- **Video:** EfficientNet-B4 on FaceForensics++ frames (16-frame analysis)
- **Audio:** EfficientNet-B0 on 128-band Mel Spectrograms
- **Fusion:** Late Fusion MLP (4096 → 1024 → 512 → 2)
- **XAI:** Grad-CAM attention heatmaps

## Tech Stack
