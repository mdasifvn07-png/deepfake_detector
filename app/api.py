import sys
import io
import os
import json
import base64
import tempfile
import logging
import numpy as np
import cv2
import torch
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms

sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="DeepShield AI API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model cache ────────────────────────────────────────────────────
_models = {}

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def load_image_model():
    if "image" in _models:
        return _models["image"]
    try:
        import yaml
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        device = get_device()
        from src.image_model.robust_model import build_robust_model
        model = build_robust_model(config, device)
        for path in [
            "models/checkpoints/robust_model_best.pth",
            "models/checkpoints/image_model_best.pth"
        ]:
            if Path(path).exists():
                ck = torch.load(path, map_location=device)
                model.load_state_dict(ck["model_state_dict"])
                model.eval()
                _models["image"] = (model, device, ck.get("val_acc", 0))
                logger.info(f"Image model loaded from {path}")
                return _models["image"]
    except Exception as e:
        logger.error(f"Image model load error: {e}")
    return None, get_device(), 0

def load_video_model():
    if "video" in _models:
        return _models["video"]
    try:
        import yaml
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        device = get_device()
        from src.image_model.robust_model import build_robust_model
        model = build_robust_model(config, device)
        ck_path = "models/checkpoints/video_model_best.pth"
        if Path(ck_path).exists():
            ck = torch.load(ck_path, map_location=device)
            model.load_state_dict(ck["model_state_dict"])
            model.eval()
            _models["video"] = (model, device, ck.get("val_acc", 0))
            logger.info("Video model loaded")
            return _models["video"]
    except Exception as e:
        logger.error(f"Video model load error: {e}")
    return None, get_device(), 0

def load_audio_model():
    if "audio" in _models:
        return _models["audio"]
    try:
        import yaml
        with open("config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        device = get_device()
        from src.audio_model.audio_model import build_audio_model
        model = build_audio_model(config, device)
        ck_path = "models/checkpoints/audio_model_best.pth"
        if Path(ck_path).exists():
            ck = torch.load(ck_path, map_location=device)
            model.load_state_dict(ck["model_state_dict"])
            model.eval()
            _models["audio"] = (model, device, config)
            logger.info("Audio model loaded")
            return _models["audio"]
    except Exception as e:
        logger.error(f"Audio model load error: {e}")
    return None, get_device(), {}

# ── Transforms ─────────────────────────────────────────────────────
def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

def predict_frame(model, img_np, device):
    transform = get_transform()
    tensor = transform(Image.fromarray(img_np)).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()
        pred = int(np.argmax(probs))
    return pred, float(probs[pred]), probs.tolist()

def generate_gradcam_b64(model, img_np, device):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from src.explainability.gradcam import GradCAM
        gradcam = GradCAM(model)
        transform = get_transform()
        tensor = transform(
            Image.fromarray(img_np)
        ).unsqueeze(0).to(device).requires_grad_(True)
        heatmap, _, _ = gradcam.generate(tensor)
        h, w = img_np.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        overlay = (0.6 * img_np + 0.4 * heatmap_colored).astype(np.uint8)

        def img_to_b64(arr):
            pil = Image.fromarray(arr.astype(np.uint8))
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode()

        return {
            "original": img_to_b64(img_np),
            "heatmap": img_to_b64(heatmap_colored),
            "overlay": img_to_b64(overlay)
        }
    except Exception as e:
        logger.warning(f"GradCAM failed: {e}")
        return None

# ── Routes ─────────────────────────────────────────────────────────
@app.get("/api/status")
async def status():
    device = get_device()
    gpu_name = ""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    return {
        "device": device,
        "gpu": gpu_name,
        "image_model": Path("models/checkpoints/robust_model_best.pth").exists()
                       or Path("models/checkpoints/image_model_best.pth").exists(),
        "video_model": Path("models/checkpoints/video_model_best.pth").exists(),
        "audio_model": Path("models/checkpoints/audio_model_best.pth").exists(),
    }

@app.post("/api/predict/image")
async def predict_image_endpoint(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(400, "Invalid image file")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))

    model, device, val_acc = load_image_model()
    if model is None:
        raise HTTPException(503, "Image model not loaded")

    pred, conf, probs = predict_frame(model, img_resized, device)
    gradcam = generate_gradcam_b64(model, img_resized, device)

    # Encode preview image
    pil = Image.fromarray(img_resized)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    preview_b64 = base64.b64encode(buf.getvalue()).decode()

    return JSONResponse({
        "prediction": pred,
        "label": "FAKE" if pred == 1 else "REAL",
        "confidence": round(conf * 100, 2),
        "probabilities": {
            "real": round(probs[0] * 100, 2),
            "fake": round(probs[1] * 100, 2)
        },
        "model_accuracy": round(val_acc * 100, 2) if val_acc else 0,
        "gradcam": gradcam,
        "preview": preview_b64
    })

@app.post("/api/predict/video")
async def predict_video_endpoint(file: UploadFile = File(...)):
    contents = await file.read()
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".mp4"
    ) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    model, device, val_acc = load_video_model()
    if model is None:
        model, device, val_acc = load_image_model()

    if model is None:
        raise HTTPException(503, "No model available")

    cap = cv2.VideoCapture(tmp_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = round(total / fps, 1) if fps > 0 else 0

    indices = np.linspace(0, total - 1, min(16, total), dtype=int)
    frame_results = []
    frame_b64s = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame_rgb, (224, 224))
            pred, conf, probs = predict_frame(model, frame_resized, device)
            frame_results.append({
                "frame_idx": int(idx),
                "prediction": pred,
                "label": "FAKE" if pred == 1 else "REAL",
                "confidence": round(conf * 100, 2)
            })
            pil = Image.fromarray(frame_resized)
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=70)
            frame_b64s.append({
                "label": "FAKE" if pred == 1 else "REAL",
                "conf": round(conf * 100, 1),
                "data": base64.b64encode(buf.getvalue()).decode()
            })
    cap.release()
    os.unlink(tmp_path)

    if not frame_results:
        raise HTTPException(400, "Could not extract frames from video")

    fake_count = sum(1 for r in frame_results if r["prediction"] == 1)
    fake_ratio = fake_count / len(frame_results)
    final_pred = 1 if fake_ratio > 0.3 else 0
    avg_conf = np.mean([r["confidence"] for r in frame_results])

    return JSONResponse({
        "prediction": final_pred,
        "label": "FAKE" if final_pred == 1 else "REAL",
        "confidence": round(float(avg_conf), 2),
        "fake_ratio": round(fake_ratio * 100, 1),
        "probabilities": {
            "real": round((1 - fake_ratio) * 100, 2),
            "fake": round(fake_ratio * 100, 2)
        },
        "frames_analyzed": len(frame_results),
        "fake_frames": fake_count,
        "duration": duration,
        "frame_results": frame_results,
        "frame_images": frame_b64s[:8]
    })

@app.post("/api/predict/audio")
async def predict_audio_endpoint(file: UploadFile = File(...)):
    contents = await file.read()
    suffix = Path(file.filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix
    ) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    model, device, config = load_audio_model()
    if model is None:
        raise HTTPException(503, "Audio model not loaded")

    try:
        import yaml
        if not config:
            with open("config.yaml", "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
        from src.preprocessing.audio_preprocessor import AudioPreprocessor
        preprocessor = AudioPreprocessor(config)
        spec_tensor = preprocessor.get_spectrogram_tensor(tmp_path)
        spec_np = spec_tensor.numpy()[0]
        spec_tensor = spec_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(spec_tensor)
            probs = torch.softmax(out, dim=1)[0].cpu().numpy()
            fake_prob = float(probs[1])
            real_prob = float(probs[0])
            # Balanced threshold — only flag as fake if clearly above 0.55
            pred = 1 if fake_prob > 0.55 else 0
            conf = fake_prob if pred == 1 else real_prob

        # Encode spectrogram as image
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 2.5))
        fig.patch.set_facecolor('#000000')
        ax.set_facecolor('#000000')
        ax.imshow(spec_np, aspect='auto', origin='lower', cmap='plasma')
        ax.axis('off')
        plt.tight_layout(pad=0)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=80,
                    facecolor='black', bbox_inches='tight')
        plt.close()
        spec_b64 = base64.b64encode(buf.getvalue()).decode()

    except Exception as e:
        logger.error(f"Audio prediction error: {e}")
        raise HTTPException(500, f"Audio analysis failed: {str(e)}")
    finally:
        os.unlink(tmp_path)

    return JSONResponse({
        "prediction": pred,
        "label": "FAKE" if pred == 1 else "REAL",
        "confidence": round(conf * 100, 2),
        "probabilities": {
            "real": round(float(probs[0]) * 100, 2),
            "fake": round(float(probs[1]) * 100, 2)
        },
        "spectrogram": spec_b64
    })

# ── Serve static files last ────────────────────────────────────────
app.mount(
    "/",
    StaticFiles(directory="app/static", html=True),
    name="static"
)