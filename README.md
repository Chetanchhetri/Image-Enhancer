# Accesco Living — AI Image Enhancement Engine

Visual quality pipeline for standardising social media assets.  
Four open-source models wired into a single Flask API + HTML/JS frontend.

---

## Project structure

```
accesco_image_engine/
├── backend/
│   ├── app.py              ← Flask API (all four pipeline stages)
│   └── weights/            ← model .pth files (see setup.sh)
├── frontend/
│   └── index.html          ← single-file frontend (no build step)
├── requirements.txt
├── setup.sh                ← one-shot setup script
└── README.md
```

---

## Quick start

```bash
# 1. Clone / place files
git clone <your-repo>
cd accesco_image_engine

# 2. Run setup (creates venv, installs deps, downloads weights)
chmod +x setup.sh && ./setup.sh

# 3. Start server
source .venv/bin/activate
python backend/app.py
# → http://localhost:5000
```

---

## Dependencies

### Web Framework

| Package | Version | Purpose |
|---|---|---|
| flask | 3.0.3 | REST API server |
| flask-cors | 4.0.1 | Cross-origin requests |
| gunicorn | 22.0.0 | Production WSGI server |

### Core ML / Vision

| Package | Version | Purpose |
|---|---|---|
| torch | 2.3.1 | Deep learning runtime |
| torchvision | 0.18.1 | Image transforms |
| numpy | 1.26.4 | Array operations |
| Pillow | 10.3.0 | Image I/O |
| opencv-python-headless | 4.9.0.80 | Image processing |

### Stage 1 — Real-ESRGAN (Upscaling)

| Package | Version | Purpose |
|---|---|---|
| realesrgan | 0.3.0 | Generative upscaling engine |
| basicsr | 1.4.2 | RRDBNet backbone architecture |

### Stage 2 — Face Restoration

| Package | Version | Purpose |
|---|---|---|
| gfpgan | 1.3.8 | GAN-based face restoration |
| facexlib | 0.3.0 | Face detection & alignment |
| codeformer-pytorch | 0.1.1 | CodeFormer model (alt: install from source) |
| einops | 0.8.0 | Tensor rearrangement ops used by CodeFormer |

### Stage 3 — Background Removal

| Package | Version | Purpose |
|---|---|---|
| rembg[gpu] | 2.0.56 | U²-Net inference wrapper |

### Stage 4 — Generative Inpainting

| Package | Version | Purpose |
|---|---|---|
| diffusers | 0.28.2 | SDXL-Turbo pipeline |
| transformers | 4.41.2 | Text encoder / tokenizer |
| accelerate | 0.30.1 | Device management |
| safetensors | 0.4.3 | Fast weight loading |
| xformers | 0.0.26.post1 | Memory-efficient attention (optional) |
| sentencepiece | 0.2.0 | Tokenizer dependency |

### Utilities

| Package | Version | Purpose |
|---|---|---|
| scipy | 1.13.1 | Signal processing for face align |
| scikit-image | 0.23.2 | Image morphology ops |
| timm | 1.0.3 | Vision model backbones |
| tqdm | 4.66.4 | Progress bars |
| requests | 2.32.3 | Weight download helpers |

---

## Model weights (downloaded by setup.sh)

| Model | File | Size |
|---|---|---|
| Real-ESRGAN ×4 | RealESRGAN_x4plus.pth | ~67 MB |
| Real-ESRGAN ×2 | RealESRGAN_x2plus.pth | ~67 MB |
| GFPGAN v1.4 | GFPGANv1.4.pth | ~332 MB |
| GFPGAN v1.3 | GFPGANv1.3.pth | ~332 MB |
| CodeFormer | codeformer.pth | ~374 MB |
| SDXL-Turbo | HuggingFace cache | ~6.5 GB |

Total disk: ~7.8 GB

---

## API reference

### `GET /api/status`
Returns device info and loaded models.

### `POST /api/upscale`
Stage 1 only — Real-ESRGAN.
```json
{
  "image": "<base64>",
  "scale": 4,
  "denoise_strength": 0.65
}
```

### `POST /api/restore-face`
Stage 2 only — GFPGAN or CodeFormer.
```json
{
  "image": "<base64>",
  "model": "gfpgan",
  "version": "1.4",
  "fidelity_weight": 0.7
}
```

### `POST /api/remove-bg`
Stage 3 only — Rembg / U²-Net.
```json
{
  "image": "<base64>",
  "model": "u2net_human_seg",
  "alpha_matting": true,
  "bg_color": [255, 255, 255]
}
```

### `POST /api/inpaint`
Stage 4 only — SDXL-Turbo.
```json
{
  "image": "<base64>",
  "mask": "<base64 grayscale>",
  "prompt": "clean background, high quality",
  "num_steps": 4,
  "mode": "inpaint"
}
```

### `POST /api/enhance`  ← main endpoint
Full pipeline in one call.
```json
{
  "image": "<base64>",
  "upscale_scale": 4,
  "face_model": "gfpgan",
  "face_fidelity": 0.7,
  "rembg_model": "u2net",
  "remove_background": false,
  "inpaint_mask": null,
  "inpaint_prompt": "high quality, sharp",
  "inpaint_steps": 4,
  "output_format": "1:1"
}
```

Response:
```json
{
  "enhanced_image": "<base64 PNG>",
  "width": 1080,
  "height": 1080,
  "total_ms": 3420,
  "pipeline_log": [
    {"stage": "upscale",       "elapsed_ms": 980},
    {"stage": "face_restore",  "elapsed_ms": 1100},
    {"stage": "bg_removal",    "elapsed_ms": 340,  "skipped": false},
    {"stage": "inpainting",    "elapsed_ms": 800,  "skipped": false}
  ]
}
```

---

## Hardware recommendations

| Setup | Expected speed (1 image) |
|---|---|
| NVIDIA RTX 3090 + CUDA 12.1 | ~3–6 s full pipeline |
| NVIDIA T4 (Google Colab) | ~8–14 s |
| Apple M2 (MPS) | ~18–30 s |
| CPU only | ~90–180 s |

For Colab: replace `DEVICE = "cuda"` with `DEVICE = "mps"` on Apple or keep `"cuda"` on Colab GPU runtime.

---

## Production deployment

```bash
# Gunicorn with 2 workers (GPU — single worker per GPU recommended)
gunicorn backend.app:app \
  --workers 1 \
  --threads 4 \
  --bind 0.0.0.0:5000 \
  --timeout 300
```

For multi-GPU, run one gunicorn process per GPU and load-balance with nginx.
