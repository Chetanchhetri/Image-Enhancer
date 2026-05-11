"""
AI Image Enhancement Engine
Flask Backend API
"""

import os
import io
import uuid
import time
import base64
import logging
from pathlib import Path
from functools import wraps

import torch
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ─── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("accesco.engine")

# ─── App Setup ──────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
STATIC_DIR = BASE_DIR.parent / "frontend"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")
CORS(app)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
log.info(f"Running on device: {DEVICE}")

# ─── Lazy Model Registry ────────────────────────────────────────────────────
_models: dict = {}

def get_realesrgan(scale: int = 4):
    key = f"realesrgan_{scale}"
    if key not in _models:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer

        model = RRDBNet(
            num_in_ch=3, num_out_ch=3,
            num_feat=64, num_block=23, num_grow_ch=32, scale=scale,
        )
        weight_map = {
            2: "RealESRGAN_x2plus.pth",
            4: "RealESRGAN_x4plus.pth",
            8: "RealESRGAN_x4plus.pth",   # 8× = two passes
        }
        model_path = BASE_DIR / "weights" / weight_map[min(scale, 4)]
        _models[key] = RealESRGANer(
            scale=min(scale, 4),
            model_path=str(model_path),
            model=model,
            tile=512,
            tile_pad=10,
            pre_pad=0,
            half=(DEVICE == "cuda"),
            device=DEVICE,
        )
        log.info(f"RealESRGAN ×{scale} loaded.")
    return _models[key]


def get_gfpgan(version: str = "1.4"):
    key = f"gfpgan_{version}"
    if key not in _models:
        from gfpgan import GFPGANer

        weight_map = {
            "1.2": "GFPGANv1.2.pth",
            "1.3": "GFPGANv1.3.pth",
            "1.4": "GFPGANv1.4.pth",
        }
        model_path = BASE_DIR / "weights" / weight_map.get(version, "GFPGANv1.4.pth")
        _models[key] = GFPGANer(
            model_path=str(model_path),
            upscale=1,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=None,
            device=DEVICE,
        )
        log.info(f"GFPGAN v{version} loaded.")
    return _models[key]


def get_codeformer():
    if "codeformer" not in _models:
        # CodeFormer via facexlib / codeformer-pytorch package
        from codeformer.basicsr.utils.registry import ARCH_REGISTRY

        net = ARCH_REGISTRY.get("CodeFormer")(
            dim_embd=512, codebook_size=1024, n_head=8,
            n_layers=9, connect_list=["32", "64", "128", "256"],
        ).to(DEVICE)
        ckpt = BASE_DIR / "weights" / "codeformer.pth"
        checkpoint = torch.load(ckpt, map_location=DEVICE)
        net.load_state_dict(checkpoint["params_ema"])
        net.eval()
        _models["codeformer"] = net
        log.info("CodeFormer loaded.")
    return _models["codeformer"]


def get_rembg_session(model_name: str = "u2net"):
    key = f"rembg_{model_name}"
    if key not in _models:
        from rembg import new_session
        _models[key] = new_session(model_name)
        log.info(f"rembg session '{model_name}' loaded.")
    return _models[key]


def get_sdxl_turbo():
    if "sdxl_turbo" not in _models:
        from diffusers import AutoPipelineForInpainting

        pipe = AutoPipelineForInpainting.from_pretrained(
            "stabilityai/sdxl-turbo",
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
            variant="fp16" if DEVICE == "cuda" else None,
        )
        pipe = pipe.to(DEVICE)
        pipe.enable_attention_slicing()
        _models["sdxl_turbo"] = pipe
        log.info("SDXL-Turbo loaded.")
    return _models["sdxl_turbo"]


# ─── Helpers ────────────────────────────────────────────────────────────────
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def pil_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def b64_to_pil(data: str) -> Image.Image:
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw)).convert("RGB")

def require_json(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 415
        return f(*args, **kwargs)
    return wrapper

def timed(label: str):
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            result = f(*args, **kwargs)
            elapsed = round(time.perf_counter() - t0, 3)
            log.info(f"{label} completed in {elapsed}s")
            return result
        return wrapper
    return decorator


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 1 — Upscaling & Artifact Reduction (Real-ESRGAN)
# ═══════════════════════════════════════════════════════════════════════════
@app.route("/api/upscale", methods=["POST"])
@require_json
@timed("Real-ESRGAN upscale")
def upscale():
    """
    Body (JSON):
        image        : base64-encoded image string
        scale        : int, 2 | 4 | 8  (default 4)
        denoise_strength : float 0–1   (default 0.5, Real-ESRGAN-Anime variant)
        tile_mode    : bool            (default true)

    Returns:
        upscaled_image : base64 PNG
        width, height  : output dimensions
        elapsed_ms     : processing time
    """
    body  = request.get_json()
    scale = int(body.get("scale", 4))
    img   = b64_to_pil(body["image"])

    upsampler = get_realesrgan(scale)

    # Real-ESRGAN expects numpy BGR
    img_np = np.array(img)[:, :, ::-1]

    output, _ = upsampler.enhance(img_np, outscale=scale)

    # Back to RGB PIL
    result = Image.fromarray(output[:, :, ::-1])

    if scale == 8:
        # Second pass for ×8
        img_np2 = np.array(result)[:, :, ::-1]
        output2, _ = upsampler.enhance(img_np2, outscale=2)
        result = Image.fromarray(output2[:, :, ::-1])

    return jsonify({
        "upscaled_image": pil_to_b64(result),
        "width": result.width,
        "height": result.height,
    })


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 2 — Face Restoration (GFPGAN / CodeFormer)
# ═══════════════════════════════════════════════════════════════════════════
@app.route("/api/restore-face", methods=["POST"])
@require_json
@timed("Face restoration")
def restore_face():
    """
    Body (JSON):
        image          : base64-encoded image
        model          : "gfpgan" | "codeformer" | "auto"  (default "gfpgan")
        version        : "1.2" | "1.3" | "1.4"             (GFPGAN only)
        fidelity_weight: float 0–1  (CodeFormer: 0=quality, 1=fidelity)
        eye_enhance    : bool
        skin_enhance   : bool

    Returns:
        restored_image : base64 PNG
    """
    body    = request.get_json()
    model   = body.get("model", "gfpgan").lower()
    version = body.get("version", "1.4")
    fidelity = float(body.get("fidelity_weight", 0.7))
    img     = b64_to_pil(body["image"])
    img_np  = np.array(img)[:, :, ::-1]  # BGR

    if model in ("gfpgan", "auto"):
        restorer = get_gfpgan(version)
        _, _, restored_faces = restorer.enhance(
            img_np,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
            weight=fidelity,
        )
        result_np = restored_faces
        if result_np is None or not isinstance(result_np, np.ndarray):
            # fallback: return original
            result = img
        else:
            result = Image.fromarray(result_np[:, :, ::-1])

    elif model == "codeformer":
        import torch
        from facexlib.utils.face_restoration_helper import FaceRestoreHelper

        face_helper = FaceRestoreHelper(
            1, face_size=512, crop_ratio=(1, 1),
            det_model="retinaface_resnet50",
            save_ext="png", use_parse=True, device=DEVICE,
        )
        face_helper.read_image(img_np)
        face_helper.get_face_landmarks_5()
        face_helper.align_warp_face()

        net = get_codeformer()
        for idx, cropped in enumerate(face_helper.cropped_faces):
            face_t = torch.from_numpy(cropped).permute(2, 0, 1).float() / 255.0
            face_t = face_t.unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                output = net(face_t, w=fidelity, adain=True)[0]
            restored_np = (output.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            face_helper.add_restored_face(restored_np)

        face_helper.get_inverse_affine()
        result_np = face_helper.paste_faces_to_input_image()
        result = Image.fromarray(result_np[:, :, ::-1])
    else:
        return jsonify({"error": f"Unknown model: {model}"}), 400

    return jsonify({"restored_image": pil_to_b64(result)})


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 3 — Subject Isolation (Rembg / U²-Net)
# ═══════════════════════════════════════════════════════════════════════════
@app.route("/api/remove-bg", methods=["POST"])
@require_json
@timed("Background removal")
def remove_bg():
    """
    Body (JSON):
        image          : base64-encoded image
        model          : "u2net" | "u2net_human_seg" | "u2net_cloth_seg"
                         | "isnet-general-use" | "silueta"  (default "u2net")
        alpha_matting  : bool   (default true — better edges)
        foreground_thr : int    0–255 (default 240)
        background_thr : int    0–255 (default 10)
        erode_size     : int    kernel px (default 10)
        bg_color       : [R,G,B] or null  (null = transparent PNG)

    Returns:
        masked_image   : base64 PNG (RGBA)
        has_alpha      : true
    """
    from rembg import remove as rembg_remove

    body           = request.get_json()
    model_name     = body.get("model", "u2net")
    alpha_matting  = bool(body.get("alpha_matting", True))
    fg_thr         = int(body.get("foreground_thr", 240))
    bg_thr         = int(body.get("background_thr", 10))
    erode_size     = int(body.get("erode_size", 10))
    bg_color       = body.get("bg_color", None)

    img     = b64_to_pil(body["image"])
    session = get_rembg_session(model_name)

    result = rembg_remove(
        img,
        session=session,
        alpha_matting=alpha_matting,
        alpha_matting_foreground_threshold=fg_thr,
        alpha_matting_background_threshold=bg_thr,
        alpha_matting_erode_size=erode_size,
    )  # Returns RGBA PIL image

    if bg_color:
        # Composite onto solid colour background
        bg = Image.new("RGBA", result.size, tuple(bg_color) + (255,))
        bg.paste(result, mask=result.split()[3])
        result = bg.convert("RGB")

    fmt  = "RGBA" if not bg_color else "RGB"
    buf  = io.BytesIO()
    result.save(buf, format="PNG")
    b64  = base64.b64encode(buf.getvalue()).decode("utf-8")

    return jsonify({"masked_image": b64, "has_alpha": not bool(bg_color)})


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 4 — Generative Inpainting / Outpainting (SDXL-Turbo)
# ═══════════════════════════════════════════════════════════════════════════
@app.route("/api/inpaint", methods=["POST"])
@require_json
@timed("SDXL-Turbo inpainting")
def inpaint():
    """
    Body (JSON):
        image          : base64-encoded RGB image
        mask           : base64-encoded grayscale mask (white = fill region)
        prompt         : str (optional, default "")
        negative_prompt: str (optional)
        num_steps      : int 1–8  (default 4)
        strength       : float 0.5–1.0 (default 0.8)
        mode           : "inpaint" | "outpaint"
        outpaint_expand: int pixels to expand on each side (outpaint mode)

    Returns:
        result_image   : base64 PNG
    """
    body      = request.get_json()
    prompt    = body.get("prompt", "high quality, sharp, detailed")
    neg_prompt = body.get("negative_prompt", "blurry, low quality, artifacts")
    steps     = int(body.get("num_steps", 4))
    strength  = float(body.get("strength", 0.8))
    mode      = body.get("mode", "inpaint")

    image = b64_to_pil(body["image"])

    if mode == "outpaint":
        expand = int(body.get("outpaint_expand", 128))
        new_w  = image.width  + 2 * expand
        new_h  = image.height + 2 * expand
        canvas = Image.new("RGB",  (new_w, new_h), (128, 128, 128))
        canvas.paste(image, (expand, expand))

        mask_canvas = Image.new("L", (new_w, new_h), 255)   # all white
        mask_inner  = Image.new("L", image.size, 0)          # black inner
        mask_canvas.paste(mask_inner, (expand, expand))

        image = canvas
        mask  = mask_canvas
    else:
        mask_data = body.get("mask")
        if not mask_data:
            return jsonify({"error": "mask is required for inpaint mode"}), 400
        mask = b64_to_pil(mask_data).convert("L")

    # Resize to SDXL-Turbo preferred size (must be multiple of 8)
    w = (image.width  // 8) * 8
    h = (image.height // 8) * 8
    image = image.resize((w, h), Image.LANCZOS)
    mask  = mask.resize( (w, h), Image.NEAREST)

    pipe   = get_sdxl_turbo()
    output = pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        image=image,
        mask_image=mask,
        num_inference_steps=steps,
        strength=strength,
        guidance_scale=0.0,   # SDXL-Turbo: always 0 for turbo mode
    ).images[0]

    return jsonify({"result_image": pil_to_b64(output)})


# ═══════════════════════════════════════════════════════════════════════════
#  FULL PIPELINE  — all four stages in one call
# ═══════════════════════════════════════════════════════════════════════════
# Locate your enhance_full() function in app.py and update it with this logic:

@app.route("/api/enhance", methods=["POST"])
@require_json
def enhance_full():
    t_start = time.perf_counter()
    body    = request.get_json()
    log_data = []

    # --- Save Original Upload ---
    img_id = str(uuid.uuid4())[:8]
    original_filename = f"upload_{img_id}.png"
    img = b64_to_pil(body["image"])
    # Save to UPLOAD_DIR (already defined as BASE_DIR / "uploads") 
    img.save(UPLOAD_DIR / original_filename)

    # ── S1: Upscale (20% Progress) ──────────────────────────────────────
    t0 = time.perf_counter()
    scale = int(body.get("upscale_scale", 4))
    upsampler = get_realesrgan(scale)
    img_np = np.array(img)[:, :, ::-1]
    output_np, _ = upsampler.enhance(img_np, outscale=scale)
    img = Image.fromarray(output_np[:, :, ::-1])
    log_data.append({"stage": "upscale", "elapsed_ms": round((time.perf_counter()-t0)*1000)})

    # ── S2: Face Restore (50% Progress) ─────────────────────────────────
    t0 = time.perf_counter()
    face_fidelity = float(body.get("face_fidelity", 0.7))
    restorer = get_gfpgan()
    img_bgr = np.array(img)[:, :, ::-1]
    _, _, restored = restorer.enhance(img_bgr, paste_back=True, weight=face_fidelity)
    if restored is not None and isinstance(restored, np.ndarray):
        img = Image.fromarray(restored[:, :, ::-1])
    log_data.append({"stage": "face_restore", "elapsed_ms": round((time.perf_counter()-t0)*1000)})

    # ── S3: Background Removal (75% Progress) ───────────────────────────
    t0 = time.perf_counter()
    if body.get("remove_background", False):
        rembg_model = body.get("rembg_model", "u2net")
        session = get_rembg_session(rembg_model)
        from rembg import remove as rembg_remove
        img = rembg_remove(img, session=session, alpha_matting=True)
    log_data.append({"stage": "bg_removal", "skipped": not body.get("remove_background", False)})

    # ── S4: Formatting & Save Output (100% Progress) ────────────────────
    # Resize logic (Optional based on your existing code)
    out_fmt = body.get("output_format")
    fmt_map = {"1:1": (1080, 1080), "9:16": (1080, 1920), "16:9": (1920, 1080)}
    if out_fmt in fmt_map:
        img = img.convert("RGB").resize(fmt_map[out_fmt], Image.LANCZOS)

    # Save to OUTPUT_DIR (already defined as BASE_DIR / "outputs") 
    enhanced_filename = f"enhanced_{img_id}.png"
    img.save(OUTPUT_DIR / enhanced_filename)

    total_ms = round((time.perf_counter() - t_start) * 1000)

    return jsonify({
        "enhanced_image": pil_to_b64(img.convert("RGB")),
        "width": img.width,
        "height": img.height,
        "total_ms": total_ms,
        "pipeline_log": log_data,
        "saved_paths": {
            "upload": original_filename,
            "output": enhanced_filename
        }
    })

# ─── Health & Model Status ──────────────────────────────────────────────────
@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({
        "status": "ok",
        "device": DEVICE,
        "cuda_available": torch.cuda.is_available(),
        "loaded_models": list(_models.keys()),
    })


# ─── Serve Frontend ─────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(str(STATIC_DIR), "index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
