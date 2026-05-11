#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
#  Accesco Living — AI Image Enhancement Engine
#  setup.sh  — one-shot environment & weight setup
#  Usage: chmod +x setup.sh && ./setup.sh
# ═══════════════════════════════════════════════════════════════════════════
set -e
CYAN="\033[0;36m"; GREEN="\033[0;32m"; YELLOW="\033[1;33m"; RESET="\033[0m"

echo -e "${CYAN}▶ Accesco Image Enhancement Engine — Setup${RESET}"

# ── 1. Python env ───────────────────────────────────────────────────────────
echo -e "${CYAN}[1/5] Creating virtual environment…${RESET}"
python3 -m venv .venv
source .venv/bin/activate

# ── 2. PyTorch (CUDA 12.1 build) ────────────────────────────────────────────
echo -e "${CYAN}[2/5] Installing PyTorch (CUDA 12.1)…${RESET}"
pip install --upgrade pip
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

# Swap to CPU-only if no GPU:
# pip install torch==2.3.1+cpu torchvision==0.18.1+cpu \
#     --index-url https://download.pytorch.org/whl/cpu

# ── 3. All other dependencies ───────────────────────────────────────────────
echo -e "${CYAN}[3/5] Installing project dependencies…${RESET}"
pip install -r requirements.txt

# ── 4. CodeFormer (from source, not PyPI) ───────────────────────────────────
echo -e "${CYAN}[4/5] Installing CodeFormer from source…${RESET}"
if [ ! -d "CodeFormer" ]; then
  git clone https://github.com/sczhou/CodeFormer.git
  cd CodeFormer
  pip install -r requirements.txt
  python basicsr/setup.py develop
  cd ..
fi

# ── 5. Model weights ─────────────────────────────────────────────────────────
echo -e "${CYAN}[5/5] Downloading model weights…${RESET}"
mkdir -p backend/weights

# Real-ESRGAN
wget -q --show-progress -nc \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x4plus.pth \
  -P backend/weights/
wget -q --show-progress -nc \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth \
  -P backend/weights/

# GFPGAN
wget -q --show-progress -nc \
  https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth \
  -P backend/weights/
wget -q --show-progress -nc \
  https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth \
  -P backend/weights/

# CodeFormer
wget -q --show-progress -nc \
  https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth \
  -P backend/weights/

# Face detection model (shared by GFPGAN & CodeFormer)
mkdir -p backend/weights/facelib
wget -q --show-progress -nc \
  https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth \
  -P backend/weights/facelib/

# SDXL-Turbo — downloaded automatically from HuggingFace on first run
# Set cache location:
export HF_HOME="$(pwd)/backend/weights/huggingface"

echo -e "${GREEN}✓ Setup complete!${RESET}"
echo -e "${YELLOW}Run the server with:${RESET}"
echo -e "  source .venv/bin/activate"
echo -e "  python backend/app.py"
echo -e "  # Then open http://localhost:5000"
