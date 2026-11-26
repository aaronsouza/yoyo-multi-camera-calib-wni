#!/usr/bin/env bash
# Fresh environment for this project only. Does not touch any other project on the VM.
#   bash vm/setup.sh
# Options (environment variables):
#   TORCH_INDEX  PyTorch wheel index (default: CUDA 13.0 wheels; try .../cu128 if that fails)
#   VGGT_SRC     existing VGGT checkout to read from instead of cloning a fresh one
set -euo pipefail
cd "$(dirname "$0")/.."
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
echo "arch: $(uname -m)   $(python3 --version)"
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url "$TORCH_INDEX"
pip install numpy scipy matplotlib pyyaml pytest opencv-python-headless pillow einops huggingface_hub safetensors
if [ -z "${VGGT_SRC:-}" ]; then
  [ -d third_party/vggt ] || git clone https://github.com/facebookresearch/vggt.git third_party/vggt
  VGGT_SRC="$PWD/third_party/vggt"
fi
echo "$VGGT_SRC" > vm/vggt_src.txt
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is NOT available: pick another TORCH_INDEX (e.g. https://download.pytorch.org/whl/cu128)")
print(torch.cuda.get_device_name(0), "GPU sum test:", (torch.ones(8, device="cuda") * 2).sum().item())
PY
echo "setup done"
