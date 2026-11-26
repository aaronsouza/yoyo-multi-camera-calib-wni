#!/usr/bin/env bash
# Run VGGT, then score it. Extra arguments go to run_vggt.py (e.g. --weights /path/model.pt)
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
python vm/run_vggt.py --vggt-src "$(cat vm/vggt_src.txt)" "$@"
python -m groundmap.cli vggt-score
