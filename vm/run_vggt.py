#!/usr/bin/env python3
"""Run VGGT on the undistorted frames and save raw cameras + depth (no groundmap import).

    python vm/run_vggt.py                                  # downloads / uses cached weights
    python vm/run_vggt.py --weights /path/to/model.pt      # reuse an existing local checkpoint
    python vm/run_vggt.py --vggt-src /path/to/vggt         # folder that contains the 'vggt' package

VGGT uses the first image as reference, so all image orders are run to see how
stable the answer is.  Output: out/vggt/vggt_raw.npz
"""
import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(ROOT / "out" / "undistorted"))
    ap.add_argument("--out", default=str(ROOT / "out" / "vggt" / "vggt_raw.npz"))
    ap.add_argument("--model", default="facebook/VGGT-1B", help="Hugging Face id (check its licence)")
    ap.add_argument("--weights", help="local model.pt / .safetensors instead of --model")
    ap.add_argument("--vggt-src", help="folder that contains the 'vggt' package")
    a = ap.parse_args()
    if a.vggt_src:
        sys.path.insert(0, a.vggt_src)

    import numpy as np
    import torch
    from PIL import Image
    import vggt
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    files = sorted(Path(a.images).glob("*.png"))
    if len(files) < 2:
        sys.exit(f"need the undistorted PNGs in {a.images} (run: python -m groundmap.cli distort)")
    cams = [f.stem for f in files]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("WARNING: CUDA not available, running on CPU (slow)")
    dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    print("torch", torch.__version__, "device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")

    # plain resize to width 518 and a height divisible by 14; the exact scale is inverted when scoring
    W = 518
    ims = [Image.open(f).convert("RGB") for f in files]
    if len({im.size for im in ims}) != 1:
        sys.exit("all frames must have the same size")
    w, h = ims[0].size
    H = max(14, round(h * W / w / 14) * 14)
    t = torch.stack([torch.from_numpy(np.asarray(im.resize((W, H), Image.BICUBIC)).copy())
                     .permute(2, 0, 1).float() / 255 for im in ims])

    if a.weights:
        model = VGGT()
        if a.weights.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(a.weights)
        else:
            sd = torch.load(a.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
    else:
        model = VGGT.from_pretrained(a.model)
    model = model.to(dev).eval()

    out, orders = {}, []
    for k, perm in enumerate(itertools.permutations(range(len(cams)))):
        x = t[list(perm)].to(dev)
        with torch.no_grad(), torch.autocast(device_type=dev, dtype=dtype, enabled=dev == "cuda"):
            p = model(x)
        extri, intri = pose_encoding_to_extri_intri(p["pose_enc"].float(), x.shape[-2:])
        out[f"Rt_{k}"] = extri[0].float().cpu().numpy()
        out[f"K_{k}"] = intri[0].float().cpu().numpy()
        out[f"depth_{k}"] = p["depth"][0].float().squeeze(-1).cpu().numpy()
        out[f"conf_{k}"] = p["depth_conf"][0].float().cpu().numpy()
        orders.append([cams[i] for i in perm])
        print("order", orders[-1], "focal (input px)", np.round(out[f"K_{k}"][:, 0, 0], 1))

    src = Path(vggt.__file__ or list(vggt.__path__)[0]).resolve().parent
    git = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True)
    meta = dict(cameras=cams, orders=orders, input_size=[W, H], image_size=[w, h],
                image_sha1={f.stem: hashlib.sha1(f.read_bytes()).hexdigest() for f in files},
                checkpoint=Path(a.weights).name if a.weights else a.model,
                vggt_commit=git.stdout.strip() or "unknown", torch=torch.__version__, device=dev)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, meta=json.dumps(meta), **out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
