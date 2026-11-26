"""Floor-mask proposals from a pretrained semantic segmenter (SegFormer, ADE20K).

ADE20K contains ``floor`` (and ``rug``/``carpet``, which also lie on the floor
plane) so no scene-specific data is needed.  The predicted mask is cleaned
with morphology, turned into simplified polygons and shown in the clicker's
mask mode, where the user accepts/rejects each polygon and can add or edit
polygons manually.  Glossy floors with reflections are a known failure case.
"""
from __future__ import annotations

import logging
from typing import Dict, List

import cv2
import numpy as np

from . import device, require_package

log = logging.getLogger(__name__)


def segment_floor(img: np.ndarray, cfg: Dict) -> np.ndarray:
    """Per-pixel floor probability (h, w) from SegFormer."""
    fc = cfg["assist"]["floor"]
    tr = require_package("transformers", "transformers")
    import torch
    dev = device(cfg)
    proc = tr.AutoImageProcessor.from_pretrained(fc["model"])
    model = tr.SegformerForSemanticSegmentation.from_pretrained(fc["model"]).to(dev).eval()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with torch.inference_mode():
        inp = proc(images=rgb, return_tensors="pt").to(dev)
        logits = model(**inp).logits
        logits = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear",
                                                 align_corners=False)
        prob = logits.softmax(1)[0]
    labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    names = [n for n in fc.get("classes", ["floor", "rug", "carpet"]) if n in labels]
    if not names:
        raise RuntimeError(f"model {fc['model']} has none of the classes {fc.get('classes')}")
    p = sum(prob[labels[n]] for n in names)
    return p.cpu().numpy()


def mask_to_polygons(mask: np.ndarray, min_area_frac: float = 0.01,
                     eps_frac: float = 0.003) -> List[np.ndarray]:
    """Clean a binary mask and return simplified outer polygons."""
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = mask.shape[0] * mask.shape[1]
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area_frac * area:
            continue
        ap = cv2.approxPolyDP(c, eps_frac * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(ap) >= 3:
            out.append(ap.astype(float))
    return out


def propose_floor(img: np.ndarray, cfg: Dict) -> List[Dict]:
    """Floor polygons (mask-mode items) with mean probability as score."""
    fc = cfg["assist"]["floor"]
    prob = segment_floor(img, cfg)
    polys = mask_to_polygons(prob > fc.get("threshold", 0.5))
    out = []
    for p in polys:
        m = np.zeros(prob.shape, np.uint8)
        cv2.fillPoly(m, [p.astype(np.int32).reshape(-1, 1, 2)], 1)
        out.append({"points": p.tolist(), "source": f"segformer:{fc['model']}",
                    "score": float(prob[m.astype(bool)].mean())})
    out.sort(key=lambda d: -d["score"])
    return out
