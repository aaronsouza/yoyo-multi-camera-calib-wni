"""Optional model assistants.  They only PROPOSE inputs; the user confirms each one.

Every assistant:

* is switched off by default (``assist.<name>.enabled`` in config.yaml) and the
  pipeline works with all of them off;
* reads only the camera frames / footage and already-confirmed clicks;
* writes to ``proposals/`` - never to ``clicks/``.  Proposals reach the solver
  only after the user accepts them one by one in the clicker (``y`` / ``x``);
* records its ``source`` so accepted items stay traceable (and are reported as
  lower confidence than manual clicks where that matters).

The monocular-depth diagnostic writes to ``out/diagnostics/`` and never feeds
the solver.
"""
from __future__ import annotations

import importlib
import logging
from typing import Dict

log = logging.getLogger(__name__)


class AssistUnavailable(RuntimeError):
    """Raised when an assistant is disabled or its package is not installed."""


def require_enabled(cfg: Dict, name: str) -> Dict:
    a = cfg.get("assist", {}).get(name, {})
    if not a.get("enabled", False):
        raise AssistUnavailable(f"assist.{name} is disabled; set assist.{name}.enabled: true in "
                                "config.yaml to use it (the pipeline does not need it)")
    return a


def require_package(module: str, pip_name: str):
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise AssistUnavailable(f"optional package '{pip_name}' is not installed "
                                f"(pip install {pip_name}); {e}") from e


def device(cfg: Dict) -> str:
    """'cuda' when available (e.g. the GB10 VM), otherwise 'cpu'; override with assist.device."""
    want = cfg.get("assist", {}).get("device", "auto")
    if want != "auto":
        return want
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
