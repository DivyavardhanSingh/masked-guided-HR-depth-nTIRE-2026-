"""Depth Anything V2 model factory and backend detection."""

from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

from src.config import TrainConfig

DAV2_NATIVE = False

try:
    from depth_anything_v2.dpt import DepthAnythingV2
    from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize

    DAV2_NATIVE = True
except ImportError:
    try:
        from transformers import AutoModelForDepthEstimation

        DAV2_NATIVE = False
    except ImportError:
        AutoModelForDepthEstimation = None  # type: ignore


_DAV2_CFG = {
    "vits": dict(encoder="vits", features=64, out_channels=[48, 96, 192, 384]),
    "vitb": dict(encoder="vitb", features=128, out_channels=[96, 192, 384, 768]),
    "vitl": dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024]),
}


def ensure_dav2_path(repo_dir: str | None = None) -> bool:
    """Add Depth-Anything-V2 metric_depth to sys.path if present."""
    global DAV2_NATIVE

    candidates = []
    if repo_dir:
        candidates.append(os.path.join(repo_dir, "metric_depth"))
    candidates.append(os.path.join(os.getcwd(), "external", "Depth-Anything-V2", "metric_depth"))

    for path in candidates:
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)

    try:
        from depth_anything_v2.dpt import DepthAnythingV2  # noqa: F401

        DAV2_NATIVE = True
        return True
    except ImportError:
        DAV2_NATIVE = False
        return False


def build_model(cfg: TrainConfig) -> nn.Module:
    """Instantiate DAV2 (native metric) or HuggingFace fallback."""
    ensure_dav2_path(cfg.dav2_repo_dir)

    if DAV2_NATIVE:
        from depth_anything_v2.dpt import DepthAnythingV2

        model = DepthAnythingV2(**_DAV2_CFG[cfg.encoder], max_depth=cfg.max_depth)

        if cfg.pretrained_weights and os.path.exists(cfg.pretrained_weights):
            sd = torch.load(cfg.pretrained_weights, map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True)
            print(f"[Model] Loaded metric weights from {cfg.pretrained_weights}")
        else:
            try:
                from huggingface_hub import hf_hub_download

                fname = f"depth_anything_v2_metric_hypersim_{cfg.encoder}.pth"
                path = hf_hub_download(
                    repo_id="depth-anything/Depth-Anything-V2-Metric-Hypersim-Large",
                    filename=fname,
                    local_dir=os.path.join(cfg.checkpoints_dir, "pretrained"),
                )
                sd = torch.load(path, map_location="cpu", weights_only=True)
                model.load_state_dict(sd, strict=True)
                print(f"[Model] Auto-downloaded metric weights ({cfg.encoder}) from HuggingFace")
            except Exception as exc:
                print(f"[Model] Warning – metric weights not loaded: {exc}")
    else:
        if AutoModelForDepthEstimation is None:
            raise ImportError(
                "Neither native DAV2 nor transformers is available. "
                "Run scripts/setup_dav2.py or pip install transformers."
            )
        model = AutoModelForDepthEstimation.from_pretrained("LiheYoung/depth-anything-large-hf")
        print("[Model] HuggingFace relative-depth model loaded (fallback).")

    if cfg.load_checkpoint and os.path.exists(cfg.load_checkpoint):
        raw = torch.load(cfg.load_checkpoint, map_location="cpu", weights_only=False)
        sd = raw.state_dict() if hasattr(raw, "state_dict") else raw
        model.load_state_dict(sd, strict=False)
        print(f"[Model] Resumed from {cfg.load_checkpoint}")

    return model


def get_dav2_cfg(encoder: str) -> dict:
    return _DAV2_CFG[encoder]
