"""Inference engine with test-time augmentation."""

from __future__ import annotations

import os
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.cuda.amp import autocast
from torchvision.transforms import Compose as TorchCompose
from tqdm import tqdm

from src.config import TrainConfig
from src.model import DAV2_NATIVE, build_model, get_dav2_cfg

MAX_DEPTH_CM = 1000.0


class Preprocessor:
    def __init__(self, input_size: int = 518):
        self.input_size = input_size
        if DAV2_NATIVE:
            from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize

            self._tfm = TorchCompose([
                Resize(
                    input_size,
                    input_size,
                    keep_aspect_ratio=False,
                    ensure_multiple_of=14,
                    resize_method="lower_bound",
                ),
                NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                PrepareForNet(),
            ])
        else:
            from transformers import AutoImageProcessor

            self._hf = AutoImageProcessor.from_pretrained("LiheYoung/depth-anything-large-hf")

    def __call__(self, img_uint8: np.ndarray) -> torch.Tensor:
        if DAV2_NATIVE:
            sample = self._tfm({"image": img_uint8.astype(np.float32) / 255.0})
            return torch.from_numpy(sample["image"]).float()
        out = self._hf(images=img_uint8, return_tensors="pt")
        return out["pixel_values"].squeeze(0).float()


class HFWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).predicted_depth


def _remap_state_dict(sd: dict) -> dict:
    for prefix in ("module.", "model."):
        if any(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix) :] if k.startswith(prefix) else k: v for k, v in sd.items()}
    return sd


def load_model_from_checkpoint(cfg: TrainConfig, device: torch.device) -> nn.Module:
    ckpt_path = cfg.load_checkpoint or os.path.join(cfg.checkpoints_dir, "model_best.pt")

    if DAV2_NATIVE:
        from depth_anything_v2.dpt import DepthAnythingV2

        model = DepthAnythingV2(**get_dav2_cfg(cfg.encoder), max_depth=cfg.max_depth)
    else:
        from transformers import AutoModelForDepthEstimation

        model = HFWrapper(AutoModelForDepthEstimation.from_pretrained("LiheYoung/depth-anything-large-hf"))

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.state_dict() if hasattr(raw, "state_dict") else raw
    model.load_state_dict(_remap_state_dict(sd), strict=False)
    print(f"[Inference] Loaded checkpoint: {ckpt_path}")
    return model.to(device).eval()


def depth_to_cm(
    depth_raw: np.ndarray,
    scene_max_cm: float,
    invert: bool = False,
) -> np.ndarray:
    if DAV2_NATIVE and not invert:
        depth_cm = depth_raw * 100.0
    else:
        p1 = float(np.percentile(depth_raw, 1))
        p99 = float(np.percentile(depth_raw, 99))
        if p99 - p1 < 1e-8:
            return np.zeros_like(depth_raw, dtype=np.float32)
        depth_norm = (np.clip(depth_raw, p1, p99) - p1) / (p99 - p1)
        depth_cm = (1.0 - depth_norm) * scene_max_cm

    return np.clip(depth_cm, 0.0, MAX_DEPTH_CM).astype(np.float32)


class InferenceEngine:
    def __init__(
        self,
        model: nn.Module,
        preprocessor: Preprocessor,
        device: torch.device,
        use_tta: bool = True,
        amp: bool = True,
    ):
        self.model = model
        self.prep = preprocessor
        self.device = device
        self.tta = use_tta
        self.amp = amp and device.type == "cuda"

    @torch.no_grad()
    def _pass(self, img_uint8: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
        pv = self.prep(img_uint8).unsqueeze(0).to(self.device)
        with autocast(enabled=self.amp):
            depth = self.model(pv)
        if depth.dim() == 2:
            depth = depth.unsqueeze(0).unsqueeze(0)
        elif depth.dim() == 3:
            depth = depth.unsqueeze(1)
        depth = F.interpolate(depth.float(), size=out_hw, mode="bilinear", align_corners=False)
        return np.clip(depth.squeeze().cpu().numpy(), 1e-3, None)

    @torch.no_grad()
    def predict(self, img_uint8: np.ndarray) -> np.ndarray:
        orig_hw = img_uint8.shape[:2]
        preds = [self._pass(img_uint8, orig_hw)]

        if self.tta:
            img_flip = np.ascontiguousarray(img_uint8[:, ::-1, :])
            d_flip = self._pass(img_flip, orig_hw)
            preds.append(d_flip[:, ::-1])

            h, w = orig_hw
            h2, w2 = int(h * 1.2), int(w * 1.2)
            img_large = cv2.resize(img_uint8, (w2, h2), interpolation=cv2.INTER_LANCZOS4)
            d_large = self._pass(img_large, (h2, w2))
            preds.append(cv2.resize(d_large, (w, h), interpolation=cv2.INTER_LINEAR))

        log_avg = np.mean([np.log(np.clip(p, 1e-6, None)) for p in preds], axis=0)
        return np.exp(log_avg).astype(np.float32)


def load_image(path: str) -> np.ndarray:
    if path.lower().endswith(".npy"):
        arr = np.load(path)
        if arr.dtype != np.uint8:
            lo, hi = arr.min(), arr.max()
            arr = ((arr - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        return arr[..., :3]
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot open image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_depth_png(depth_cm: np.ndarray, output_path: str) -> None:
    depth = np.clip(depth_cm.astype(np.float32), 0.0, 1000.0)
    depth_16bit = (depth / 1000.0 * 65535.0).astype(np.uint16)
    Image.fromarray(depth_16bit, mode="I;16").save(output_path)


def collect_image_paths(img_path: str) -> list[str]:
    img_path = os.path.abspath(img_path)
    if os.path.isfile(img_path) and img_path.endswith(".txt"):
        with open(img_path) as f:
            return [line.strip().split()[0] for line in f if line.strip() and not line.startswith("#")]
    if "*" in img_path:
        return sorted(glob(img_path))
    if os.path.isdir(img_path):
        return sorted(
            os.path.join(img_path, fn)
            for fn in os.listdir(img_path)
            if not fn.startswith(".") and fn.lower().endswith((".png", ".jpg", ".jpeg", ".npy"))
        )
    return [img_path]


def save_dir_for(filename: str, outdir: str) -> str:
    parts = filename.replace("\\", "/").split("/")
    if len(parts) >= 3:
        return os.path.join(outdir, parts[-3])
    if len(parts) >= 2:
        return os.path.join(outdir, parts[-2])
    return outdir


def run_inference(cfg: TrainConfig, img_path: str, outdir: str, checkpoint: str | None = None) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint:
        cfg.load_checkpoint = checkpoint

    from src.model import ensure_dav2_path

    ensure_dav2_path(cfg.dav2_repo_dir)

    model = load_model_from_checkpoint(cfg, device)
    prep = Preprocessor(input_size=cfg.input_size)
    engine = InferenceEngine(model, prep, device, use_tta=cfg.use_tta, amp=cfg.use_amp)

    filenames = collect_image_paths(img_path)
    os.makedirs(outdir, exist_ok=True)
    auto_invert = (not DAV2_NATIVE) or cfg.invert

    print(f"[Inference] Backend: {'Native DAV2' if DAV2_NATIVE else 'HuggingFace'}")
    print(f"[Inference] Images: {len(filenames)}  →  {outdir}")

    for filename in tqdm(filenames, desc="Inferring", unit="img"):
        if not os.path.exists(filename):
            print(f"[Warn] Not found, skipping: {filename}")
            continue

        img_rgb = load_image(filename)
        orig_h, orig_w = img_rgb.shape[:2]
        out_h = cfg.output_height or orig_h
        out_w = cfg.output_width or orig_w
        if (out_h, out_w) != (orig_h, orig_w):
            img_rgb = cv2.resize(img_rgb, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)

        depth_raw = engine.predict(img_rgb)
        depth_cm = depth_to_cm(depth_raw, scene_max_cm=cfg.scene_max_cm, invert=auto_invert)

        save_dir = save_dir_for(filename, outdir)
        os.makedirs(save_dir, exist_ok=True)
        png_path = os.path.join(save_dir, f"{Path(filename).stem}.png")
        save_depth_png(depth_cm, png_path)

    print(f"\n✓ Saved {len(filenames)} depth maps to {outdir}")
