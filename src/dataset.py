"""Dataset and collation for Booster Tabletop fine-tuning."""

from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import Compose as TorchCompose
from torchvision.transforms import functional as TF

from src.model import DAV2_NATIVE


class BoosterDepthDataset(Dataset):
  """
  Booster Tabletop dataset loader.

  Each line in the manifest:
      <image.npy> <depth.npy> <valid_mask.npy> [<tom_mask.npy>]
  """

  def __init__(
      self,
      file_path: str,
      augment: bool = False,
      input_size: int = 518,
      depth_scale: float = 1.0,
  ):
      self.augment = augment
      self.input_size = input_size
      self.depth_scale = depth_scale
      self.samples: list[list[str]] = []

      if not os.path.exists(file_path):
          raise FileNotFoundError(f"Dataset file not found: {file_path}")

      with open(file_path) as f:
          for line in f:
              parts = line.strip().split()
              if len(parts) >= 3:
                  self.samples.append(parts)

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

  def __len__(self) -> int:
      return len(self.samples)

  @staticmethod
  def _npy_to_rgb(path: str) -> np.ndarray:
      arr = np.load(path)
      if arr.dtype != np.uint8:
          lo, hi = arr.min(), arr.max()
          arr = ((arr - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
      if arr.ndim == 2:
          arr = np.stack([arr] * 3, axis=-1)
      return arr[..., :3]

  def _preprocess(self, img: np.ndarray) -> torch.Tensor:
      if DAV2_NATIVE:
          sample = self._tfm({"image": img.astype(np.float32) / 255.0})
          return torch.from_numpy(sample["image"]).float()
      out = self._hf(images=img, return_tensors="pt")
      return out["pixel_values"].squeeze(0).float()

  def __getitem__(self, idx: int):
      parts = self.samples[idx]
      try:
          raw = self._npy_to_rgb(parts[0])
          tgt = np.load(parts[1]).astype(np.float32) * self.depth_scale
          msk = np.load(parts[2]).astype(bool)
          tom = np.load(parts[3]).astype(bool) if len(parts) >= 4 else None
      except Exception as exc:
          print(f"[Dataset] Load error idx={idx}: {exc}")
          return self.__getitem__((idx + 1) % len(self))

      if self.augment:
          import cv2

          if random.random() < 0.3:
              h, w = raw.shape[:2]
              scale = random.uniform(0.8, 1.0)
              nh, nw = int(h * scale), int(w * scale)
              y0 = random.randint(0, h - nh)
              x0 = random.randint(0, w - nw)
              raw = cv2.resize(raw[y0 : y0 + nh, x0 : x0 + nw], (w, h), interpolation=cv2.INTER_LANCZOS4)
              tgt = cv2.resize(tgt[y0 : y0 + nh, x0 : x0 + nw], (w, h), interpolation=cv2.INTER_NEAREST)
              msk = cv2.resize(
                  msk[y0 : y0 + nh, x0 : x0 + nw].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
              ).astype(bool)
              if tom is not None:
                  tom = cv2.resize(
                      tom[y0 : y0 + nh, x0 : x0 + nw].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
                  ).astype(bool)

          if random.random() < 0.5:
              raw = np.ascontiguousarray(raw[:, ::-1, :])
              tgt = np.ascontiguousarray(tgt[:, ::-1])
              msk = np.ascontiguousarray(msk[:, ::-1])
              if tom is not None:
                  tom = np.ascontiguousarray(tom[:, ::-1])

          img_t = torch.from_numpy(raw).permute(2, 0, 1).float() / 255.0
          img_t = TF.adjust_brightness(img_t, 1.0 + random.uniform(-0.20, 0.20))
          img_t = TF.adjust_contrast(img_t, 1.0 + random.uniform(-0.20, 0.20))
          img_t = TF.adjust_saturation(img_t, 1.0 + random.uniform(-0.20, 0.20))
          raw = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

          if random.random() < 0.2:
              noise = np.random.normal(0, 5, raw.shape).astype(np.int16)
              raw = np.clip(raw.astype(np.int16) + noise, 0, 255).astype(np.uint8)

      pv = self._preprocess(raw)
      tgt_t = torch.from_numpy(tgt).float()
      msk_t = torch.from_numpy(msk).bool()
      tom_t = torch.from_numpy(tom).bool() if tom is not None else torch.zeros_like(msk_t)

      return pv, tgt_t, msk_t, tom_t


def _pad_to_max(tensors: list[torch.Tensor]) -> torch.Tensor:
    mh = max(t.shape[-2] for t in tensors)
    mw = max(t.shape[-1] for t in tensors)
    padded = [F.pad(t, (0, mw - t.shape[-1], 0, mh - t.shape[-2])) for t in tensors]
    return torch.stack(padded)


def collate_fn(batch):
    pv, tgts, masks, toms = zip(*batch)
    return (
        _pad_to_max(list(pv)),
        _pad_to_max(list(tgts)),
        _pad_to_max(list(masks)).bool(),
        _pad_to_max(list(toms)).bool(),
    )
