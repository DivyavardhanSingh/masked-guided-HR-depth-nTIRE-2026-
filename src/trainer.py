"""Training loop for mask-guided DAV2 fine-tuning."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.config import TrainConfig
from src.dataset import BoosterDepthDataset, collate_fn
from src.losses import CombinedDepthLoss
from src.model import DAV2_NATIVE
from src.utils import RunningAverageDict, compute_errors, lse_align, unwrap


class Trainer:
    def __init__(
        self,
        cfg: TrainConfig,
        model: nn.Module,
        dl_train: DataLoader,
        dl_val: DataLoader,
        device: torch.device,
    ):
        self.cfg = cfg
        self.model = model
        self.device = device
        self.dl_train = dl_train
        self.dl_val = dl_val

        self.criterion = CombinedDepthLoss(
            w_silog=cfg.w_silog,
            w_grad=cfg.w_grad,
            w_l1=cfg.w_l1,
            tom_weight=cfg.tom_weight,
            grad_scales=cfg.grad_scales,
        )

        raw = unwrap(model)
        if DAV2_NATIVE and hasattr(raw, "pretrained"):
            bb_ids = {id(p) for p in raw.pretrained.parameters()}
            bb = [p for p in raw.parameters() if id(p) in bb_ids]
            hd = [p for p in raw.parameters() if id(p) not in bb_ids]
            groups = [
                {"params": bb, "lr": cfg.lr_backbone, "name": "backbone"},
                {"params": hd, "lr": cfg.lr_head, "name": "head"},
            ]
        else:
            groups = [{"params": raw.parameters(), "lr": cfg.lr_head, "name": "all"}]

        self.opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
        self.sched_cos = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.opt, T_0=max(cfg.epochs // 2, 1), T_mult=1, eta_min=1e-7
        )
        self.sched_plat = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.opt, mode="min", factor=0.5, patience=2, min_lr=1e-7
        )
        self.scaler = GradScaler(enabled=cfg.amp)

        self.best_abs_rel = float("inf")
        self.no_improve = 0
        self.total_metrics = RunningAverageDict()
        self.is_main = (not cfg.use_ddp) or (dist.get_rank() == 0)

    def _dev(self, *tensors):
        return [t.to(self.device, non_blocking=True) for t in tensors]

    def _forward(self, pv: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        if DAV2_NATIVE:
            depth = self.model(pv)
        else:
            depth = self.model(pixel_values=pv).predicted_depth
        depth = F.interpolate(depth.unsqueeze(1), size=hw, mode="bilinear", align_corners=False).squeeze(1)
        return torch.clamp(depth, min=1e-3)

    def train_epoch(self, epoch: int) -> None:
        self.model.train()

        if DAV2_NATIVE and hasattr(unwrap(self.model), "pretrained"):
            freeze = epoch < self.cfg.freeze_backbone_epochs
            for p in unwrap(self.model).pretrained.parameters():
                p.requires_grad_(not freeze)
            if self.is_main:
                print(f"[Train] Backbone {'FROZEN' if freeze else 'unfrozen'} (epoch {epoch})")

        if self.cfg.use_ddp and hasattr(self.dl_train.sampler, "set_epoch"):
            self.dl_train.sampler.set_epoch(epoch)

        ep_loss = 0.0
        pbar = tqdm(self.dl_train, desc=f"Ep {epoch:02d} | loss=-.----", disable=not self.is_main, leave=True)

        for pv, tgt, vmsk, tmsk in pbar:
            pv, tgt, vmsk, tmsk = self._dev(pv, tgt, vmsk, tmsk)
            self.opt.zero_grad(set_to_none=True)

            with autocast(enabled=self.cfg.amp):
                depth = self._forward(pv, tgt.shape[-2:])
                loss = self.criterion(depth, tgt, vmsk, tmsk if tmsk.any() else None)

            if not torch.isfinite(loss):
                print("[Train] Non-finite loss, skipping batch.")
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.opt)
            self.scaler.update()

            ep_loss += loss.item()
            if self.is_main:
                pbar.set_description(f"Ep {epoch:02d} | loss={loss.item():.4f}")

        self.sched_cos.step(epoch)

        if self.is_main:
            lr_b = self.opt.param_groups[0]["lr"]
            lr_h = self.opt.param_groups[-1]["lr"]
            avg = ep_loss / max(len(self.dl_train), 1)
            print(f"[Train] Ep {epoch:02d}  avg_loss={avg:.5f}  lr_bb={lr_b:.2e}  lr_hd={lr_h:.2e}")

    def validate(self, epoch: int) -> float:
        self.model.eval()
        metrics = RunningAverageDict()

        with torch.no_grad():
            for pv, tgt, vmsk, tmsk in tqdm(
                self.dl_val, desc=f"Val  {epoch:02d}", disable=not self.is_main, leave=False
            ):
                pv, tgt, vmsk, tmsk = self._dev(pv, tgt, vmsk, tmsk)
                with autocast(enabled=self.cfg.amp):
                    depth = self._forward(pv, tgt.shape[-2:])

                for b in range(depth.shape[0]):
                    vm = vmsk[b].cpu().numpy().astype(bool)
                    if vm.sum() < 10:
                        continue
                    p_np = depth[b].float().cpu().numpy()
                    t_np = tgt[b].float().cpu().numpy()
                    p_aligned = lse_align(p_np, t_np, vm)
                    p_v = p_aligned[vm]
                    t_v = t_np[vm]
                    pos = (p_v > 0) & (t_v > 0)
                    if pos.sum() < 5:
                        continue
                    met = compute_errors(t_v[pos], p_v[pos])
                    metrics.update(met)
                    self.total_metrics.update(met)

        abs_rel = float("inf")
        if self.is_main:
            md = {k: round(v, 5) for k, v in (metrics.get_value() or {}).items()}
            abs_rel = md.get("abs_rel", float("inf"))
            print(f"[Val]  Ep {epoch:02d}  {md}")

            os.makedirs(self.cfg.checkpoints_dir, exist_ok=True)
            torch.save(unwrap(self.model).state_dict(), os.path.join(self.cfg.checkpoints_dir, "model_latest.pt"))

            if abs_rel < self.best_abs_rel:
                self.best_abs_rel = abs_rel
                self.no_improve = 0
                torch.save(unwrap(self.model).state_dict(), os.path.join(self.cfg.checkpoints_dir, "model_best.pt"))
                print(f"[Val]  ✓ Best model  abs_rel={abs_rel:.5f}  → model_best.pt")
            else:
                self.no_improve += 1

            if (epoch + 1) % self.cfg.save_every == 0:
                torch.save(
                    unwrap(self.model).state_dict(),
                    os.path.join(self.cfg.checkpoints_dir, f"model_ep{epoch:02d}.pt"),
                )

        self.sched_plat.step(abs_rel if abs_rel < float("inf") else 1.0)
        return abs_rel

    def train(self) -> None:
        for epoch in range(self.cfg.epochs):
            self.train_epoch(epoch)
            self.validate(epoch)
            if self.no_improve >= self.cfg.patience:
                if self.is_main:
                    print(f"[Train] Early stop after {self.no_improve} epochs without improvement.")
                break

        if self.is_main:
            final = {k: round(v, 5) for k, v in (self.total_metrics.get_value() or {}).items()}
            print(f"\n[Done] Average metrics across all epochs: {final}")
            print(f"[Done] Best abs_rel: {self.best_abs_rel:.5f}")
