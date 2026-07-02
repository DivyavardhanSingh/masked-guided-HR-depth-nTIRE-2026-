"""Loss functions for mask-guided depth fine-tuning."""

from __future__ import annotations

import torch
import torch.nn as nn


class SILogLoss(nn.Module):
    """Scale-invariant logarithmic loss (Eigen et al., NeurIPS 2014)."""

    def __init__(self, variance_focus: float = 0.85, eps: float = 1e-3):
        super().__init__()
        self.vf = variance_focus
        self.eps = eps

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pred = torch.clamp(pred, min=self.eps)
        target = torch.clamp(target, min=self.eps)

        p = pred[mask] if mask is not None else pred.flatten()
        t = target[mask] if mask is not None else target.flatten()

        if p.numel() < 2:
            return pred.sum() * 0.0

        d = torch.log(p) - torch.log(t)
        return torch.sqrt((d**2).mean() - self.vf * (d.mean() ** 2) + 1e-8) * 10.0


class MultiScaleGradientLoss(nn.Module):
    """Multi-scale gradient matching (MiDaS / DPT)."""

    def __init__(self, scales: int = 4):
        super().__init__()
        self.scales = scales

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        total = torch.tensor(0.0, device=pred.device)
        p = pred.unsqueeze(1).float()
        t = target.unsqueeze(1).float()

        for s in range(self.scales):
            step = 2**s
            p_dx = p[:, :, :, step:] - p[:, :, :, :-step]
            t_dx = t[:, :, :, step:] - t[:, :, :, :-step]
            p_dy = p[:, :, step:, :] - p[:, :, :-step, :]
            t_dy = t[:, :, step:, :] - t[:, :, :-step, :]
            diff_x = (p_dx - t_dx).abs()
            diff_y = (p_dy - t_dy).abs()

            if mask is not None:
                m = mask.unsqueeze(1).float()
                mx = m[:, :, :, step:] * m[:, :, :, :-step]
                my = m[:, :, step:, :] * m[:, :, :-step, :]
                total = total + (diff_x * mx).sum() / mx.sum().clamp(min=1)
                total = total + (diff_y * my).sum() / my.sum().clamp(min=1)
            else:
                total = total + diff_x.mean() + diff_y.mean()

        return total / self.scales


class CombinedDepthLoss(nn.Module):
    """
    Composite loss with ToM mask-guided gradient re-weighting.

    L_total = w_silog * L_SILog + w_grad * L_Grad + w_l1 * L_L1_weighted

    ToM pixels receive amplified Smooth-L1 gradients via tom_weight.
    The ToM mask is consumed only at training time.
    """

    def __init__(
        self,
        w_silog: float = 1.0,
        w_grad: float = 0.8,
        w_l1: float = 0.2,
        tom_weight: float = 5.0,
        grad_scales: int = 4,
    ):
        super().__init__()
        self.silog = SILogLoss()
        self.grad = MultiScaleGradientLoss(scales=grad_scales)
        self.smooth_l1 = nn.SmoothL1Loss(reduction="none", beta=0.1)
        self.w_silog = w_silog
        self.w_grad = w_grad
        self.w_l1 = w_l1
        self.tom_weight = tom_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
        tom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if valid_mask.sum() == 0:
            return pred.sum() * 0.0

        l_silog = self.silog(pred, target, valid_mask)
        l_grad = self.grad(pred, target, valid_mask)

        l1_map = self.smooth_l1(pred, target)
        wmap = valid_mask.float()
        if tom_mask is not None and tom_mask.any():
            wmap = wmap + tom_mask.float() * (self.tom_weight - 1.0)
        l_l1 = (l1_map * wmap).sum() / wmap.sum().clamp(min=1)

        return self.w_silog * l_silog + self.w_grad * l_grad + self.w_l1 * l_l1
