"""Training utilities and evaluation metrics."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class RunningAverage:
    avg: float = 0.0
    count: int = 0

    def append(self, value: float) -> None:
        self.avg = (value + self.count * self.avg) / (self.count + 1)
        self.count += 1

    def get_value(self) -> float:
        return self.avg


@dataclass
class RunningAverageDict:
    _dict: dict[str, RunningAverage] | None = None

    def update(self, new_dict: dict | None) -> None:
        if new_dict is None:
            return
        if self._dict is None:
            self._dict = {k: RunningAverage() for k in new_dict}
        for key, value in new_dict.items():
            if key not in self._dict:
                self._dict[key] = RunningAverage()
            self._dict[key].append(value)

    def get_value(self) -> dict[str, float] | None:
        if self._dict is None:
            return None
        return {k: v.get_value() for k, v in self._dict.items()}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    from torch.nn.parallel import DistributedDataParallel as DDP

    if isinstance(model, (torch.nn.DataParallel, DDP)):
        return model.module
    return model


def lse_align(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Least-squares scale+shift alignment (NTIRE mono protocol)."""
    p = pred[mask] if mask is not None else pred.flatten()
    t = target[mask] if mask is not None else target.flatten()
    if len(p) < 2:
        return pred
    A = np.stack([p, np.ones_like(p)], axis=1)
    sol, *_ = np.linalg.lstsq(A, t, rcond=None)
    s, shift = max(float(sol[0]), 1e-6), float(sol[1])
    return np.clip(s * pred + shift, 1e-3, None)


def compute_errors(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    thresh = np.maximum((gt / pred), (pred / gt))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25**2).mean()
    a3 = (thresh < 1.25**3).mean()

    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel = np.mean(((gt - pred) ** 2) / gt)
    rmse = np.sqrt(((gt - pred) ** 2).mean())
    rmse_log = np.sqrt(((np.log(gt) - np.log(pred)) ** 2).mean())

    err = np.log(pred) - np.log(gt)
    silog = np.sqrt(np.mean(err**2) - np.mean(err) ** 2) * 100
    log_10 = (np.abs(np.log10(gt) - np.log10(pred))).mean()

    return dict(
        a1=a1,
        a2=a2,
        a3=a3,
        abs_rel=abs_rel,
        rmse=rmse,
        log_10=log_10,
        rmse_log=rmse_log,
        silog=silog,
        sq_rel=sq_rel,
    )
