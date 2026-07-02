"""Configuration loader for Mask-Guided HR Depth."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


def _deep_get(cfg: dict, *keys: str, default: Any = None) -> Any:
    node = cfg
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


@dataclass
class TrainConfig:
    """Runtime configuration merged from YAML and CLI overrides."""

    # paths
    train_txt: str = "./dataset_paths/train_extended.txt"
    test_txt: str = "./dataset_paths/test.txt"
    checkpoints_dir: str = "./checkpoints"
    pretrained_weights: Optional[str] = None
    load_checkpoint: Optional[str] = None
    dav2_repo_dir: str = "./external/Depth-Anything-V2"

    # model
    encoder: str = "vitl"
    max_depth: float = 20.0
    input_size: int = 518

    # data
    depth_scale: float = 1.0
    val_split: float = 0.2
    patch_size: int = 1400
    patch_overlap: float = 0.2

    # loss
    w_silog: float = 1.0
    w_grad: float = 0.8
    w_l1: float = 0.2
    tom_weight: float = 5.0
    grad_scales: int = 2

    # training
    batch_size: int = 2
    epochs: int = 25
    lr_backbone: float = 5e-6
    lr_head: float = 1e-4
    weight_decay: float = 5e-3
    amp: bool = True
    patience: int = 5
    save_every: int = 2
    freeze_backbone_epochs: int = 2
    seed: int = 42
    gpu_ids: str = "0"
    use_ddp: bool = False
    local_rank: int = 0

    # inference-only
    scene_max_cm: float = 200.0
    use_tta: bool = True
    use_amp: bool = True
    invert: bool = False
    output_width: Optional[int] = None
    output_height: Optional[int] = None

    config_path: str = field(default=str(DEFAULT_CONFIG), repr=False)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "TrainConfig":
        path = Path(path or DEFAULT_CONFIG)
        if not path.exists():
            return cls()

        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        return cls(
            train_txt=_deep_get(raw, "paths", "train_txt", default=cls.train_txt),
            test_txt=_deep_get(raw, "paths", "test_txt", default=cls.test_txt),
            checkpoints_dir=_deep_get(raw, "paths", "checkpoints_dir", default=cls.checkpoints_dir),
            pretrained_weights=_deep_get(raw, "paths", "pretrained_weights"),
            load_checkpoint=_deep_get(raw, "paths", "load_checkpoint"),
            dav2_repo_dir=_deep_get(raw, "paths", "dav2_repo_dir", default=cls.dav2_repo_dir),
            encoder=_deep_get(raw, "model", "encoder", default=cls.encoder),
            max_depth=float(_deep_get(raw, "model", "max_depth", default=cls.max_depth)),
            input_size=int(_deep_get(raw, "model", "input_size", default=cls.input_size)),
            depth_scale=float(_deep_get(raw, "data", "depth_scale", default=cls.depth_scale)),
            val_split=float(_deep_get(raw, "data", "val_split", default=cls.val_split)),
            patch_size=int(_deep_get(raw, "data", "patch_size", default=cls.patch_size)),
            patch_overlap=float(_deep_get(raw, "data", "patch_overlap", default=cls.patch_overlap)),
            w_silog=float(_deep_get(raw, "loss", "w_silog", default=cls.w_silog)),
            w_grad=float(_deep_get(raw, "loss", "w_grad", default=cls.w_grad)),
            w_l1=float(_deep_get(raw, "loss", "w_l1", default=cls.w_l1)),
            tom_weight=float(_deep_get(raw, "loss", "tom_weight", default=cls.tom_weight)),
            grad_scales=int(_deep_get(raw, "loss", "grad_scales", default=cls.grad_scales)),
            batch_size=int(_deep_get(raw, "training", "batch_size", default=cls.batch_size)),
            epochs=int(_deep_get(raw, "training", "epochs", default=cls.epochs)),
            lr_backbone=float(_deep_get(raw, "training", "lr_backbone", default=cls.lr_backbone)),
            lr_head=float(_deep_get(raw, "training", "lr_head", default=cls.lr_head)),
            weight_decay=float(_deep_get(raw, "training", "weight_decay", default=cls.weight_decay)),
            amp=bool(_deep_get(raw, "training", "amp", default=cls.amp)),
            patience=int(_deep_get(raw, "training", "patience", default=cls.patience)),
            save_every=int(_deep_get(raw, "training", "save_every", default=cls.save_every)),
            freeze_backbone_epochs=int(
                _deep_get(raw, "training", "freeze_backbone_epochs", default=cls.freeze_backbone_epochs)
            ),
            seed=int(_deep_get(raw, "training", "seed", default=cls.seed)),
            gpu_ids=str(_deep_get(raw, "training", "gpu_ids", default=cls.gpu_ids)),
            use_ddp=bool(_deep_get(raw, "training", "use_ddp", default=cls.use_ddp)),
            scene_max_cm=float(_deep_get(raw, "inference", "scene_max_cm", default=cls.scene_max_cm)),
            use_tta=bool(_deep_get(raw, "inference", "use_tta", default=cls.use_tta)),
            use_amp=bool(_deep_get(raw, "inference", "use_amp", default=cls.use_amp)),
            invert=bool(_deep_get(raw, "inference", "invert", default=cls.invert)),
            output_width=_deep_get(raw, "inference", "output_width"),
            output_height=_deep_get(raw, "inference", "output_height"),
            config_path=str(path.resolve()),
        )

    def resolve_paths(self) -> None:
        """Convert relative paths to absolute paths from project root."""
        for attr in ("train_txt", "test_txt", "checkpoints_dir", "pretrained_weights",
                     "load_checkpoint", "dav2_repo_dir", "config_path"):
            val = getattr(self, attr, None)
            if val and not os.path.isabs(val):
                setattr(self, attr, str((ROOT / val).resolve()))
