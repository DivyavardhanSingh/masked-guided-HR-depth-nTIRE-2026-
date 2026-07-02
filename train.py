#!/usr/bin/env python3
"""Train Depth Anything V2 with mask-guided CombinedDepthLoss."""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import TrainConfig
from src.dataset import BoosterDepthDataset, collate_fn
from src.model import build_model, ensure_dav2_path
from src.trainer import Trainer
from src.utils import set_seed, unwrap


def parse_args() -> TrainConfig:
    cfg = TrainConfig.from_yaml()
    p = argparse.ArgumentParser(description="Mask-Guided HR Depth — Training")

    p.add_argument("--config", default=cfg.config_path, help="Path to YAML config")
    p.add_argument("--train_txt", default=cfg.train_txt)
    p.add_argument("--checkpoints_dir", default=cfg.checkpoints_dir)
    p.add_argument("--pretrained_weights", default=cfg.pretrained_weights)
    p.add_argument("--load_checkpoint", default=cfg.load_checkpoint)
    p.add_argument("--encoder", default=cfg.encoder, choices=["vits", "vitb", "vitl"])
    p.add_argument("--max_depth", type=float, default=cfg.max_depth)
    p.add_argument("--depth_scale", type=float, default=cfg.depth_scale)
    p.add_argument("--batch_size", type=int, default=cfg.batch_size)
    p.add_argument("--epochs", type=int, default=cfg.epochs)
    p.add_argument("--lr_backbone", type=float, default=cfg.lr_backbone)
    p.add_argument("--lr_head", type=float, default=cfg.lr_head)
    p.add_argument("--weight_decay", type=float, default=cfg.weight_decay)
    p.add_argument("--input_size", type=int, default=cfg.input_size)
    p.add_argument("--amp", action="store_true", default=cfg.amp)
    p.add_argument("--patience", type=int, default=cfg.patience)
    p.add_argument("--save_every", type=int, default=cfg.save_every)
    p.add_argument("--gpu_ids", default=cfg.gpu_ids)
    p.add_argument("--use_ddp", action="store_true", default=cfg.use_ddp)
    p.add_argument("--local_rank", type=int, default=0)

    args = p.parse_args()
    cfg = TrainConfig.from_yaml(args.config)
    cfg.train_txt = args.train_txt
    cfg.checkpoints_dir = args.checkpoints_dir
    cfg.pretrained_weights = args.pretrained_weights
    cfg.load_checkpoint = args.load_checkpoint
    cfg.encoder = args.encoder
    cfg.max_depth = args.max_depth
    cfg.depth_scale = args.depth_scale
    cfg.batch_size = args.batch_size
    cfg.epochs = args.epochs
    cfg.lr_backbone = args.lr_backbone
    cfg.lr_head = args.lr_head
    cfg.weight_decay = args.weight_decay
    cfg.input_size = args.input_size
    cfg.amp = args.amp
    cfg.patience = args.patience
    cfg.save_every = args.save_every
    cfg.gpu_ids = args.gpu_ids
    cfg.use_ddp = args.use_ddp
    cfg.local_rank = args.local_rank
    cfg.resolve_paths()
    return cfg


def main() -> None:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    cfg = parse_args()
    set_seed(cfg.seed)
    ensure_dav2_path(cfg.dav2_repo_dir)

    if cfg.use_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", cfg.local_rank))
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        gpu_ids = [int(g) for g in cfg.gpu_ids.split(",") if g.strip().isdigit() and torch.cuda.is_available()]
        device = torch.device(f"cuda:{gpu_ids[0]}" if gpu_ids else "cpu")
        local_rank = 0
        gpu_ids = gpu_ids or []

    model = build_model(cfg).to(device)
    if cfg.use_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    elif len(gpu_ids) > 1:
        model = nn.DataParallel(model, device_ids=gpu_ids)

    total = sum(p.numel() for p in unwrap(model).parameters())
    trainable = sum(p.numel() for p in unwrap(model).parameters() if p.requires_grad)
    print(f"[Model] {total/1e6:.1f}M params | {trainable/1e6:.1f}M trainable")

    txt = cfg.train_txt
    base = BoosterDepthDataset(txt, augment=False, input_size=cfg.input_size, depth_scale=cfg.depth_scale)
    n = len(base)
    rng = torch.Generator().manual_seed(cfg.seed)
    idx = torch.randperm(n, generator=rng).tolist()
    val_n = int(cfg.val_split * n)
    v_idx, tr_idx = idx[:val_n], idx[val_n:]

    ds_tr = Subset(
        BoosterDepthDataset(txt, augment=True, input_size=cfg.input_size, depth_scale=cfg.depth_scale), tr_idx
    )
    ds_vl = Subset(
        BoosterDepthDataset(txt, augment=False, input_size=cfg.input_size, depth_scale=cfg.depth_scale), v_idx
    )
    print(f"[Data] Train={len(ds_tr)}  Val={len(ds_vl)}  manifest={txt}")

    kw = dict(collate_fn=collate_fn, pin_memory=True, persistent_workers=True)
    if cfg.use_ddp:
        dl_tr = DataLoader(ds_tr, cfg.batch_size, sampler=DistributedSampler(ds_tr, shuffle=True), num_workers=4, **kw)
        dl_vl = DataLoader(ds_vl, cfg.batch_size, sampler=DistributedSampler(ds_vl, shuffle=False), num_workers=2, **kw)
    else:
        dl_tr = DataLoader(ds_tr, cfg.batch_size, shuffle=True, num_workers=4, **kw)
        dl_vl = DataLoader(ds_vl, cfg.batch_size, shuffle=False, num_workers=2, **kw)

    try:
        Trainer(cfg, model, dl_tr, dl_vl, device).train()
    finally:
        if cfg.use_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
