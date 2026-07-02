#!/usr/bin/env python3
"""Run inference and generate NTIRE submission depth PNGs."""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import TrainConfig
from src.inference import run_inference


def parse_args() -> tuple[TrainConfig, str, str, str | None]:
    cfg = TrainConfig.from_yaml()
    p = argparse.ArgumentParser(description="Mask-Guided HR Depth — Inference")

    p.add_argument("--config", default=cfg.config_path)
    p.add_argument("--img-path", default=cfg.test_txt, help="Image list .txt, directory, glob, or single file")
    p.add_argument("--outdir", default="./outputs/depth")
    p.add_argument("-p", "--checkpoints", default=None, help="Fine-tuned .pt checkpoint")
    p.add_argument("--encoder", default=cfg.encoder, choices=["vits", "vitb", "vitl"])
    p.add_argument("--max_depth", type=float, default=cfg.max_depth)
    p.add_argument("--scene_max_cm", type=float, default=cfg.scene_max_cm)
    p.add_argument("--invert", action="store_true", default=cfg.invert)
    p.add_argument("--input_size", type=int, default=cfg.input_size)
    p.add_argument("-width", type=int, default=cfg.output_width)
    p.add_argument("-height", type=int, default=cfg.output_height)
    p.add_argument("--no_tta", action="store_true")
    p.add_argument("--no_amp", action="store_true")

    args = p.parse_args()
    cfg = TrainConfig.from_yaml(args.config)
    cfg.encoder = args.encoder
    cfg.max_depth = args.max_depth
    cfg.scene_max_cm = args.scene_max_cm
    cfg.invert = args.invert
    cfg.input_size = args.input_size
    cfg.output_width = args.width
    cfg.output_height = args.height
    cfg.use_tta = not args.no_tta
    cfg.use_amp = not args.no_amp
    cfg.resolve_paths()
    return cfg, args.img_path, args.outdir, args.checkpoints


def main() -> None:
    cfg, img_path, outdir, checkpoint = parse_args()
    run_inference(cfg, img_path=img_path, outdir=outdir, checkpoint=checkpoint)


if __name__ == "__main__":
    main()
