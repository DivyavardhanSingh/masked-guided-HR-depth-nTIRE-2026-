#!/usr/bin/env python3
"""Create overlapping training patches from Booster Tabletop manifests."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import TrainConfig
from src.patching import EMPatches


def parse_args():
    cfg = TrainConfig.from_yaml()
    p = argparse.ArgumentParser(description="Build patch-based training dataset")
    p.add_argument("--config", default=cfg.config_path)
    p.add_argument("--dataset_txt", required=True, help="Manifest: <image> <depth.npy> <mask>")
    p.add_argument("--save_dir", default="./dataset/train")
    p.add_argument("--output_txt", default="./dataset_paths/train_extended.txt")
    p.add_argument("--patch_size", type=int, default=cfg.patch_size)
    p.add_argument("--overlap", type=float, default=cfg.patch_overlap)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    emp = EMPatches()
    save_dir = os.path.abspath(args.save_dir)
    output_txt = os.path.abspath(args.output_txt)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)

    with open(output_txt, "w") as fout:
        with open(args.dataset_txt) as fin:
            for line in tqdm(fin, desc="Patching"):
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                image_path, target_path, mask_path = parts[:3]
                tom_path = parts[3] if len(parts) >= 4 else None

                img = np.array(Image.open(image_path))
                mask = np.array(Image.open(mask_path))
                depth = np.load(target_path)
                tom = np.load(tom_path).astype(bool) if tom_path else None

                img_patches, _ = emp.extract_patches(img, args.patch_size, overlap=args.overlap)
                mask_patches, _ = emp.extract_patches(mask, args.patch_size, overlap=args.overlap)
                depth_patches, _ = emp.extract_patches(depth, args.patch_size, overlap=args.overlap)
                tom_patches, _ = (
                    emp.extract_patches(tom.astype(np.uint8), args.patch_size, overlap=args.overlap)
                    if tom is not None
                    else ([None] * len(img_patches), [])
                )

                folder = os.path.basename(os.path.dirname(os.path.dirname(image_path)))
                if folder == "raw_training_data":
                    folder = os.path.basename(os.path.dirname(image_path))
                dir_path = os.path.join(save_dir, folder)
                os.makedirs(dir_path, exist_ok=True)
                stem = os.path.splitext(os.path.basename(image_path))[0]

                for i, (p_img, p_mask, p_depth, p_tom) in enumerate(
                    zip(img_patches, mask_patches, depth_patches, tom_patches)
                ):
                    if p_depth.max() == p_depth.min() or np.sum(p_mask) == 0:
                        continue
                    p_img_path = os.path.join(dir_path, f"{stem}_{i}_img.npy")
                    p_depth_path = os.path.join(dir_path, f"{stem}_{i}_depth.npy")
                    p_mask_path = os.path.join(dir_path, f"{stem}_{i}_mask.npy")
                    np.save(p_img_path, p_img)
                    np.save(p_depth_path, p_depth)
                    np.save(p_mask_path, p_mask)
                    if p_tom is not None:
                        p_tom_path = os.path.join(dir_path, f"{stem}_{i}_tom.npy")
                        np.save(p_tom_path, p_tom.astype(bool))
                        fout.write(f"{p_img_path} {p_depth_path} {p_mask_path} {p_tom_path}\n")
                    else:
                        fout.write(f"{p_img_path} {p_depth_path} {p_mask_path}\n")

    print(f"✓ Wrote patch manifest: {output_txt}")


if __name__ == "__main__":
    main()
