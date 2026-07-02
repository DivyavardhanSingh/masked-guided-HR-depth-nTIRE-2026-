#!/usr/bin/env python3
"""Generate test.txt from NTIRE test_mono_nogt folder layout."""

from __future__ import annotations

import argparse
import os
from glob import glob


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare test image path list")
    p.add_argument("--dataset_dir", default="./dataset/test_mono_nogt")
    p.add_argument("--output", default="./dataset_paths/test.txt")
    args = p.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        for cat in sorted(os.listdir(args.dataset_dir)):
            cat_path = os.path.join(args.dataset_dir, cat)
            if not os.path.isdir(cat_path):
                continue
            for cam_id in ("00", "02"):
                cam_folder = os.path.join(cat_path, f"camera_{cam_id}")
                if os.path.exists(cam_folder):
                    for img_path in sorted(glob(os.path.join(cam_folder, "*.png"))):
                        f.write(f"{os.path.abspath(img_path)}\n")

    print(f"✓ Saved {args.output}")


if __name__ == "__main__":
    main()
