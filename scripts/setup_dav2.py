#!/usr/bin/env python3
"""
One-time setup: clone Depth Anything V2 (metric) and download pretrained weights.
"""

from __future__ import annotations

import argparse
import os
import site
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: str, check: bool = True) -> None:
    print(f"\n>>> {cmd}")
    result = subprocess.run(cmd, shell=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")


def main() -> None:
    p = argparse.ArgumentParser(description="Setup Depth Anything V2 metric backend")
    p.add_argument("--repo_dir", default=str(ROOT / "external" / "Depth-Anything-V2"))
    p.add_argument("--weights_dir", default=str(ROOT / "checkpoints" / "pretrained"))
    p.add_argument("--encoder", default="vitl")
    args = p.parse_args()

    run("pip install timm huggingface_hub --quiet", check=False)

    if not os.path.exists(args.repo_dir):
        run(f"git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2 {args.repo_dir}")
    else:
        print(f"[Setup] Repo exists: {args.repo_dir}")

    metric_dir = os.path.join(args.repo_dir, "metric_depth")
    if metric_dir not in sys.path:
        sys.path.insert(0, metric_dir)

    try:
        site_pkgs = site.getsitepackages()[0]
        with open(os.path.join(site_pkgs, "depth_anything_v2.pth"), "w") as f:
            f.write(metric_dir + "\n")
    except Exception as exc:
        print(f"[Setup] Could not write .pth path file: {exc}")

    os.makedirs(args.weights_dir, exist_ok=True)
    weights_file = os.path.join(args.weights_dir, f"depth_anything_v2_metric_hypersim_{args.encoder}.pth")

    if not os.path.exists(weights_file):
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id="depth-anything/Depth-Anything-V2-Metric-Hypersim-Large",
            filename=os.path.basename(weights_file),
            local_dir=args.weights_dir,
        )
        print(f"[Setup] Downloaded weights → {weights_file}")
    else:
        print(f"[Setup] Weights present: {weights_file}")

    from depth_anything_v2.dpt import DepthAnythingV2  # noqa: F401

    print("[Setup] ✓ Native DAV2 metric backend ready")
    print(f"  --pretrained_weights {weights_file}")


if __name__ == "__main__":
    main()
