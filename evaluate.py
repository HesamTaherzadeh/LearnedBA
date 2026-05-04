#!/usr/bin/env python3
"""Evaluate a saved checkpoint and visualize results.

Usage:
    python evaluate.py --config configs/sh_pks_dpp_curriculum.yaml \
                       --checkpoint outputs/sh_pks_dpp_curriculum.npz
"""
import argparse
import numpy as np
import torch

from omegaconf import OmegaConf

from core.context import ExperimentContext
from core.geometry import compute_full_rmse
from data.bal_loader import download_and_parse_bal
from visualization.plots import plot_points_3d


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved BA checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    data = np.load(args.checkpoint)

    opt_cameras = data["cameras"]
    opt_points = data["points"]
    initial_points = data.get("initial_points", opt_points)

    _, _, observations = download_and_parse_bal(
        url=cfg.dataset.url,
        cache_path=cfg.dataset.cache_path,
    )

    with ExperimentContext(cfg) as ctx:
        rmse = compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
        ctx.set_final_rmse(rmse)
        print(f"Reprojection RMSE: {rmse:.6f} px")

        if "final_rmse" in data:
            print(f"Stored RMSE at save time: {float(data['final_rmse']):.6f} px")

        plot_points_3d(
            initial_points,
            opt_points,
            title=f"BA — {cfg.method}   RMSE={rmse:.4f} px",
        )


if __name__ == "__main__":
    main()
