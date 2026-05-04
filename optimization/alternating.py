"""High-precision alternating polish: alternate between camera and point updates."""
import numpy as np
import torch
from omegaconf import DictConfig

from core.context import ExperimentContext
from core.geometry import compute_full_rmse
from core.sampling import make_observation_chunks, make_point_chunks
from optimization.cameras import optimize_cameras_on_chunks
from optimization.points import optimize_points_on_chunks


def run_alternating_polish(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    cfg: DictConfig,
    ctx: ExperimentContext,
) -> tuple[np.ndarray, np.ndarray]:
    opt = cfg.optimization
    num_polish = opt.get("num_polish_iterations", 5)
    chunk_size = opt.get("chunk_size", 1000)
    pts_per_chunk = opt.get("points_per_chunk", 200)
    k_obs = opt.get("num_sampled_obs_chunks", 10)
    k_pts = opt.get("num_sampled_point_chunks", 8)
    step_size = opt.get("step_size", 0.03)
    inner_iters = opt.get("max_iterations", 3)

    num_obs = observations_np.shape[0]
    num_pts = points_np.shape[0]

    obs_chunks = make_observation_chunks(num_obs, chunk_size)
    point_chunks = make_point_chunks(num_pts, pts_per_chunk)

    opt_cameras = cameras_np.copy()
    opt_points = points_np.copy()

    for i in range(num_polish):
        ctx.log(f"[Polish {i+1}/{num_polish}] camera update ...")
        sampled_obs = obs_chunks[: min(k_obs, len(obs_chunks))]
        opt_cameras = optimize_cameras_on_chunks(
            opt_cameras, opt_points, observations_np, sampled_obs,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=inner_iters, step_size=step_size,
        )

        ctx.log(f"[Polish {i+1}/{num_polish}] point update ...")
        sampled_pts = point_chunks[: min(k_pts, len(point_chunks))]
        opt_points = optimize_points_on_chunks(
            opt_cameras, opt_points, observations_np, sampled_pts,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=inner_iters, step_size=step_size,
        )

        rmse = compute_full_rmse(opt_cameras, opt_points, observations_np, ctx.device, ctx.dtype)
        ctx.log(f"[Polish {i+1}/{num_polish}] RMSE = {rmse:.6f} px")

    return opt_cameras, opt_points
