#!/usr/bin/env python3
"""Entry point: python train.py --config configs/<name>.yaml"""
import argparse
import gc
import os
import sys
import numpy as np
import torch

from omegaconf import OmegaConf

from core.context import ExperimentContext
from core.geometry import compute_full_rmse, compute_observation_residuals
from core.sampling import (
    make_observation_chunks,
    make_point_chunks,
    sample_random,
    sample_weighted,
    select_diverse_chunks,
    block_overlap_matrix_obs,
    block_overlap_matrix_points,
    add_age_exploration,
)
from core.scoring import (
    compute_obs_chunk_pks_scores,
    compute_point_chunk_pks_scores,
    compute_obs_chunk_sh_pks_scores,
    compute_point_chunk_sh_pks_scores,
)
from core.curriculum import get_curriculum_weight_mode
from core.models import train_pks_sampler_mlp, predict_pks_scores, PKSBlockSamplerMLP
from data.bal_loader import download_and_parse_bal
from optimization.cameras import optimize_cameras, optimize_cameras_on_chunks
from optimization.points import optimize_points, optimize_points_on_chunks
from optimization.alternating import run_alternating_polish


# ---------------------------------------------------------------------------
# Method implementations
# ---------------------------------------------------------------------------

def run_batch_baseline(cfg, ctx: ExperimentContext, cameras, points, observations):
    opt = cfg.optimization
    opt_cameras = cameras.copy()
    opt_points = points.copy()

    ctx.log(f"Initial RMSE: {compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype):.6f} px")

    for outer in range(opt.num_outer_iterations):
        ctx.log(f"Iteration {outer+1}/{opt.num_outer_iterations} — camera update")
        opt_cameras = optimize_cameras(
            opt_cameras, opt_points, observations,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations,
            step_size=opt.step_size,
            chunk_size=opt.chunk_size,
        )
        ctx.log(f"Iteration {outer+1}/{opt.num_outer_iterations} — point update")
        opt_points = optimize_points(
            opt_cameras, opt_points, observations,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations,
            step_size=opt.step_size,
            points_per_chunk=opt.points_per_chunk,
        )
        rmse = compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
        ctx.log(f"RMSE after iteration {outer+1}: {rmse:.6f} px")

    return opt_cameras, opt_points


def run_stochastic_uniform(cfg, ctx: ExperimentContext, cameras, points, observations):
    opt = cfg.optimization
    smp = cfg.sampling
    num_obs = observations.shape[0]
    num_pts = points.shape[0]

    opt_cameras = cameras.copy()
    opt_points = points.copy()

    obs_chunks = make_observation_chunks(num_obs, opt.chunk_size)
    point_chunks = make_point_chunks(num_pts, opt.points_per_chunk)

    ctx.log(f"Initial RMSE: {compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype):.6f} px")

    for outer in range(opt.num_outer_iterations):
        sampled_obs = sample_random(obs_chunks, smp.num_sampled_obs_chunks)
        sampled_pts = sample_random(point_chunks, smp.num_sampled_point_chunks)

        ctx.log(f"Iter {outer+1} — camera update ({len(sampled_obs)} obs chunks)")
        opt_cameras = optimize_cameras_on_chunks(
            opt_cameras, opt_points, observations, sampled_obs,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations, step_size=opt.step_size,
        )
        ctx.log(f"Iter {outer+1} — point update ({len(sampled_pts)} point chunks)")
        opt_points = optimize_points_on_chunks(
            opt_cameras, opt_points, observations, sampled_pts,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations, step_size=opt.step_size,
        )
        rmse = compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
        ctx.log(f"RMSE after iteration {outer+1}: {rmse:.6f} px")

    return opt_cameras, opt_points


def run_heuristic_track_residual(cfg, ctx: ExperimentContext, cameras, points, observations):
    opt = cfg.optimization
    smp = cfg.sampling
    num_obs = observations.shape[0]
    num_pts = points.shape[0]

    opt_cameras = cameras.copy()
    opt_points = points.copy()

    obs_chunks = make_observation_chunks(num_obs, opt.chunk_size)
    point_chunks = make_point_chunks(num_pts, opt.points_per_chunk)

    pt_ids = observations[:, 1].astype(int)
    track_lengths = np.bincount(pt_ids, minlength=num_pts).astype(np.float32)
    pt_track_scores = np.array(
        [float(np.mean(track_lengths[s:e])) for s, e in point_chunks], dtype=np.float32
    )

    ctx.log(f"Initial RMSE: {compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype):.6f} px")

    for outer in range(opt.num_outer_iterations):
        residual_norms = compute_observation_residuals(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
        obs_scores = np.array([float(np.mean(residual_norms[s:e])) for s, e in obs_chunks], dtype=np.float32)

        sampled_obs = sample_weighted(obs_chunks, obs_scores, smp.num_sampled_obs_chunks)
        sampled_pts = sample_weighted(point_chunks, pt_track_scores, smp.num_sampled_point_chunks)

        ctx.log(f"Iter {outer+1} — camera update (residual-weighted)")
        opt_cameras = optimize_cameras_on_chunks(
            opt_cameras, opt_points, observations, sampled_obs,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations, step_size=opt.step_size,
        )
        ctx.log(f"Iter {outer+1} — point update (track-length-weighted)")
        opt_points = optimize_points_on_chunks(
            opt_cameras, opt_points, observations, sampled_pts,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations, step_size=opt.step_size,
        )
        rmse = compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
        ctx.log(f"RMSE after iteration {outer+1}: {rmse:.6f} px")

    return opt_cameras, opt_points


def run_robust_huber_sampling(cfg, ctx: ExperimentContext, cameras, points, observations):
    opt = cfg.optimization
    smp = cfg.sampling
    rob = cfg.robust
    num_obs = observations.shape[0]
    num_pts = points.shape[0]

    opt_cameras = cameras.copy()
    opt_points = points.copy()

    obs_chunks = make_observation_chunks(num_obs, opt.chunk_size)
    point_chunks = make_point_chunks(num_pts, opt.points_per_chunk)

    ctx.log(f"Initial RMSE: {compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype):.6f} px")

    for outer in range(opt.num_outer_iterations):
        residual_norms = compute_observation_residuals(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
        obs_scores = np.array([float(np.mean(residual_norms[s:e])) for s, e in obs_chunks], dtype=np.float32)

        sampled_obs = sample_weighted(obs_chunks, obs_scores, smp.num_sampled_obs_chunks)
        sampled_pts = sample_random(point_chunks, smp.num_sampled_point_chunks)

        ctx.log(f"Iter {outer+1} — camera update (Huber weighted)")
        opt_cameras = optimize_cameras_on_chunks(
            opt_cameras, opt_points, observations, sampled_obs,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations, step_size=opt.step_size,
            weight_mode=rob.weight_mode, huber_delta=rob.huber_delta,
        )
        ctx.log(f"Iter {outer+1} — point update (Huber weighted)")
        opt_points = optimize_points_on_chunks(
            opt_cameras, opt_points, observations, sampled_pts,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations, step_size=opt.step_size,
            weight_mode=rob.weight_mode, huber_delta=rob.huber_delta,
        )
        rmse = compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
        ctx.log(f"RMSE after iteration {outer+1}: {rmse:.6f} px")

    return opt_cameras, opt_points


def _build_block_features(
    cameras_np, points_np, observations_np, residual_norms,
    obs_chunks, point_chunks,
):
    """Simple geometry features for MLP sampler training."""
    num_pts = points_np.shape[0]
    pt_ids = observations_np[:, 1].astype(int)
    track_lengths = np.bincount(pt_ids, minlength=num_pts).astype(np.float32)

    obs_feats = []
    obs_targets = []
    for s, e in obs_chunks:
        rn = residual_norms[s:e]
        f = [float(e - s), float(np.mean(rn)), float(np.max(rn)), float(np.std(rn))]
        obs_feats.append(f)
        obs_targets.append(float(np.mean(rn)))

    pt_feats = []
    pt_targets = []
    for s, e in point_chunks:
        tl = track_lengths[s:e]
        mask = (pt_ids >= s) & (pt_ids < e)
        rn = residual_norms[mask] if mask.any() else np.array([0.0])
        f = [float(e - s), float(np.mean(tl)), float(np.max(tl)), float(np.mean(rn)), float(np.max(rn))]
        pt_feats.append(f)
        pt_targets.append(0.5 * float(np.mean(rn)) + 0.5 * float(np.log1p(np.mean(tl))))

    return (
        np.array(obs_feats, dtype=np.float32), np.array(obs_targets, dtype=np.float32),
        np.array(pt_feats, dtype=np.float32), np.array(pt_targets, dtype=np.float32),
    )


def run_gnn_learned_sampler(cfg, ctx: ExperimentContext, cameras, points, observations):
    opt = cfg.optimization
    smp = cfg.sampling
    rob = cfg.robust
    mdl = cfg.model
    num_obs = observations.shape[0]
    num_pts = points.shape[0]

    opt_cameras = cameras.copy()
    opt_points = points.copy()

    obs_chunks = make_observation_chunks(num_obs, opt.chunk_size)
    point_chunks = make_point_chunks(num_pts, opt.points_per_chunk)

    ctx.log("Training initial MLP samplers from heuristic pseudo-labels ...")
    residual_norms = compute_observation_residuals(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
    obs_feats, obs_targets, pt_feats, pt_targets = _build_block_features(
        opt_cameras, opt_points, observations, residual_norms, obs_chunks, point_chunks
    )

    obs_mlp, obs_mean, obs_std = train_pks_sampler_mlp(
        obs_feats, obs_targets, ctx.device, ctx.dtype,
        hidden_dim=mdl.hidden_dim, epochs=mdl.initial_epochs, lr=mdl.lr,
    )
    pt_mlp, pt_mean, pt_std = train_pks_sampler_mlp(
        pt_feats, pt_targets, ctx.device, ctx.dtype,
        hidden_dim=mdl.hidden_dim, epochs=mdl.initial_epochs, lr=mdl.lr,
    )

    ctx.log(f"Initial RMSE: {compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype):.6f} px")

    for outer in range(opt.num_outer_iterations):
        residual_norms = compute_observation_residuals(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
        obs_feats, obs_targets, pt_feats, pt_targets = _build_block_features(
            opt_cameras, opt_points, observations, residual_norms, obs_chunks, point_chunks
        )

        obs_scores = predict_pks_scores(obs_mlp, obs_feats, obs_mean, obs_std, ctx.device, ctx.dtype)
        pt_scores = predict_pks_scores(pt_mlp, pt_feats, pt_mean, pt_std, ctx.device, ctx.dtype)

        sampled_obs = sample_weighted(obs_chunks, obs_scores, smp.num_sampled_obs_chunks)
        sampled_pts = sample_weighted(point_chunks, pt_scores, smp.num_sampled_point_chunks)

        ctx.log(f"Iter {outer+1} — camera update (GNN-learned sampling)")
        opt_cameras = optimize_cameras_on_chunks(
            opt_cameras, opt_points, observations, sampled_obs,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations, step_size=opt.step_size,
            weight_mode=rob.weight_mode, huber_delta=rob.huber_delta,
        )
        ctx.log(f"Iter {outer+1} — point update")
        opt_points = optimize_points_on_chunks(
            opt_cameras, opt_points, observations, sampled_pts,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations, step_size=opt.step_size,
            weight_mode=rob.weight_mode, huber_delta=rob.huber_delta,
        )
        rmse = compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
        ctx.log(f"RMSE after iteration {outer+1}: {rmse:.6f} px")

        if (outer + 1) % mdl.refresh_every == 0:
            ctx.log("Refreshing MLP samplers ...")
            obs_mlp, obs_mean, obs_std = train_pks_sampler_mlp(
                obs_feats, obs_targets, ctx.device, ctx.dtype,
                hidden_dim=mdl.hidden_dim, epochs=mdl.refresh_epochs, lr=mdl.lr / 2,
            )
            pt_mlp, pt_mean, pt_std = train_pks_sampler_mlp(
                pt_feats, pt_targets, ctx.device, ctx.dtype,
                hidden_dim=mdl.hidden_dim, epochs=mdl.refresh_epochs, lr=mdl.lr / 2,
            )

    return opt_cameras, opt_points


def run_sh_pks_dpp_curriculum(cfg, ctx: ExperimentContext, cameras, points, observations):
    opt = cfg.optimization
    smp = cfg.sampling
    cur = cfg.curriculum
    mdl = cfg.model
    sh_cfg = cfg.sh
    num_obs = observations.shape[0]
    num_pts = points.shape[0]

    opt_cameras = cameras.copy()
    opt_points = points.copy()

    obs_chunks = make_observation_chunks(num_obs, opt.chunk_size)
    point_chunks = make_point_chunks(num_pts, opt.points_per_chunk)

    obs_ages = np.zeros(len(obs_chunks), dtype=np.float32)
    pt_ages = np.zeros(len(point_chunks), dtype=np.float32)

    ctx.log("Computing initial SH-PKS scores ...")
    residual_norms = compute_observation_residuals(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)

    obs_feats, obs_targets, pt_feats, pt_targets = _build_block_features(
        opt_cameras, opt_points, observations, residual_norms, obs_chunks, point_chunks
    )
    obs_mlp, obs_mean, obs_std = train_pks_sampler_mlp(
        obs_feats, obs_targets, ctx.device, ctx.dtype,
        hidden_dim=mdl.hidden_dim, epochs=mdl.epochs, lr=mdl.lr,
    )
    pt_mlp, pt_mean, pt_std = train_pks_sampler_mlp(
        pt_feats, pt_targets, ctx.device, ctx.dtype,
        hidden_dim=mdl.hidden_dim, epochs=mdl.epochs, lr=mdl.lr,
    )

    ctx.log(f"Initial RMSE: {compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype):.6f} px")

    total_iters = opt.num_outer_iterations

    for outer in range(total_iters):
        weight_mode = get_curriculum_weight_mode(outer, total_iters) if cur.enabled else "huber"
        ctx.log(f"Iter {outer+1}/{total_iters} — loss mode: {weight_mode}")

        residual_norms = compute_observation_residuals(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)

        obs_sh_scores = compute_obs_chunk_sh_pks_scores(
            opt_cameras, opt_points, observations, residual_norms,
            obs_chunks, sh_degree=sh_cfg.degree,
        )
        pt_sh_scores = compute_point_chunk_sh_pks_scores(
            opt_cameras, opt_points, observations, residual_norms,
            point_chunks, sh_degree=sh_cfg.degree,
        )

        obs_mlp_scores = predict_pks_scores(obs_mlp, obs_feats, obs_mean, obs_std, ctx.device, ctx.dtype)
        pt_mlp_scores = predict_pks_scores(pt_mlp, pt_feats, pt_mean, pt_std, ctx.device, ctx.dtype)

        obs_scores = 0.5 * obs_sh_scores + 0.5 * obs_mlp_scores
        pt_scores = 0.5 * pt_sh_scores + 0.5 * pt_mlp_scores

        obs_scores = add_age_exploration(obs_scores, obs_ages, alpha=smp.alpha_age_exploration)
        pt_scores = add_age_exploration(pt_scores, pt_ages, alpha=smp.alpha_age_exploration)

        obs_overlap = block_overlap_matrix_obs(obs_chunks, observations)
        pt_overlap = block_overlap_matrix_points(point_chunks, observations)

        sampled_obs = select_diverse_chunks(
            obs_chunks, obs_scores, obs_overlap,
            k=opt.num_sampled_obs_chunks, diversity_lambda=smp.diversity_lambda,
        )
        sampled_pts = select_diverse_chunks(
            point_chunks, pt_scores, pt_overlap,
            k=opt.num_sampled_point_chunks, diversity_lambda=smp.diversity_lambda,
        )

        obs_used_ids = set(obs_chunks.index(c) for c in sampled_obs if c in obs_chunks)
        pt_used_ids = set(point_chunks.index(c) for c in sampled_pts if c in point_chunks)
        obs_ages += 1
        pt_ages += 1
        for i in obs_used_ids:
            obs_ages[i] = 0
        for i in pt_used_ids:
            pt_ages[i] = 0

        weight_kwargs = {}
        if weight_mode == "huber":
            weight_kwargs["huber_delta"] = cur.huber_delta
        elif weight_mode == "cauchy":
            weight_kwargs["cauchy_c"] = cur.cauchy_c
        elif weight_mode == "soft_l2":
            weight_kwargs["soft_l2_delta"] = cur.soft_l2_delta

        ctx.log(f"Iter {outer+1} — camera update (SH-PKS + DPP + {weight_mode})")
        opt_cameras = optimize_cameras_on_chunks(
            opt_cameras, opt_points, observations, sampled_obs,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations, step_size=opt.step_size,
            weight_mode=weight_mode, **weight_kwargs,
        )
        ctx.log(f"Iter {outer+1} — point update")
        opt_points = optimize_points_on_chunks(
            opt_cameras, opt_points, observations, sampled_pts,
            device=ctx.device, dtype=ctx.dtype,
            max_iterations=opt.max_iterations, step_size=opt.step_size,
            weight_mode=weight_mode, **weight_kwargs,
        )

        rmse = compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
        ctx.log(f"RMSE after iteration {outer+1}: {rmse:.6f} px")

        obs_feats, obs_targets, pt_feats, pt_targets = _build_block_features(
            opt_cameras, opt_points, observations, residual_norms, obs_chunks, point_chunks
        )

    ctx.log("Running high-precision alternating polish ...")
    opt_cameras, opt_points = run_alternating_polish(
        opt_cameras, opt_points, observations, cfg, ctx
    )

    return opt_cameras, opt_points


# ---------------------------------------------------------------------------
# Dispatch table
# ---------------------------------------------------------------------------

METHODS = {
    "batch_baseline": run_batch_baseline,
    "stochastic_uniform": run_stochastic_uniform,
    "heuristic_track_residual": run_heuristic_track_residual,
    "robust_huber_sampling": run_robust_huber_sampling,
    "gnn_learned_sampler": run_gnn_learned_sampler,
    "sh_pks_dpp_curriculum": run_sh_pks_dpp_curriculum,
}


def release_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def main():
    release_gpu_memory()
    parser = argparse.ArgumentParser(description="Learned Bundle Adjustment trainer")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    method = cfg.method

    if method not in METHODS:
        print(f"Unknown method '{method}'. Available: {list(METHODS)}")
        sys.exit(1)

    try:
        with ExperimentContext(cfg) as ctx:
            cameras, points, observations = download_and_parse_bal(
                url=cfg.dataset.url,
                cache_path=cfg.dataset.cache_path,
            )

            opt_cameras, opt_points = METHODS[method](cfg, ctx, cameras, points, observations)

            final_rmse = compute_full_rmse(opt_cameras, opt_points, observations, ctx.device, ctx.dtype)
            ctx.set_final_rmse(final_rmse)

            os.makedirs(os.path.dirname(cfg.output.checkpoint) or ".", exist_ok=True)
            np.savez(
                cfg.output.checkpoint,
                cameras=opt_cameras,
                points=opt_points,
                initial_cameras=cameras,
                initial_points=points,
                final_rmse=final_rmse,
            )
            ctx.log(f"Saved checkpoint → {cfg.output.checkpoint}")
    finally:
        release_gpu_memory()


if __name__ == "__main__":
    main()
