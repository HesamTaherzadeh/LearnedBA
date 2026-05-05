import numpy as np
import torch
import theseus as th
from typing import List, Tuple, Optional

from core.geometry import project_bal
from core.curriculum import compute_residual_weights_from_norm

Chunk = Tuple[int, int]


def optimize_points(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    max_iterations: int = 3,
    step_size: float = 0.03,
    points_per_chunk: int = 500,
    weight_mode: Optional[str] = None,
    **weight_kwargs,
) -> np.ndarray:
    num_cams = cameras_np.shape[0]
    num_pts = points_np.shape[0]
    new_points = points_np.copy()

    cameras_aux = th.Variable(
        tensor=torch.tensor(cameras_np, device=device, dtype=dtype).reshape(1, -1),
        name="cameras_fixed",
    )

    for p_start in range(0, num_pts, points_per_chunk):
        p_end = min(p_start + points_per_chunk, num_pts)
        mask = (observations_np[:, 1] >= p_start) & (observations_np[:, 1] < p_end)
        obs_chunk = observations_np[mask].copy()
        if obs_chunk.shape[0] == 0:
            continue

        obs_chunk[:, 1] -= p_start
        local_num_pts = p_end - p_start

        point_var = th.Vector(
            tensor=torch.tensor(new_points[p_start:p_end], device=device, dtype=dtype).reshape(1, -1),
            name=f"points_{p_start}_{p_end}",
        )
        obs_var = th.Variable(
            tensor=torch.tensor(obs_chunk, device=device, dtype=dtype).unsqueeze(0),
            name=f"point_obs_{p_start}_{p_end}",
        )

        def _make_error_fn(lnp):
            def error_fn(optim_vars, aux_vars):
                pts_flat = optim_vars[0].tensor
                obs = aux_vars[0].tensor.squeeze(0)
                cam_flat = aux_vars[1].tensor

                pts_block = pts_flat.reshape(lnp, 3)
                cam_block = cam_flat.reshape(num_cams, 9)

                cam_idx = obs[:, 0].long()
                pt_idx = obs[:, 1].long()
                uv_obs = obs[:, 2:4]

                uv_pred = project_bal(cam_block[cam_idx], pts_block[pt_idx])
                residual = torch.nan_to_num(uv_pred - uv_obs, nan=0.0, posinf=1e6, neginf=-1e6)
                residual = torch.clamp(residual, -1e5, 1e5)

                if weight_mode and weight_mode != "uniform":
                    rn = torch.linalg.norm(residual, dim=1, keepdim=True)
                    w = compute_residual_weights_from_norm(rn, mode=weight_mode, **weight_kwargs)
                    residual = torch.sqrt(w) * residual

                return residual.reshape(1, -1)
            return error_fn

        objective = th.Objective(dtype=dtype)
        cost_weight = th.ScaleCostWeight(torch.tensor(1.0, device=device, dtype=dtype))
        objective.add(
            th.AutoDiffCostFunction(
                optim_vars=[point_var],
                err_fn=_make_error_fn(local_num_pts),
                dim=2 * obs_chunk.shape[0],
                cost_weight=cost_weight,
                aux_vars=[obs_var, cameras_aux],
                name=f"point_cost_{p_start}_{p_end}",
            )
        )

        optimizer = th.LevenbergMarquardt(objective, max_iterations=max_iterations, step_size=step_size)
        layer = th.TheseusLayer(optimizer).to(device)

        with torch.no_grad():
            updated, _ = layer.forward({}, optimizer_kwargs={"verbose": False})

        new_points[p_start:p_end] = (
            updated[f"points_{p_start}_{p_end}"].detach().cpu().numpy().reshape(local_num_pts, 3)
        )

    return new_points


def optimize_points_on_chunks(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    sampled_point_chunks: List[Chunk],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    max_iterations: int = 3,
    step_size: float = 0.03,
    weight_mode: Optional[str] = None,
    **weight_kwargs,
) -> np.ndarray:
    num_cams = cameras_np.shape[0]
    num_pts = points_np.shape[0]
    new_points = points_np.copy()

    cameras_aux = th.Variable(
        tensor=torch.tensor(cameras_np, device=device, dtype=dtype).reshape(1, -1),
        name="cameras_fixed",
    )

    for p_start, p_end in sampled_point_chunks:
        mask = (observations_np[:, 1] >= p_start) & (observations_np[:, 1] < p_end)
        obs_chunk = observations_np[mask].copy()
        if obs_chunk.shape[0] == 0:
            continue

        obs_chunk[:, 1] -= p_start
        local_num_pts = p_end - p_start

        point_var = th.Vector(
            tensor=torch.tensor(new_points[p_start:p_end], device=device, dtype=dtype).reshape(1, -1),
            name=f"points_{p_start}_{p_end}",
        )
        obs_var = th.Variable(
            tensor=torch.tensor(obs_chunk, device=device, dtype=dtype).unsqueeze(0),
            name=f"point_obs_{p_start}_{p_end}",
        )

        def _make_error_fn(lnp):
            def error_fn(optim_vars, aux_vars):
                pts_flat = optim_vars[0].tensor
                obs = aux_vars[0].tensor.squeeze(0)
                cam_flat = aux_vars[1].tensor

                pts_block = pts_flat.reshape(lnp, 3)
                cam_block = cam_flat.reshape(num_cams, 9)

                cam_idx = obs[:, 0].long()
                pt_idx = obs[:, 1].long()
                uv_obs = obs[:, 2:4]

                uv_pred = project_bal(cam_block[cam_idx], pts_block[pt_idx])
                residual = torch.nan_to_num(uv_pred - uv_obs, nan=0.0, posinf=1e6, neginf=-1e6)
                residual = torch.clamp(residual, -1e5, 1e5)

                if weight_mode and weight_mode != "uniform":
                    rn = torch.linalg.norm(residual, dim=1, keepdim=True)
                    w = compute_residual_weights_from_norm(rn, mode=weight_mode, **weight_kwargs)
                    residual = torch.sqrt(w) * residual

                return residual.reshape(1, -1)
            return error_fn

        objective = th.Objective(dtype=dtype)
        cost_weight = th.ScaleCostWeight(torch.tensor(1.0, device=device, dtype=dtype))
        objective.add(
            th.AutoDiffCostFunction(
                optim_vars=[point_var],
                err_fn=_make_error_fn(local_num_pts),
                dim=2 * obs_chunk.shape[0],
                cost_weight=cost_weight,
                aux_vars=[obs_var, cameras_aux],
                name=f"point_cost_{p_start}_{p_end}",
            )
        )

        optimizer = th.LevenbergMarquardt(objective, max_iterations=max_iterations, step_size=step_size)
        layer = th.TheseusLayer(optimizer).to(device)

        with torch.no_grad():
            updated, _ = layer.forward({}, optimizer_kwargs={"verbose": False})

        new_points[p_start:p_end] = (
            updated[f"points_{p_start}_{p_end}"].detach().cpu().numpy().reshape(local_num_pts, 3)
        )

    return new_points
