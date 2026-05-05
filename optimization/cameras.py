import gc
import numpy as np
import torch
import theseus as th
from typing import List, Tuple, Optional

from core.geometry import project_bal
from core.curriculum import compute_residual_weights_from_norm

Chunk = Tuple[int, int]


def _make_camera_error_fn(num_cams: int, num_pts: int, weight_mode: Optional[str] = None, **kwargs):
    def error_fn(optim_vars=None, aux_vars=None, **kwargs):
        optim_vars = optim_vars if optim_vars is not None else kwargs["optim_vars"]
        aux_vars = aux_vars if aux_vars is not None else kwargs["aux_vars"]
        cam_flat = optim_vars[0].tensor
        obs = aux_vars[0].tensor.squeeze(0)
        pts_flat = aux_vars[1].tensor

        cam_block = cam_flat.reshape(num_cams, 9)
        pts_block = pts_flat.reshape(num_pts, 3)

        cam_idx = obs[:, 0].long()
        pt_idx = obs[:, 1].long()
        uv_obs = obs[:, 2:4]

        uv_pred = project_bal(cam_block[cam_idx], pts_block[pt_idx])
        residual = torch.nan_to_num(uv_pred - uv_obs, nan=0.0, posinf=1e6, neginf=-1e6)
        residual = torch.clamp(residual, -1e5, 1e5)

        if weight_mode and weight_mode != "uniform":
            rn = torch.linalg.norm(residual, dim=1, keepdim=True)
            w = compute_residual_weights_from_norm(rn, mode=weight_mode, **kwargs)
            residual = torch.sqrt(w) * residual

        return residual.reshape(1, -1)

    return error_fn


def optimize_cameras(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    max_iterations: int = 3,
    step_size: float = 0.03,
    chunk_size: int = 1000,
    weight_mode: Optional[str] = None,
    **weight_kwargs,
) -> np.ndarray:
    num_cams = cameras_np.shape[0]
    num_pts = points_np.shape[0]
    num_obs = observations_np.shape[0]

    camera_var = th.Vector(
        tensor=torch.tensor(cameras_np, device=device, dtype=dtype).reshape(1, -1),
        name="cameras",
    )
    points_aux = th.Variable(
        tensor=torch.tensor(points_np, device=device, dtype=dtype).reshape(1, -1),
        name="points_fixed",
    )

    # Merge all observations into a single cost function to avoid O(N/chunk) Theseus objects.
    obs_var = th.Variable(
        tensor=torch.tensor(observations_np, device=device, dtype=dtype).unsqueeze(0),
        name="cam_obs_all",
    )
    objective = th.Objective(dtype=dtype)
    cost_weight = th.ScaleCostWeight(torch.tensor(1.0, device=device, dtype=dtype))
    objective.add(
        th.AutoDiffCostFunction(
            optim_vars=[camera_var],
            err_fn=_make_camera_error_fn(num_cams, num_pts, weight_mode, **weight_kwargs),
            dim=2 * num_obs,
            cost_weight=cost_weight,
            aux_vars=[obs_var, points_aux],
            name="camera_cost_all",
        )
    )

    optimizer = th.LevenbergMarquardt(objective, max_iterations=max_iterations, step_size=step_size)
    layer = th.TheseusLayer(optimizer).to(device)

    with torch.no_grad():
        updated, _ = layer.forward({}, optimizer_kwargs={"verbose": False})

    result = updated["cameras"].detach().cpu().numpy().reshape(num_cams, 9)
    del layer, optimizer, objective, obs_var, points_aux, camera_var
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result


def optimize_cameras_on_chunks(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    sampled_obs_chunks: List[Chunk],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    max_iterations: int = 3,
    step_size: float = 0.03,
    weight_mode: Optional[str] = None,
    **weight_kwargs,
) -> np.ndarray:
    num_cams = cameras_np.shape[0]
    num_pts = points_np.shape[0]

    all_obs = np.concatenate([observations_np[s:e] for s, e in sampled_obs_chunks], axis=0)

    return optimize_cameras(
        cameras_np,
        points_np,
        all_obs,
        device=device,
        dtype=dtype,
        max_iterations=max_iterations,
        step_size=step_size,
        chunk_size=len(all_obs),
        weight_mode=weight_mode,
        **weight_kwargs,
    )
