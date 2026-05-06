import gc
import time
import warnings
import numpy as np
import torch
import theseus as th
from typing import List, Tuple, Optional

from core.geometry import project_bal
from core.curriculum import compute_residual_weights_from_norm

Chunk = Tuple[int, int]
DEFAULT_MAX_CAMERA_CHUNKS_PER_SOLVE = 5


def _format_cuda_memory(device: torch.device) -> str:
    if device.type != "cuda" or not torch.cuda.is_available():
        return "cpu"
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    gib = 1024 ** 3
    return (
        f"free={free/gib:.2f}GiB total={total/gib:.2f}GiB "
        f"allocated={allocated/gib:.2f}GiB reserved={reserved/gib:.2f}GiB"
    )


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
    max_chunks_per_solve: int = DEFAULT_MAX_CAMERA_CHUNKS_PER_SOLVE,
    **weight_kwargs,
) -> np.ndarray:
    num_obs = observations_np.shape[0]
    obs_chunks = [(s, min(s + chunk_size, num_obs)) for s in range(0, num_obs, chunk_size)]
    return _optimize_cameras_for_chunk_groups(
        cameras_np,
        points_np,
        observations_np,
        obs_chunks,
        device,
        dtype,
        max_iterations,
        step_size,
        weight_mode,
        weight_kwargs,
        max_chunks_per_solve,
    )


def _optimize_cameras_for_obs_chunks(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    obs_chunks: List[Chunk],
    device: torch.device,
    dtype: torch.dtype,
    max_iterations: int,
    step_size: float,
    weight_mode: Optional[str],
    weight_kwargs: dict,
) -> np.ndarray:
    """Optimize cameras in one LM solve with one cost function per observation chunk."""
    t_start = time.time()
    num_cams = cameras_np.shape[0]
    num_pts = points_np.shape[0]
    valid_chunks = [(s, e) for s, e in obs_chunks if e > s]
    obs_counts = [e - s for s, e in valid_chunks]
    total_obs = int(sum(obs_counts))
    max_obs = int(max(obs_counts, default=0))
    print(
        f"    camera solve: {len(valid_chunks)} chunks, {total_obs} obs, "
        f"max_chunk={max_obs}, weight={weight_mode or 'uniform'} | {_format_cuda_memory(device)}",
        flush=True,
    )

    camera_var = th.Vector(
        tensor=torch.tensor(cameras_np, device=device, dtype=dtype).reshape(1, -1),
        name="cameras",
    )
    points_aux = th.Variable(
        tensor=torch.tensor(points_np, device=device, dtype=dtype).reshape(1, -1),
        name="points_fixed",
    )

    objective = th.Objective(dtype=dtype)
    cost_weight = th.ScaleCostWeight(torch.tensor(1.0, device=device, dtype=dtype))
    obs_vars = []

    for idx, (obs_start, obs_end) in enumerate(valid_chunks, start=1):
        obs_np = observations_np[obs_start:obs_end]
        if idx == 1 or idx == len(valid_chunks) or idx % 25 == 0:
            print(
                f"      camera objective chunk {idx}/{len(valid_chunks)} "
                f"obs={obs_np.shape[0]}",
                flush=True,
            )

        obs_var = th.Variable(
            tensor=torch.tensor(obs_np, device=device, dtype=dtype).unsqueeze(0),
            name=f"cam_obs_{obs_start}_{obs_end}",
        )
        obs_vars.append(obs_var)

        objective.add(
            th.AutoDiffCostFunction(
                optim_vars=[camera_var],
                err_fn=_make_camera_error_fn(num_cams, num_pts, weight_mode, **weight_kwargs),
            dim=2 * obs_np.shape[0],
            cost_weight=cost_weight,
            aux_vars=[obs_var, points_aux],
            name=f"camera_cost_{obs_start}_{obs_end}",
            autograd_mode="vmap",
        )
    )

    optimizer = th.LevenbergMarquardt(objective, max_iterations=max_iterations, step_size=step_size)
    layer = th.TheseusLayer(optimizer).to(device)

    print(f"      camera LM forward start | {_format_cuda_memory(device)}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with torch.no_grad():
            updated, _ = layer.forward({}, optimizer_kwargs={"verbose": False})
    print(
        f"      camera LM forward done in {time.time() - t_start:.1f}s | "
        f"{_format_cuda_memory(device)}",
        flush=True,
    )

    result = updated["cameras"].detach().cpu().numpy().reshape(num_cams, 9)
    del layer, optimizer, objective, obs_vars, points_aux, camera_var
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()
    return result


def _chunk_groups(chunks: List[Chunk], group_size: int) -> List[List[Chunk]]:
    group_size = max(int(group_size), 1)
    return [chunks[i : i + group_size] for i in range(0, len(chunks), group_size)]


def _optimize_cameras_for_chunk_groups(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    obs_chunks: List[Chunk],
    device: torch.device,
    dtype: torch.dtype,
    max_iterations: int,
    step_size: float,
    weight_mode: Optional[str],
    weight_kwargs: dict,
    max_chunks_per_solve: int,
) -> np.ndarray:
    valid_chunks = [(s, e) for s, e in obs_chunks if e > s]
    groups = _chunk_groups(valid_chunks, max_chunks_per_solve)
    new_cameras = cameras_np.copy()
    if len(groups) > 1:
        print(
            f"    camera chunk groups: {len(valid_chunks)} chunks -> "
            f"{len(groups)} solves of up to {max_chunks_per_solve} chunks",
            flush=True,
        )

    for group_idx, group in enumerate(groups, start=1):
        if len(groups) > 1:
            group_obs = sum(e - s for s, e in group)
            print(
                f"    camera group {group_idx}/{len(groups)}: "
                f"{len(group)} chunks, {group_obs} obs",
                flush=True,
            )
        new_cameras = _optimize_cameras_for_obs_chunks(
            new_cameras,
            points_np,
            observations_np,
            group,
            device,
            dtype,
            max_iterations,
            step_size,
            weight_mode,
            weight_kwargs,
        )

    return new_cameras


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
    max_chunks_per_solve: int = DEFAULT_MAX_CAMERA_CHUNKS_PER_SOLVE,
    **weight_kwargs,
) -> np.ndarray:
    return _optimize_cameras_for_chunk_groups(
        cameras_np,
        points_np,
        observations_np,
        sampled_obs_chunks,
        device,
        dtype,
        max_iterations,
        step_size,
        weight_mode,
        weight_kwargs,
        max_chunks_per_solve,
    )
