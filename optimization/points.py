import gc
import warnings
import numpy as np
import torch
import theseus as th
from typing import List, Tuple, Optional

from core.geometry import project_bal
from core.curriculum import compute_residual_weights_from_norm

Chunk = Tuple[int, int]

# How many point-chunks to pack into one Theseus LM solve.
# Each batch shares a block-diagonal Jacobian so the GPU processes all chunks
# in a single forward pass instead of sequentially.
# 20 chunks x 80 pts x 3 = 4800 params; well within 15 GB.
_CHUNKS_PER_SOLVE = 20


def _solve_point_batch(
    cameras_aux: th.Variable,
    new_points: np.ndarray,
    observations_np: np.ndarray,
    batch: List[Chunk],
    num_cams: int,
    device: torch.device,
    dtype: torch.dtype,
    max_iterations: int,
    step_size: float,
    weight_mode: Optional[str],
    weight_kwargs: dict,
) -> None:
    """Solve multiple point chunks in ONE Theseus call (block-diagonal Jacobian)."""
    objective   = th.Objective(dtype=dtype)
    cost_weight = th.ScaleCostWeight(torch.tensor(1.0, device=device, dtype=dtype))
    solved: List[Tuple[int, int, int]] = []

    for p_start, p_end in batch:
        mask = (observations_np[:, 1] >= p_start) & (observations_np[:, 1] < p_end)
        obs_chunk = observations_np[mask].copy()
        if obs_chunk.shape[0] == 0:
            continue

        obs_chunk[:, 1] -= p_start
        lnp = p_end - p_start

        pt_var  = th.Vector(
            tensor=torch.tensor(new_points[p_start:p_end],
                                device=device, dtype=dtype).reshape(1, -1),
            name=f"pts_{p_start}_{p_end}",
        )
        obs_var = th.Variable(
            tensor=torch.tensor(obs_chunk, device=device, dtype=dtype).unsqueeze(0),
            name=f"obs_{p_start}_{p_end}",
        )

        def _make_err(lnp_):
            def error_fn(optim_vars=None, aux_vars=None, **kwargs):
                optim_vars = optim_vars if optim_vars is not None else kwargs["optim_vars"]
                aux_vars   = aux_vars   if aux_vars   is not None else kwargs["aux_vars"]
                pts  = optim_vars[0].tensor.reshape(lnp_, 3)
                obs  = aux_vars[0].tensor.squeeze(0)
                cams = aux_vars[1].tensor.reshape(num_cams, 9)
                uv_pred  = project_bal(cams[obs[:, 0].long()], pts[obs[:, 1].long()])
                residual = torch.clamp(
                    torch.nan_to_num(uv_pred - obs[:, 2:4],
                                     nan=0., posinf=1e6, neginf=-1e6), -1e5, 1e5)
                if weight_mode and weight_mode != "uniform":
                    rn = torch.linalg.norm(residual, dim=1, keepdim=True)
                    residual = torch.sqrt(
                        compute_residual_weights_from_norm(
                            rn, mode=weight_mode, **weight_kwargs)) * residual
                return residual.reshape(1, -1)
            return error_fn

        objective.add(th.AutoDiffCostFunction(
            optim_vars=[pt_var],
            err_fn=_make_err(lnp),
            dim=2 * obs_chunk.shape[0],
            cost_weight=cost_weight,
            aux_vars=[obs_var, cameras_aux],
            name=f"cost_{p_start}_{p_end}",
        ))
        solved.append((p_start, p_end, lnp))

    if not solved:
        return

    optimizer = th.LevenbergMarquardt(
        objective, max_iterations=max_iterations, step_size=step_size)
    layer = th.TheseusLayer(optimizer).to(device)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with torch.no_grad():
            updated, _ = layer.forward({}, optimizer_kwargs={"verbose": False})

    for p_start, p_end, lnp in solved:
        new_points[p_start:p_end] = (
            updated[f"pts_{p_start}_{p_end}"]
            .detach().cpu().numpy().reshape(lnp, 3)
        )

    del layer, optimizer, objective
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()


def optimize_points(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    max_iterations: int = 3,
    step_size: float = 0.03,
    points_per_chunk: int = 80,
    chunks_per_solve: int = _CHUNKS_PER_SOLVE,
    weight_mode: Optional[str] = None,
    **weight_kwargs,
) -> np.ndarray:
    """Full sweep: all point chunks in batches of _CHUNKS_PER_SOLVE."""
    num_cams   = cameras_np.shape[0]
    num_pts    = points_np.shape[0]
    new_points = points_np.copy()
    cameras_aux = th.Variable(
        tensor=torch.tensor(cameras_np, device=device, dtype=dtype).reshape(1, -1),
        name="cameras_fixed",
    )
    all_chunks = [(s, min(s + points_per_chunk, num_pts))
                  for s in range(0, num_pts, points_per_chunk)]
    chunks_per_solve = max(int(chunks_per_solve), 1)
    for i in range(0, len(all_chunks), chunks_per_solve):
        _solve_point_batch(cameras_aux, new_points, observations_np,
                           all_chunks[i:i + chunks_per_solve],
                           num_cams, device, dtype,
                           max_iterations, step_size, weight_mode, weight_kwargs)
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
    chunks_per_solve: int = _CHUNKS_PER_SOLVE,
    weight_mode: Optional[str] = None,
    **weight_kwargs,
) -> np.ndarray:
    """Sampled sweep: selected chunks solved in batches of _CHUNKS_PER_SOLVE."""
    num_cams   = cameras_np.shape[0]
    new_points = points_np.copy()
    cameras_aux = th.Variable(
        tensor=torch.tensor(cameras_np, device=device, dtype=dtype).reshape(1, -1),
        name="cameras_fixed",
    )
    chunks_per_solve = max(int(chunks_per_solve), 1)
    for i in range(0, len(sampled_point_chunks), chunks_per_solve):
        _solve_point_batch(cameras_aux, new_points, observations_np,
                           sampled_point_chunks[i:i + chunks_per_solve],
                           num_cams, device, dtype,
                           max_iterations, step_size, weight_mode, weight_kwargs)
    return new_points
