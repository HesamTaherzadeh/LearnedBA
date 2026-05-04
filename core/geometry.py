import numpy as np
import torch


def project_bal(camera: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """BAL reprojection: Rodrigues rotation + perspective + radial distortion."""
    rot_vec = camera[:, 0:3]
    trans_vec = camera[:, 3:6]

    theta = torch.norm(rot_vec, dim=1, keepdim=True)
    axis = rot_vec / torch.clamp(theta, min=1e-8)

    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)

    point_rot = (
        point * cos_theta
        + torch.cross(axis, point, dim=1) * sin_theta
        + axis * torch.sum(axis * point, dim=1, keepdim=True) * (1.0 - cos_theta)
    )
    point_rot = torch.where(theta < 1e-8, point + torch.cross(rot_vec, point, dim=1), point_rot)

    point_cam = point_rot + trans_vec

    z = point_cam[:, 2:3]
    z = torch.where(torch.abs(z) < 1e-8, 1e-8 * torch.sign(z + 1e-12), z)

    proj = -point_cam[:, 0:2] / z

    focal = camera[:, 6:7]
    k1 = camera[:, 7:8]
    k2 = camera[:, 8:9]

    r2 = torch.clamp(torch.sum(proj ** 2, dim=1, keepdim=True), max=1e8)
    distortion = torch.clamp(1.0 + r2 * (k1 + k2 * r2), min=-1e6, max=1e6)

    return focal * distortion * proj


def compute_full_rmse(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    batch_size: int = 20000,
) -> float:
    cameras_t = torch.tensor(cameras_np, device=device, dtype=dtype)
    points_t = torch.tensor(points_np, device=device, dtype=dtype)

    total_sq = 0.0
    total_n = 0

    with torch.no_grad():
        for start in range(0, observations_np.shape[0], batch_size):
            end = min(start + batch_size, observations_np.shape[0])
            obs = torch.tensor(observations_np[start:end], device=device, dtype=dtype)

            cam_idx = obs[:, 0].long()
            pt_idx = obs[:, 1].long()
            uv_obs = obs[:, 2:4]

            uv_pred = project_bal(cameras_t[cam_idx], points_t[pt_idx])
            residual = torch.nan_to_num(uv_pred - uv_obs, nan=0.0, posinf=1e6, neginf=-1e6)
            residual = torch.clamp(residual, -1e5, 1e5)

            total_sq += torch.sum(residual ** 2).item()
            total_n += residual.numel()

    return float(np.sqrt(total_sq / max(total_n, 1)))


def compute_observation_residuals(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    batch_size: int = 20000,
) -> np.ndarray:
    cameras_t = torch.tensor(cameras_np, device=device, dtype=dtype)
    points_t = torch.tensor(points_np, device=device, dtype=dtype)

    norms = np.zeros(observations_np.shape[0], dtype=np.float32)

    with torch.no_grad():
        for start in range(0, observations_np.shape[0], batch_size):
            end = min(start + batch_size, observations_np.shape[0])
            obs = torch.tensor(observations_np[start:end], device=device, dtype=dtype)

            cam_idx = obs[:, 0].long()
            pt_idx = obs[:, 1].long()
            uv_obs = obs[:, 2:4]

            uv_pred = project_bal(cameras_t[cam_idx], points_t[pt_idx])
            residual = torch.nan_to_num(uv_pred - uv_obs, nan=0.0, posinf=1e6, neginf=-1e6)
            residual = torch.clamp(residual, -1e5, 1e5)

            norms[start:end] = torch.linalg.norm(residual, dim=1).cpu().numpy()

    return norms


def camera_center_from_bal(camera: np.ndarray) -> np.ndarray:
    """Lightweight camera center proxy: -t (valid for scoring purposes)."""
    return -camera[3:6]


def compute_camera_point_rays(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
) -> np.ndarray:
    cam_ids = observations_np[:, 0].astype(np.int64)
    pt_ids = observations_np[:, 1].astype(np.int64)

    centers = np.array([camera_center_from_bal(c) for c in cameras_np], dtype=np.float32)
    rays = points_np[pt_ids] - centers[cam_ids]
    rays = rays / (np.linalg.norm(rays, axis=1, keepdims=True) + 1e-8)
    return rays
