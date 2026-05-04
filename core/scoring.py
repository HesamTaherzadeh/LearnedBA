import numpy as np
from core.geometry import compute_camera_point_rays


def _norm01(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def compute_point_ray_angle_stats(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
) -> np.ndarray:
    num_pts = points_np.shape[0]
    rays = compute_camera_point_rays(cameras_np, points_np, observations_np)
    pt_ids = observations_np[:, 1].astype(np.int64)

    ray_mean = np.zeros((num_pts, 3), dtype=np.float32)
    ray_count = np.zeros(num_pts, dtype=np.float32)
    for i, p in enumerate(pt_ids):
        ray_mean[p] += rays[i]
        ray_count[p] += 1
    ray_mean /= np.maximum(ray_count[:, None], 1.0)

    angle_score = np.zeros(num_pts, dtype=np.float32)
    for i, p in enumerate(pt_ids):
        mean_ray = ray_mean[p] / (np.linalg.norm(ray_mean[p]) + 1e-8)
        dot = np.clip(np.dot(rays[i], mean_ray), -1.0, 1.0)
        angle_score[p] += np.arccos(dot)
    angle_score /= np.maximum(ray_count, 1.0)
    return angle_score


def compute_camera_pks_scores(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    residual_norms: np.ndarray,
    image_grid_size: int = 3,
) -> np.ndarray:
    num_cams = cameras_np.shape[0]
    num_obs = observations_np.shape[0]
    cam_ids = observations_np[:, 0].astype(np.int64)
    pt_ids = observations_np[:, 1].astype(np.int64)

    uv = observations_np[:, 2:4].astype(np.float32)
    uv_min = uv.min(axis=0, keepdims=True)
    uv_max = uv.max(axis=0, keepdims=True)
    uv_norm = np.clip((uv - uv_min) / (uv_max - uv_min + 1e-8), 0.0, 0.999999)
    gx = np.floor(uv_norm[:, 0] * image_grid_size).astype(np.int64)
    gy = np.floor(uv_norm[:, 1] * image_grid_size).astype(np.int64)
    grid_id = gy * image_grid_size + gx

    point_angle_score = compute_point_ray_angle_stats(cameras_np, points_np, observations_np)

    cam_res_sum = np.zeros(num_cams, dtype=np.float32)
    cam_count = np.zeros(num_cams, dtype=np.float32)
    cam_angle_sum = np.zeros(num_cams, dtype=np.float32)
    cam_grid_hist = np.zeros((num_cams, image_grid_size * image_grid_size), dtype=np.float32)

    for i in range(num_obs):
        c = cam_ids[i]
        p = pt_ids[i]
        cam_res_sum[c] += residual_norms[i]
        cam_angle_sum[c] += point_angle_score[p]
        cam_count[c] += 1
        cam_grid_hist[c, grid_id[i]] += 1

    cam_res_mean = cam_res_sum / np.maximum(cam_count, 1.0)
    cam_angle_mean = cam_angle_sum / np.maximum(cam_count, 1.0)

    grid_prob = cam_grid_hist / np.maximum(cam_grid_hist.sum(axis=1, keepdims=True), 1.0)
    grid_entropy = -np.sum(grid_prob * np.log(grid_prob + 1e-8), axis=1)
    grid_entropy /= np.log(image_grid_size * image_grid_size)

    cam_track_support = np.log1p(cam_count)

    pks = (
        0.40 * _norm01(cam_res_mean)
        + 0.25 * _norm01(cam_angle_mean)
        + 0.20 * _norm01(grid_entropy)
        + 0.15 * _norm01(cam_track_support)
    )
    return pks.astype(np.float32)


def compute_obs_chunk_pks_scores(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    residual_norms: np.ndarray,
    obs_chunks,
) -> np.ndarray:
    cam_pks = compute_camera_pks_scores(cameras_np, points_np, observations_np, residual_norms)
    scores = []
    for s, e in obs_chunks:
        cam_ids = observations_np[s:e, 0].astype(np.int64)
        res_score = float(np.mean(residual_norms[s:e]))
        pks_score = float(np.mean(cam_pks[cam_ids]))
        scores.append(0.5 * res_score + 0.5 * pks_score)
    scores = np.asarray(scores, dtype=np.float32)
    return scores / max(scores.mean(), 1e-8)


def compute_point_chunk_pks_scores(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    residual_norms: np.ndarray,
    point_chunks,
) -> np.ndarray:
    num_pts = points_np.shape[0]
    pt_ids = observations_np[:, 1].astype(np.int64)

    point_angle_score = compute_point_ray_angle_stats(cameras_np, points_np, observations_np)
    track_lengths = np.bincount(pt_ids, minlength=num_pts).astype(np.float32)

    pt_res_sum = np.zeros(num_pts, dtype=np.float32)
    pt_res_count = np.zeros(num_pts, dtype=np.float32)
    for i, p in enumerate(pt_ids):
        pt_res_sum[p] += residual_norms[i]
        pt_res_count[p] += 1
    pt_res_mean = pt_res_sum / np.maximum(pt_res_count, 1.0)

    pt_pks = (
        0.45 * _norm01(pt_res_mean)
        + 0.35 * _norm01(point_angle_score)
        + 0.20 * _norm01(np.log1p(track_lengths))
    )

    scores = np.array([float(np.mean(pt_pks[s:e])) for s, e in point_chunks], dtype=np.float32)
    return scores / max(scores.mean(), 1e-8)


# ---------------------------------------------------------------------------
# Spherical Harmonic PKS (SH-PKS)
# ---------------------------------------------------------------------------

def spherical_harmonics_real(dirs: np.ndarray, degree: int = 3) -> np.ndarray:
    """Real spherical harmonics up to the given degree. Returns (N, (degree+1)^2)."""
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    r = np.linalg.norm(dirs, axis=1) + 1e-8
    x, y, z = x / r, y / r, z / r

    basis = [np.ones(len(dirs))]  # l=0 m=0

    if degree >= 1:
        basis += [y, z, x]

    if degree >= 2:
        basis += [
            x * y,
            y * z,
            2 * z * z - x * x - y * y,
            z * x,
            x * x - y * y,
        ]

    if degree >= 3:
        basis += [
            y * (3 * x * x - y * y),
            x * y * z,
            y * (4 * z * z - x * x - y * y),
            z * (2 * z * z - 3 * x * x - 3 * y * y),
            x * (4 * z * z - x * x - y * y),
            z * (x * x - y * y),
            x * (x * x - 3 * y * y),
        ]

    return np.stack(basis, axis=1).astype(np.float32)


def sh_anisotropy_score(sh_coeffs: np.ndarray) -> float:
    """Anisotropy: ratio of AC energy (l>0) to DC (l=0). High = well-distributed rays."""
    dc = sh_coeffs[0] ** 2
    ac = np.sum(sh_coeffs[1:] ** 2)
    return float(ac / (dc + 1e-8))


def compute_obs_chunk_sh_pks_scores(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    residual_norms: np.ndarray,
    obs_chunks,
    sh_degree: int = 3,
) -> np.ndarray:
    rays = compute_camera_point_rays(cameras_np, points_np, observations_np)

    scores = []
    for s, e in obs_chunks:
        chunk_rays = rays[s:e]
        if len(chunk_rays) < 2:
            scores.append(0.0)
            continue
        sh = spherical_harmonics_real(chunk_rays, degree=sh_degree)
        sh_mean = sh.mean(axis=0)
        aniso = sh_anisotropy_score(sh_mean)
        res_score = float(np.mean(residual_norms[s:e]))
        scores.append(0.5 * aniso + 0.5 * res_score)

    scores = np.asarray(scores, dtype=np.float32)
    return scores / max(scores.mean(), 1e-8)


def compute_point_chunk_sh_pks_scores(
    cameras_np: np.ndarray,
    points_np: np.ndarray,
    observations_np: np.ndarray,
    residual_norms: np.ndarray,
    point_chunks,
    sh_degree: int = 3,
) -> np.ndarray:
    rays = compute_camera_point_rays(cameras_np, points_np, observations_np)
    pt_ids = observations_np[:, 1].astype(np.int64)

    scores = []
    for s, e in point_chunks:
        mask = (pt_ids >= s) & (pt_ids < e)
        chunk_rays = rays[mask]
        if len(chunk_rays) < 2:
            scores.append(0.0)
            continue
        sh = spherical_harmonics_real(chunk_rays, degree=sh_degree)
        sh_mean = sh.mean(axis=0)
        aniso = sh_anisotropy_score(sh_mean)
        res_score = float(np.mean(residual_norms[mask]))
        scores.append(0.5 * aniso + 0.5 * res_score)

    scores = np.asarray(scores, dtype=np.float32)
    return scores / max(scores.mean(), 1e-8)
