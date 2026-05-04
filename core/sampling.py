import numpy as np
from typing import List, Tuple

Chunk = Tuple[int, int]


def make_observation_chunks(num_obs: int, chunk_size: int) -> List[Chunk]:
    return [(s, min(s + chunk_size, num_obs)) for s in range(0, num_obs, chunk_size)]


def make_point_chunks(num_pts: int, chunk_size: int) -> List[Chunk]:
    return [(s, min(s + chunk_size, num_pts)) for s in range(0, num_pts, chunk_size)]


def sample_random(chunks: List[Chunk], k: int) -> List[Chunk]:
    k = min(k, len(chunks))
    ids = np.random.choice(len(chunks), size=k, replace=False)
    return [chunks[i] for i in ids]


def sample_weighted(chunks: List[Chunk], scores: np.ndarray, k: int) -> List[Chunk]:
    k = min(k, len(chunks))
    scores = np.maximum(np.asarray(scores, dtype=np.float64), 1e-8)
    if not np.isfinite(scores).all() or scores.sum() <= 0:
        return sample_random(chunks, k)
    probs = scores / scores.sum()
    ids = np.random.choice(len(chunks), size=k, replace=False, p=probs)
    return [chunks[i] for i in ids]


def sample_weighted_with_ids(
    chunks: List[Chunk], scores: np.ndarray, k: int
) -> Tuple[List[Chunk], np.ndarray]:
    k = min(k, len(chunks))
    scores = np.maximum(np.asarray(scores, dtype=np.float64), 1e-8)
    if not np.isfinite(scores).all() or scores.sum() <= 0:
        ids = np.random.choice(len(chunks), size=k, replace=False)
    else:
        probs = scores / scores.sum()
        ids = np.random.choice(len(chunks), size=k, replace=False, p=probs)
    return [chunks[i] for i in ids], ids


def select_diverse_chunks(
    chunks: List[Chunk],
    scores: np.ndarray,
    overlap_matrix: np.ndarray,
    k: int,
    diversity_lambda: float = 0.65,
) -> List[Chunk]:
    """Greedy DPP-style selection: balance quality scores with pairwise diversity."""
    k = min(k, len(chunks))
    scores = np.maximum(np.asarray(scores, dtype=np.float64), 1e-8)
    scores = scores / scores.max()

    selected: List[int] = []
    remaining = list(range(len(chunks)))

    for _ in range(k):
        best_idx = -1
        best_val = -np.inf
        for i in remaining:
            quality = scores[i]
            if selected:
                sim = float(np.max(overlap_matrix[i, selected]))
            else:
                sim = 0.0
            val = (1 - diversity_lambda) * quality - diversity_lambda * sim
            if val > best_val:
                best_val = val
                best_idx = i
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [chunks[i] for i in selected]


def block_overlap_matrix_obs(
    obs_chunks: List[Chunk], observations_np: np.ndarray
) -> np.ndarray:
    n = len(obs_chunks)
    mat = np.zeros((n, n), dtype=np.float32)
    sets = []
    for s, e in obs_chunks:
        pt_ids = set(observations_np[s:e, 1].astype(int).tolist())
        sets.append(pt_ids)
    for i in range(n):
        for j in range(i + 1, n):
            inter = len(sets[i] & sets[j])
            union = len(sets[i] | sets[j])
            v = inter / max(union, 1)
            mat[i, j] = v
            mat[j, i] = v
    return mat


def block_overlap_matrix_points(
    point_chunks: List[Chunk], observations_np: np.ndarray
) -> np.ndarray:
    n = len(point_chunks)
    mat = np.zeros((n, n), dtype=np.float32)
    sets = []
    for s, e in point_chunks:
        mask = (observations_np[:, 1] >= s) & (observations_np[:, 1] < e)
        cam_ids = set(observations_np[mask, 0].astype(int).tolist())
        sets.append(cam_ids)
    for i in range(n):
        for j in range(i + 1, n):
            inter = len(sets[i] & sets[j])
            union = len(sets[i] | sets[j])
            v = inter / max(union, 1)
            mat[i, j] = v
            mat[j, i] = v
    return mat


def add_age_exploration(
    scores: np.ndarray, ages: np.ndarray, alpha: float = 0.75
) -> np.ndarray:
    """Blend informativeness scores with age-based exploration bonus."""
    scores = np.asarray(scores, dtype=np.float64)
    ages = np.asarray(ages, dtype=np.float64)
    age_bonus = ages / max(ages.max(), 1.0)
    return alpha * scores + (1.0 - alpha) * age_bonus
