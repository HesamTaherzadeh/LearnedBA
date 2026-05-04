import torch


def get_curriculum_weight_mode(iter_idx: int, total_iters: int) -> str:
    """Maps iteration index to a robust loss mode following an annealing schedule.

    0-35%:  cauchy   (strongest outlier suppression)
    35-70%: huber    (moderate)
    70-90%: soft_l2  (weak)
    90-100%: uniform (pure L2)
    """
    ratio = iter_idx / max(total_iters - 1, 1)
    if ratio < 0.35:
        return "cauchy"
    elif ratio < 0.70:
        return "huber"
    elif ratio < 0.90:
        return "soft_l2"
    else:
        return "uniform"


def compute_residual_weights_from_norm(
    residual_norm: torch.Tensor,
    mode: str = "huber",
    huber_delta: float = 2.0,
    cauchy_c: float = 2.0,
    soft_l2_delta: float = 6.0,
) -> torch.Tensor:
    """Per-observation robust weights given residual norms."""
    if mode == "uniform":
        w = torch.ones_like(residual_norm)
    elif mode == "huber":
        w = torch.ones_like(residual_norm)
        large = residual_norm > huber_delta
        w = torch.where(large, huber_delta / torch.clamp(residual_norm, min=1e-8), w)
    elif mode == "cauchy":
        r2 = residual_norm ** 2
        w = 1.0 / (1.0 + r2 / (cauchy_c ** 2))
    elif mode == "soft_l2":
        w = torch.ones_like(residual_norm)
        large = residual_norm > soft_l2_delta
        w = torch.where(large, soft_l2_delta / torch.clamp(residual_norm, min=1e-8), w)
    else:
        raise ValueError(f"Unknown weight mode: {mode}")

    return torch.clamp(w, min=1e-4, max=1.0)
