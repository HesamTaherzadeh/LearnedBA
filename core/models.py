import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple


class PKSBlockSamplerMLP(nn.Module):
    """Predicts block informativeness score (scalar) from geometric features."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class BipartiteSamplerGNN(nn.Module):
    """Lightweight bipartite message-passing net for camera-point graph scoring."""

    def __init__(self, cam_feat_dim: int, pt_feat_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.cam_enc = nn.Sequential(
            nn.Linear(cam_feat_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.pt_enc = nn.Sequential(
            nn.Linear(pt_feat_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.cam_score = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Softplus())
        self.pt_score = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Softplus())

    def forward(
        self,
        cam_feats: torch.Tensor,
        pt_feats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cam_h = self.cam_enc(cam_feats)
        pt_h = self.pt_enc(pt_feats)
        return self.cam_score(cam_h).squeeze(-1), self.pt_score(pt_h).squeeze(-1)


def _normalize(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True) + 1e-6
    return (x - mean) / std, mean.astype(np.float32), std.astype(np.float32)


def train_pks_sampler_mlp(
    features: np.ndarray,
    targets: np.ndarray,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    hidden_dim: int = 64,
    epochs: int = 100,
    batch_size: int = 20000,
    lr: float = 1e-3,
) -> Tuple[PKSBlockSamplerMLP, np.ndarray, np.ndarray]:
    features_n, mean, std = _normalize(features)

    x = torch.tensor(features_n, device=device, dtype=dtype)
    y = torch.tensor(targets, device=device, dtype=dtype)
    y = y / torch.clamp(y.mean(), min=1e-6)

    model = PKSBlockSamplerMLP(features.shape[1], hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        for start in range(0, len(x), batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            pred = model(xb)
            loss = torch.mean((pred - yb) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (epoch + 1) % max(epochs // 4, 1) == 0:
            print(f"  [MLP epoch {epoch+1}/{epochs}] loss={loss.item():.6f}")

    return model, mean, std


def predict_pks_scores(
    model: PKSBlockSamplerMLP,
    features: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> np.ndarray:
    features_n = (features - mean) / std
    x = torch.tensor(features_n, device=device, dtype=dtype)
    with torch.no_grad():
        scores = model(x).detach().cpu().numpy()
    return np.maximum(scores, 1e-8)
