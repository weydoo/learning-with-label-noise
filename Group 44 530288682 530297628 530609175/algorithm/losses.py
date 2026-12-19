"""Training objectives for clean and noisy three-class labels."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def validate_transition(transition: np.ndarray | torch.Tensor) -> np.ndarray:
    """Validate a row-stochastic T[i,j] = P(noisy=j | clean=i)."""
    t = np.asarray(transition, dtype=np.float64)
    if t.shape != (3, 3) or not np.isfinite(t).all():
        raise ValueError("Transition matrix must be a finite 3x3 array")
    if (t < 0).any() or not np.allclose(t.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Transition rows must be nonnegative and sum to one")
    return t


class ClassificationLoss(nn.Module):
    def __init__(
        self,
        method: str,
        transition: np.ndarray | torch.Tensor | None = None,
        gce_q: float = 0.7,
    ) -> None:
        super().__init__()
        if method not in {"ce", "forward", "gce"}:
            raise ValueError(f"Unknown training objective: {method}")
        if method == "forward" and transition is None:
            raise ValueError("Forward correction requires a transition matrix")
        if not 0 < gce_q <= 1:
            raise ValueError("gce_q must be in (0, 1]")
        self.method = method
        self.gce_q = gce_q
        if transition is None:
            self.register_buffer("transition", torch.empty(0))
        else:
            self.register_buffer(
                "transition", torch.as_tensor(validate_transition(transition), dtype=torch.float32)
            )

    def forward(self, logits: torch.Tensor, noisy_labels: torch.Tensor) -> torch.Tensor:
        if self.method == "ce":
            return F.cross_entropy(logits, noisy_labels)
        p = F.softmax(logits, dim=1)
        if self.method == "forward":
            # Rows of T index the latent clean class; columns index observed labels.
            noisy_p = p @ self.transition.to(dtype=p.dtype)
            selected = noisy_p.gather(1, noisy_labels[:, None]).squeeze(1)
            return -selected.clamp_min(1e-8).log().mean()
        selected = p.gather(1, noisy_labels[:, None]).squeeze(1)
        return ((1.0 - selected.clamp_min(1e-8).pow(self.gce_q)) / self.gce_q).mean()
