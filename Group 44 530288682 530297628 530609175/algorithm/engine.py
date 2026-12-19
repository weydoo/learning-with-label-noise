"""Reproducible training and evaluation on the three supplied image archives.

The fit API accepts only Xtr and noisy Str. Clean Xts/Yts are passed to the
separate evaluation API after all training and checkpoint selection finish.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import time

import numpy as np
import torch
from torch import nn

try:  # works both as a package import and when run from this directory
    from .losses import ClassificationLoss
    from .models import build_model, image_spec
except ImportError:
    from losses import ClassificationLoss
    from models import build_model, image_spec


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 5
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 3
    val_fraction: float = 0.2
    device: str = "auto"
    cpu_threads: int = 4
    gce_q: float = 0.7


@dataclass
class FitResult:
    model: nn.Module
    best_epoch: int
    best_val_loss: float
    history: list[dict[str, float]] = field(default_factory=list)
    duration_seconds: float = 0.0
    device: str = "cpu"
    train_size: int = 0
    val_size: int = 0


def split_noisy_indices(
    n_samples: int, seed: int, val_fraction: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed random 80/20 split shared across methods for each seed."""
    if n_samples < 2 or not 0 < val_fraction < 1:
        raise ValueError("Need at least two rows and val_fraction in (0,1)")
    permutation = np.random.default_rng(seed).permutation(n_samples)
    n_val = int(round(n_samples * val_fraction))
    n_val = max(1, min(n_samples - 1, n_val))
    return permutation[n_val:], permutation[:n_val]


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable in this environment")
    return device


def _seed(seed: int, cpu_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if cpu_threads > 0:
        torch.set_num_threads(cpu_threads)


def _validate_images(images: np.ndarray, dataset: str) -> None:
    channels, side = image_spec(dataset)
    expected = (side, side, channels) if channels == 3 else (side * side,)
    if images.ndim != len(expected) + 1 or images.shape[1:] != expected:
        raise ValueError(f"Expected images with trailing shape {expected}; got {images.shape}")
    if images.dtype != np.uint8:
        raise ValueError("Archive images are expected as uint8 values in [0,255]")


def _image_batch(images: np.ndarray, indices: np.ndarray, dataset: str, device: torch.device) -> torch.Tensor:
    channels, side = image_spec(dataset)
    raw = np.ascontiguousarray(images[indices])
    batch = torch.from_numpy(raw).to(device=device, dtype=torch.float32)
    if channels == 3:
        batch = batch.permute(0, 3, 1, 2).contiguous()
    else:
        batch = batch.reshape(-1, 1, side, side)
    return batch.div_(255.0)


def _iter_batches(indices: np.ndarray, batch_size: int):
    for start in range(0, len(indices), batch_size):
        yield indices[start : start + batch_size]


def fit_model(
    Xtr: np.ndarray,
    Str: np.ndarray,
    dataset: str,
    method: str,
    seed: int,
    config: TrainConfig | None = None,
    transition: np.ndarray | None = None,
    train_indices: np.ndarray | None = None,
    val_indices: np.ndarray | None = None,
) -> FitResult:
    """Fit one model and select its checkpoint by noisy validation objective.

    `method` is 'ce', 'gce', or 'forward'. For forward correction, transition
    rows index clean classes and columns index observed noisy classes. Passing
    explicit indices lets a driver reuse the same split across classifiers.
    """
    config = config or TrainConfig()
    _validate_images(Xtr, dataset)
    labels = np.asarray(Str)
    if labels.shape != (len(Xtr),) or not np.isin(labels, (0, 1, 2)).all():
        raise ValueError("Str must contain one noisy label in {0,1,2} per Xtr row")
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if (train_indices is None) != (val_indices is None):
        raise ValueError("Supply both train_indices and val_indices, or neither")
    if train_indices is None:
        train_indices, val_indices = split_noisy_indices(len(Xtr), seed, config.val_fraction)
    train_indices = np.asarray(train_indices, dtype=np.int64)
    val_indices = np.asarray(val_indices, dtype=np.int64)
    if not len(train_indices) or not len(val_indices):
        raise ValueError("Training and validation splits must both be nonempty")
    if (train_indices.min() < 0 or val_indices.min() < 0 or
            train_indices.max() >= len(Xtr) or val_indices.max() >= len(Xtr)):
        raise ValueError("Split index outside Xtr")
    if np.intersect1d(train_indices, val_indices).size:
        raise ValueError("Training and validation indices must be disjoint")

    _seed(seed, config.cpu_threads)
    device = _resolve_device(config.device)
    model = build_model(dataset).to(device)
    objective = ClassificationLoss(method, transition, config.gce_q).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    clock_start = time.perf_counter()
    shuffle_rng = np.random.default_rng(seed + 10_000)

    for epoch in range(1, config.epochs + 1):
        model.train()
        shuffled = shuffle_rng.permutation(train_indices)
        train_sum = 0.0
        for rows in _iter_batches(shuffled, config.batch_size):
            inputs = _image_batch(Xtr, rows, dataset, device)
            targets = torch.as_tensor(labels[rows].astype(np.int64), device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(inputs), targets)
            loss.backward()
            optimizer.step()
            train_sum += float(loss.detach()) * len(rows)

        model.eval()
        val_sum = 0.0
        with torch.inference_mode():
            for rows in _iter_batches(val_indices, config.batch_size):
                inputs = _image_batch(Xtr, rows, dataset, device)
                targets = torch.as_tensor(labels[rows].astype(np.int64), device=device)
                val_sum += float(objective(model(inputs), targets)) * len(rows)
        train_loss = train_sum / len(train_indices)
        val_loss = val_sum / len(val_indices)
        history.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_loss - 1e-7:
            best_loss, best_epoch = val_loss, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if config.patience > 0 and epoch - best_epoch >= config.patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    if device.type == "mps":
        torch.mps.synchronize()
    return FitResult(
        model=model,
        best_epoch=best_epoch,
        best_val_loss=best_loss,
        history=history,
        duration_seconds=time.perf_counter() - clock_start,
        device=str(device),
        train_size=len(train_indices),
        val_size=len(val_indices),
    )


def predict_proba(
    model: nn.Module,
    images: np.ndarray,
    dataset: str,
    indices: np.ndarray | None = None,
    batch_size: int = 512,
) -> np.ndarray:
    """Return clean-class probabilities in the order of `indices`."""
    _validate_images(images, dataset)
    if indices is None:
        indices = np.arange(len(images), dtype=np.int64)
    else:
        indices = np.asarray(indices, dtype=np.int64)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = next(model.parameters()).device
    model.eval()
    pieces = []
    with torch.inference_mode():
        for rows in _iter_batches(indices, batch_size):
            inputs = _image_batch(images, rows, dataset, device)
            pieces.append(model(inputs).softmax(dim=1).cpu().numpy())
    return np.concatenate(pieces, axis=0) if pieces else np.empty((0, 3), dtype=np.float32)


def evaluate_model(
    model: nn.Module,
    Xts: np.ndarray,
    Yts: np.ndarray,
    dataset: str,
    batch_size: int = 512,
) -> dict:
    """Evaluate once on the held-out clean test set after model selection."""
    labels = np.asarray(Yts, dtype=np.int64)
    if labels.shape != (len(Xts),) or not np.isin(labels, (0, 1, 2)).all():
        raise ValueError("Yts must have one three-class label per test image")
    predictions = predict_proba(model, Xts, dataset, batch_size=batch_size).argmax(axis=1)
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    recall = np.diag(confusion) / np.maximum(confusion.sum(axis=1), 1)
    return {
        "accuracy": float((predictions == labels).mean()),
        "balanced_accuracy": float(recall.mean()),
        "per_class_recall": recall.tolist(),
        "confusion_matrix": confusion.tolist(),
        "n_test": len(labels),
    }
