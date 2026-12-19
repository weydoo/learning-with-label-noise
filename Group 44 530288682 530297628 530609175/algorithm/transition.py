"""Estimate class-conditional label noise from noisy-class posteriors.

All transition matrices here use ``T[i, j] = P(noisy=j | true=i)``.  A model
trained on noisy labels estimates ``P(noisy | x)``.  Under class-conditional
noise and a nearly pure example of class i, that posterior approaches row i
of T (Patrini et al., CVPR 2017).  This is an assumption, not an identity for
arbitrary data or an overfit model.  No clean labels or test data are used by
the estimator.
"""

from __future__ import annotations

import numpy as np


FASHION_T30 = np.array(
    [[0.7, 0.3, 0.0], [0.0, 0.7, 0.3], [0.3, 0.0, 0.7]], dtype=np.float64
)
FASHION_T60 = np.array(
    [[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]], dtype=np.float64
)


def _validate_probabilities(probabilities: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2 or p.shape[0] < 2:
        raise ValueError("probabilities must have shape (n_examples, n_classes), with both dimensions >= 2")
    if not np.isfinite(p).all() or np.any(p < -1e-8) or np.any(p > 1 + 1e-8):
        raise ValueError("probabilities must contain finite values in [0, 1]")
    if not np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-5):
        raise ValueError("each posterior row must sum to one")
    return np.clip(p, 0.0, 1.0) / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)


def _validate_transition(matrix: np.ndarray, *, classes: int | None = None) -> np.ndarray:
    t = np.asarray(matrix, dtype=np.float64)
    if t.ndim != 2 or t.shape[0] != t.shape[1] or t.shape[0] < 2:
        raise ValueError("transition matrix must be square with at least two classes")
    if classes is not None and t.shape != (classes, classes):
        raise ValueError("transition matrices must have the same class count")
    if not np.isfinite(t).all() or np.any(t < -1e-8) or np.any(t > 1 + 1e-8):
        raise ValueError("transition matrix entries must be finite probabilities")
    if not np.allclose(t.sum(axis=1), 1.0, rtol=0, atol=1e-5):
        raise ValueError("transition matrix rows must sum to one")
    return t


def estimate_transition_matrix(
    probabilities: np.ndarray,
    *,
    quantile: float = 0.97,
    band_width: float = 0.02,
    min_anchor_count: int = 8,
    trim_fraction: float = 0.1,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Estimate ``T[true_class, noisy_class]`` from noisy posterior predictions.

    ``probabilities`` must come from examples in the current noisy-training
    split, preferably with an early-stopped or out-of-fold noisy-label model.
    For each class, select examples whose posterior for that class lies between
    its ``quantile`` and ``quantile + band_width``.  This local band implements
    a robust version of Patrini et al.'s 97th-percentile anchor selection and
    omits the most extreme tail.  If the band is too small, the examples
    closest to the target quantile are used instead.  The farthest fraction of
    selected posterior vectors from their componentwise median is trimmed,
    then the remaining vectors are averaged.  This average remains a valid
    probability vector without changing class meaning or imposing symmetry.

    The estimator cannot certify that anchor examples exist, that the model is
    calibrated, or that rows correspond to true classes when a noisy class is
    maximized by another true class.  No labels are accepted by this function.
    """
    p = _validate_probabilities(probabilities)
    n, classes = p.shape
    if not (0.5 <= quantile < 1.0):
        raise ValueError("quantile must be in [0.5, 1)")
    if not (0 < band_width <= 1.0 - quantile):
        raise ValueError("band_width must be positive and quantile + band_width <= 1")
    if not isinstance(min_anchor_count, (int, np.integer)) or not (2 <= min_anchor_count <= n):
        raise ValueError("min_anchor_count must be an integer between 2 and n_examples")
    if not (0 <= trim_fraction < 0.5):
        raise ValueError("trim_fraction must be in [0, 0.5)")

    transition = np.empty((classes, classes), dtype=np.float64)
    diagnostics: dict = {
        "method": "posterior_quantile_band_trimmed_mean",
        "n_examples": n,
        "quantile": quantile,
        "band_width": band_width,
        "rows": [],
    }

    for i in range(classes):
        score = p[:, i]
        lower, upper = np.quantile(score, [quantile, quantile + band_width])
        candidates = np.flatnonzero((score >= lower) & (score <= upper))
        used_fallback = candidates.size < min_anchor_count
        if used_fallback:
            # Stable sorting makes ties reproducible for a fixed input order.
            candidates = np.argsort(np.abs(score - lower), kind="stable")[:min_anchor_count]

        vectors = p[candidates]
        center = np.median(vectors, axis=0)
        distance = np.abs(vectors - center).sum(axis=1)
        n_trim = min(int(np.floor(candidates.size * trim_fraction)), candidates.size - 1)
        keep = np.argsort(distance, kind="stable")[: candidates.size - n_trim]
        transition[i] = vectors[keep].mean(axis=0)

        diagnostics["rows"].append(
            {
                "class": i,
                "score_quantile": float(lower),
                "score_band_upper": float(upper),
                "n_candidates": int(candidates.size),
                "n_retained": int(keep.size),
                "fallback_to_nearest_quantile": bool(used_fallback),
                "diagonal_margin": float(transition[i, i] - np.max(np.delete(transition[i], i))),
            }
        )

    # Floating point averaging should already sum to one; normalize only for
    # harmless numerical drift, not to enforce a noise assumption.
    transition /= transition.sum(axis=1, keepdims=True)
    return (transition, diagnostics) if return_diagnostics else transition


def transition_error(estimated: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Quantify estimation error when a known transition matrix is supplied.

    Do not use this for an unknown CIFAR transition: there is no ground truth
    matrix to compare to.  Row total variation is half the row L1 distance.
    """
    estimate = _validate_transition(estimated)
    reference = _validate_transition(truth, classes=estimate.shape[0])
    delta = estimate - reference
    row_tv = 0.5 * np.abs(delta).sum(axis=1)
    return {
        "frobenius": float(np.linalg.norm(delta)),
        "mean_row_tv": float(row_tv.mean()),
        "max_row_tv": float(row_tv.max()),
        "mean_absolute_entry": float(np.abs(delta).mean()),
    }
