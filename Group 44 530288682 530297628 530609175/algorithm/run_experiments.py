"""Run the fixed ten-split noisy-label study after protocol approval.

Only Xtr and noisy Str enter training, estimation, and checkpoint selection.
Xts/Yts are loaded after both final models for a split have been selected.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

try:
    from .engine import TrainConfig, evaluate_model, fit_model, predict_proba, split_noisy_indices
    from .transition import FASHION_T30, FASHION_T60, estimate_transition_matrix, transition_error
except ImportError:
    from engine import TrainConfig, evaluate_model, fit_model, predict_proba, split_noisy_indices
    from transition import FASHION_T30, FASHION_T60, estimate_transition_matrix, transition_error


CODE_FILES = ("run_experiments.py", "engine.py", "models.py", "losses.py", "transition.py")
KNOWN = {"fashion_0.3": FASHION_T30, "fashion_0.6": FASHION_T60}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_indices(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def fingerprint(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def save_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as out:
            json.dump(payload, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("approved") is not True:
        raise RuntimeError("Protocol is pending approval; no dataset runs may start.")
    seeds = protocol.get("seeds")
    if seeds != list(range(100, 110)):
        raise ValueError("The frozen protocol requires seeds 100–109 (ten independent splits).")
    if protocol.get("methods") != ["forward", "gce"]:
        raise ValueError("The frozen protocol requires forward and GCE classifiers.")
    if protocol.get("split", {}).get("validation_fraction") != 0.2:
        raise ValueError("The frozen protocol requires an 80/20 train/validation split.")
    train = protocol.get("training", {})
    if not isinstance(train.get("epochs"), int) or train["epochs"] < 1:
        raise ValueError("Set a positive epoch budget after the pilot.")
    if train.get("gce_q") != 0.7:
        raise ValueError("The frozen protocol requires GCE q=0.7.")
    warmup_epochs = protocol.get("warmup_epochs")
    if warmup_epochs is not None and (not isinstance(warmup_epochs, int) or warmup_epochs < 1):
        raise ValueError("warmup_epochs must be a positive integer or null.")
    if len(protocol.get("datasets", [])) != 3:
        raise ValueError("The protocol must name all three supplied datasets.")
    return protocol


def training_config(protocol: dict) -> TrainConfig:
    params = dict(protocol["training"])
    params["val_fraction"] = protocol["split"]["validation_fraction"]
    return TrainConfig(**params)


def validate_archive_training(Xtr: np.ndarray, Str: np.ndarray, dataset: str) -> None:
    if dataset.lower().startswith("fashion"):
        expected_shape, expected_n = (784,), 18000
    elif dataset.lower().startswith("cifar"):
        expected_shape, expected_n = (32, 32, 3), 15000
    else:
        raise ValueError(f"Unexpected dataset {dataset}")
    if Xtr.shape != (expected_n, *expected_shape) or Xtr.dtype != np.uint8:
        raise ValueError(f"Unexpected {dataset} Xtr shape or dtype: {Xtr.shape}, {Xtr.dtype}")
    if Str.shape != (expected_n,) or not np.isin(Str, [0, 1, 2]).all():
        raise ValueError(f"Unexpected {dataset} Str labels")


def validate_split(train_idx: np.ndarray, val_idx: np.ndarray, n: int) -> None:
    if len(train_idx) != n * 4 // 5 or len(val_idx) != n // 5:
        raise AssertionError("The split must contain exactly 80% training and 20% validation rows")
    if np.unique(np.concatenate([train_idx, val_idx])).size != n:
        raise AssertionError("The split must be a disjoint complete partition of Xtr")


def environment_metadata() -> dict:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cpu_count": os.cpu_count(),
    }


def completed_matching_record(path: Path, expected_fingerprint: str, overwrite_mismatched: bool) -> bool:
    if not path.exists():
        return False
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        print(f"Ignoring incomplete record {path}", flush=True)
        return False
    if record.get("status") != "complete":
        print(f"Ignoring interrupted record {path}", flush=True)
        return False
    if record.get("fingerprint") == expected_fingerprint:
        print(f"Skipping matching completed run {path.name}", flush=True)
        return True
    if not overwrite_mismatched:
        raise RuntimeError(
            f"Existing completed run has a different protocol/code/data fingerprint: {path}. "
            "Use another results directory or --overwrite-mismatched."
        )
    print(f"Recomputing mismatched run {path.name}", flush=True)
    return False


def run_split(
    dataset_info: dict,
    seed: int,
    archive_path: Path,
    protocol: dict,
    protocol_hash: str,
    code_hashes: dict,
    data_hash: str,
    results_dir: Path,
    overwrite_mismatched: bool,
) -> None:
    dataset = dataset_info["name"]
    path = results_dir / "runs" / f"{dataset}_seed{seed}.json"
    basis = {
        "protocol_sha256": protocol_hash,
        "code_sha256": code_hashes,
        "archive_sha256": data_hash,
        "dataset": dataset,
        "seed": seed,
    }
    run_fingerprint = fingerprint(basis)
    if completed_matching_record(path, run_fingerprint, overwrite_mismatched):
        return

    clock_start = time.perf_counter()
    config = training_config(protocol)
    warmup_config = replace(config, epochs=protocol.get("warmup_epochs") or config.epochs)
    with np.load(archive_path, allow_pickle=False) as archive:
        if set(archive.files) != {"Xtr", "Str", "Xts", "Yts"}:
            raise ValueError(f"Unexpected NPZ keys in {archive_path.name}")
        # Clean test arrays deliberately remain unread until both final fits finish.
        Xtr, Str = archive["Xtr"], archive["Str"]
        validate_archive_training(Xtr, Str, dataset)
        train_idx, val_idx = split_noisy_indices(len(Str), seed, config.val_fraction)
        validate_split(train_idx, val_idx, len(Str))
        split_info = {
            "train_indices_sha256": sha256_indices(train_idx),
            "validation_indices_sha256": sha256_indices(val_idx),
            "train_size": len(train_idx),
            "validation_size": len(val_idx),
            "train_noisy_label_counts": np.bincount(Str[train_idx].astype(int), minlength=3).tolist(),
            "validation_noisy_label_counts": np.bincount(Str[val_idx].astype(int), minlength=3).tolist(),
        }

        print(f"{dataset} seed {seed}: CE warmup", flush=True)
        warmup = fit_model(
            Xtr, Str, dataset, "ce", seed, warmup_config,
            train_indices=train_idx, val_indices=val_idx,
        )
        noisy_posteriors = predict_proba(warmup.model, Xtr, dataset, indices=train_idx)
        T_est, diagnostics = estimate_transition_matrix(
            noisy_posteriors, return_diagnostics=True, **protocol["estimator"]
        )
        warmup_info = {
            "best_epoch": warmup.best_epoch,
            "best_noisy_validation_loss": warmup.best_val_loss,
            "history": warmup.history,
            "fit_seconds": warmup.duration_seconds,
            "posterior_source": "Xtr training subset only, CE best noisy-validation checkpoint",
        }
        del noisy_posteriors, warmup
        gc.collect()

        known_name = dataset_info.get("known_transition")
        T_known = KNOWN[known_name] if known_name else None
        T_used = T_known if T_known is not None else T_est
        matrix_error = transition_error(T_est, T_known) if T_known is not None else None

        # Same seed resets network initialization and data order in fit_model.
        # Both models are fresh; neither inherits CE warmup weights.
        fits = {}
        for method in protocol["methods"]:
            print(f"{dataset} seed {seed}: {method}", flush=True)
            fits[method] = fit_model(
                Xtr, Str, dataset, method, seed, config,
                transition=T_used if method == "forward" else None,
                train_indices=train_idx, val_indices=val_idx,
            )

        # All training and noisy-validation checkpoint selection is now frozen.
        Xts, Yts = archive["Xts"], archive["Yts"]
        methods = {}
        for method in protocol["methods"]:
            fit = fits.pop(method)
            evaluation = evaluate_model(fit.model, Xts, Yts, dataset)
            methods[method] = {
                "best_epoch": fit.best_epoch,
                "best_noisy_validation_loss": fit.best_val_loss,
                "history": fit.history,
                "fit_seconds": fit.duration_seconds,
                "device": fit.device,
                "test": evaluation,
            }
            del fit
            gc.collect()
        del Xts, Yts, Xtr, Str

    record = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprint": run_fingerprint,
        **basis,
        "environment": environment_metadata(),
        "training_config": asdict(config),
        "warmup_training_config": asdict(warmup_config),
        "split": split_info,
        "warmup": warmup_info,
        "transition": {
            "orientation": "T[clean_class, noisy_class]",
            "estimated": T_est.tolist(),
            "used_by_forward": T_used.tolist(),
            "used_source": "known_assignment_matrix" if T_known is not None else "estimated_from_training_subset",
            "known": T_known.tolist() if T_known is not None else None,
            "estimation_error": matrix_error,
            "diagnostics": diagnostics,
        },
        "methods": methods,
        "total_seconds": time.perf_counter() - clock_start,
    }
    save_json_atomic(path, record)
    print(f"Saved {path} ({record['total_seconds']:.1f} s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument("--results-dir", type=Path, default=Path("../results"))
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--overwrite-mismatched", action="store_true")
    args = parser.parse_args()

    protocol = load_protocol(args.protocol)
    protocol_hash = sha256_file(args.protocol)
    code_hashes = {name: sha256_file(Path(__file__).with_name(name)) for name in CODE_FILES}
    args.results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.results_dir / "manifest.json"
    data_hashes = {}
    for info in protocol["datasets"]:
        path = args.data_dir / info["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing dataset: {path}")
        data_hashes[info["name"]] = sha256_file(path)
    manifest = {
        "protocol": protocol,
        "protocol_sha256": protocol_hash,
        "code_sha256": code_hashes,
        "data_sha256": data_hashes,
        "environment": environment_metadata(),
    }
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old != manifest and not args.overwrite_mismatched:
            raise RuntimeError(
                "Existing manifest differs from this protocol, code, data, or environment. "
                "Use another results directory or --overwrite-mismatched."
            )
    save_json_atomic(manifest_path, manifest)

    for info in protocol["datasets"]:
        for seed in protocol["seeds"]:
            run_split(
                info, seed, args.data_dir / info["file"], protocol,
                protocol_hash, code_hashes, data_hashes[info["name"]],
                args.results_dir, args.overwrite_mismatched,
            )

    try:
        from .summarize_results import summarize
    except ImportError:
        from summarize_results import summarize
    summarize(args.results_dir)


if __name__ == "__main__":
    main()
