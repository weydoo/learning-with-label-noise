"""Validate and aggregate the thirty completed paired experiment records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def _fingerprint(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _save_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _mean_sd(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Need at least two finite observations for sample SD")
    return {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)), "n": len(values)}


def _read_complete(path: Path, expected_basis: dict) -> dict:
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Missing or interrupted run: {path}") from exc
    if run.get("status") != "complete":
        raise RuntimeError(f"Incomplete run: {path}")
    if run.get("fingerprint") != _fingerprint(expected_basis):
        raise RuntimeError(f"Run fingerprint does not match manifest: {path}")
    split = run["split"]
    if split["train_size"] + split["validation_size"] not in (15000, 18000):
        raise RuntimeError(f"Unexpected split size: {path}")
    if split["train_size"] != 4 * split["validation_size"]:
        raise RuntimeError(f"Split is not exactly 80/20: {path}")
    if set(run["methods"]) != {"forward", "gce"}:
        raise RuntimeError(f"Expected both methods: {path}")
    transition = np.asarray(run["transition"]["estimated"], dtype=float)
    if transition.shape != (3, 3) or not np.isfinite(transition).all():
        raise RuntimeError(f"Invalid transition matrix: {path}")
    if (transition < -1e-8).any() or not np.allclose(transition.sum(axis=1), 1):
        raise RuntimeError(f"Transition matrix is not row-stochastic: {path}")
    for method in ("forward", "gce"):
        outcome = run["methods"][method]["test"]
        accuracy = outcome["accuracy"]
        confusion = np.asarray(outcome["confusion_matrix"])
        if not 0 <= accuracy <= 1 or confusion.shape != (3, 3):
            raise RuntimeError(f"Invalid test result: {path}, {method}")
        if int(confusion.sum()) != outcome["n_test"] or outcome["n_test"] != 3000:
            raise RuntimeError(f"Test confusion matrix count mismatch: {path}, {method}")
        if not np.isclose(np.trace(confusion) / confusion.sum(), accuracy, atol=1e-8):
            raise RuntimeError(f"Test accuracy disagrees with confusion matrix: {path}, {method}")
        recall = np.diag(confusion) / np.maximum(confusion.sum(axis=1), 1)
        if not np.allclose(recall, outcome["per_class_recall"], atol=1e-8):
            raise RuntimeError(f"Class recall disagrees with confusion matrix: {path}, {method}")
    return run


def summarize(results_dir: Path) -> dict:
    results_dir = Path(results_dir)
    manifest_path = results_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = manifest["protocol"]
    if protocol.get("approved") is not True or protocol.get("seeds") != list(range(100, 110)):
        raise RuntimeError("Summary requires the approved ten-seed protocol")

    accuracy_rows = []
    transition_rows = []
    run_rows = []
    full_summary: dict = {
        "protocol_sha256": manifest["protocol_sha256"],
        "data_sha256": manifest["data_sha256"],
        "code_sha256": manifest["code_sha256"],
        "definitions": {
            "accuracy": "Clean test top-1 accuracy as a percentage",
            "accuracy_sd": "Sample standard deviation across ten different 80/20 splits (ddof=1), percentage points",
            "paired_difference": "Forward minus GCE accuracy within the same split, percentage points",
            "transition": "Rows: latent clean classes; columns: observed noisy classes",
        },
        "datasets": {},
    }

    for info in protocol["datasets"]:
        dataset = info["name"]
        runs = []
        for seed in protocol["seeds"]:
            basis = {
                "protocol_sha256": manifest["protocol_sha256"],
                "code_sha256": manifest["code_sha256"],
                "archive_sha256": manifest["data_sha256"][dataset],
                "dataset": dataset,
                "seed": seed,
            }
            path = results_dir / "runs" / f"{dataset}_seed{seed}.json"
            runs.append(_read_complete(path, basis))

        train_hashes = [run["split"]["train_indices_sha256"] for run in runs]
        val_hashes = [run["split"]["validation_indices_sha256"] for run in runs]
        if len(set(train_hashes)) != 10 or len(set(val_hashes)) != 10:
            raise RuntimeError(f"The ten {dataset} splits are not distinct")

        accuracies = {
            method: np.array([r["methods"][method]["test"]["accuracy"] for r in runs]) * 100
            for method in ("forward", "gce")
        }
        paired = accuracies["forward"] - accuracies["gce"]
        method_summary = {method: _mean_sd(scores) for method, scores in accuracies.items()}
        paired_summary = _mean_sd(paired)
        for method, values in method_summary.items():
            accuracy_rows.append({
                "dataset": dataset, "method": method, "n": values["n"],
                "mean_accuracy_percent": values["mean"],
                "sample_sd_percentage_points": values["sample_sd"],
            })
        accuracy_rows.append({
            "dataset": dataset, "method": "forward_minus_gce_paired", "n": paired_summary["n"],
            "mean_accuracy_percent": paired_summary["mean"],
            "sample_sd_percentage_points": paired_summary["sample_sd"],
        })

        matrices = np.asarray([r["transition"]["estimated"] for r in runs], dtype=float)
        mean_matrix = matrices.mean(axis=0)
        sd_matrix = matrices.std(axis=0, ddof=1)
        for i in range(3):
            for j in range(3):
                transition_rows.append({
                    "dataset": dataset, "clean_class": i, "noisy_class": j,
                    "mean_estimate": float(mean_matrix[i, j]),
                    "sample_sd": float(sd_matrix[i, j]),
                    "known_value": (
                        runs[0]["transition"]["known"][i][j]
                        if runs[0]["transition"]["known"] is not None else ""
                    ),
                })
        errors = None
        if runs[0]["transition"]["estimation_error"] is not None:
            keys = runs[0]["transition"]["estimation_error"]
            errors = {key: _mean_sd(np.array([
                r["transition"]["estimation_error"][key] for r in runs
            ])) for key in keys}

        runtime = {key: _mean_sd(np.array([
            r["warmup"]["fit_seconds"] if key == "warmup"
            else r["methods"][key]["fit_seconds"] if key in ("forward", "gce")
            else r["total_seconds"]
            for r in runs
        ])) for key in ("warmup", "forward", "gce", "total")}
        selected_epochs = {key: _mean_sd(np.array([
            r["warmup"]["best_epoch"] if key == "warmup"
            else r["methods"][key]["best_epoch"]
            for r in runs
        ])) for key in ("warmup", "forward", "gce")}
        per_class_recall = {}
        confusion_sums = {}
        mean_learning_curves = {}
        for method in ("forward", "gce"):
            recalls = np.asarray([
                r["methods"][method]["test"]["per_class_recall"] for r in runs
            ], dtype=float)
            per_class_recall[method] = {
                str(class_id): _mean_sd(recalls[:, class_id] * 100)
                for class_id in range(3)
            }
            confusion_sums[method] = np.asarray([
                r["methods"][method]["test"]["confusion_matrix"] for r in runs
            ], dtype=np.int64).sum(axis=0).tolist()
            max_epochs = max(len(r["methods"][method]["history"]) for r in runs)
            curve = []
            for epoch in range(1, max_epochs + 1):
                rows = [
                    r["methods"][method]["history"][epoch - 1]
                    for r in runs if len(r["methods"][method]["history"]) >= epoch
                ]
                curve.append({
                    "epoch": epoch,
                    "n_active_runs": len(rows),
                    "mean_train_loss": float(np.mean([x["train_loss"] for x in rows])),
                    "mean_noisy_validation_loss": float(np.mean([x["val_loss"] for x in rows])),
                })
            mean_learning_curves[method] = curve

        full_summary["datasets"][dataset] = {
            "n_runs": len(runs),
            "seeds": [r["seed"] for r in runs],
            "accuracy_percent": method_summary,
            "paired_forward_minus_gce_percentage_points": paired_summary,
            "estimated_transition_mean": mean_matrix.tolist(),
            "estimated_transition_entry_sample_sd": sd_matrix.tolist(),
            "known_transition": runs[0]["transition"]["known"],
            "estimation_error": errors,
            "runtime_seconds": runtime,
            "selected_best_epoch": selected_epochs,
            "per_class_recall_percent": per_class_recall,
            "confusion_matrix_sum_over_ten_runs": confusion_sums,
            "mean_learning_curve": mean_learning_curves,
            "fit_counts": {"ce_warmup": 10, "forward": 10, "gce": 10},
        }

        for r in runs:
            row = {
                "dataset": dataset,
                "seed": r["seed"],
                "train_indices_sha256": r["split"]["train_indices_sha256"],
                "validation_indices_sha256": r["split"]["validation_indices_sha256"],
                "forward_accuracy_percent": 100 * r["methods"]["forward"]["test"]["accuracy"],
                "gce_accuracy_percent": 100 * r["methods"]["gce"]["test"]["accuracy"],
                "paired_difference_percentage_points": 100 * (
                    r["methods"]["forward"]["test"]["accuracy"]
                    - r["methods"]["gce"]["test"]["accuracy"]
                ),
                "warmup_best_epoch": r["warmup"]["best_epoch"],
                "forward_best_epoch": r["methods"]["forward"]["best_epoch"],
                "gce_best_epoch": r["methods"]["gce"]["best_epoch"],
                "total_seconds": r["total_seconds"],
            }
            error = r["transition"]["estimation_error"]
            row["transition_frobenius_error"] = error["frobenius"] if error else ""
            row["transition_mean_row_tv_error"] = error["mean_row_tv"] if error else ""
            run_rows.append(row)

    _save_json(results_dir / "summary.json", full_summary)
    _save_csv(
        results_dir / "accuracy_summary.csv",
        ["dataset", "method", "n", "mean_accuracy_percent", "sample_sd_percentage_points"],
        accuracy_rows,
    )
    _save_csv(
        results_dir / "transition_summary.csv",
        ["dataset", "clean_class", "noisy_class", "mean_estimate", "sample_sd", "known_value"],
        transition_rows,
    )
    _save_csv(
        results_dir / "individual_runs.csv",
        ["dataset", "seed", "train_indices_sha256", "validation_indices_sha256",
         "forward_accuracy_percent", "gce_accuracy_percent", "paired_difference_percentage_points",
         "warmup_best_epoch", "forward_best_epoch", "gce_best_epoch", "total_seconds",
         "transition_frobenius_error", "transition_mean_row_tv_error"],
        run_rows,
    )

    table = [
        "% Generated from the thirty completed run records; values are percentages.",
        "\\begin{tabular}{lcc}",
        "\\hline",
        "Dataset & Forward correction & GCE ($q=0.7$) \\\\ ",
        "\\hline",
    ]
    for info in protocol["datasets"]:
        dataset = info["name"]
        values = full_summary["datasets"][dataset]["accuracy_percent"]
        label = dataset.replace("_", "\\_")
        fwd, gce = values["forward"], values["gce"]
        table.append(
            f"{label} & ${fwd['mean']:.2f} \\pm {fwd['sample_sd']:.2f}$"
            f" & ${gce['mean']:.2f} \\pm {gce['sample_sd']:.2f}$ \\\\ "
        )
    table.extend(["\\hline", "\\end{tabular}", ""])
    (results_dir / "accuracy_table.tex").write_text("\n".join(table), encoding="utf-8")
    print(f"Validated 30 complete runs and wrote summaries to {results_dir}", flush=True)
    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("../results"))
    args = parser.parse_args()
    summarize(args.results_dir)


if __name__ == "__main__":
    main()
