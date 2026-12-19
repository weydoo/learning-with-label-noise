# Assignment 2: reproducible experiments

This folder runs two classifiers on three supplied noisy-label archives: forward loss correction (taught in the unit) and generalized cross entropy (GCE, \(q=0.7\)). It estimates a separate label transition matrix from each run's noisy training subset. The Fashion classifiers use the two assignment-provided matrices; their estimated matrices are checked against those known values. The CIFAR forward classifier uses its per-run estimate. Training and checkpoint selection use only the noisy 80/20 training/validation split. Each final selected classifier is evaluated once on the clean test set.

## Data and setup

The ZIP package contains `algorithm/` and an empty `data/` folder. Copy the supplied `FashionMNIST0.3.npz`, `FashionMNIST0.6.npz`, and `CIFAR.npz` into `data/` after extraction. Keep the filenames unchanged. The source archives are not included in the ZIP.

From inside `algorithm/`:

```sh
python3 -m pip install -r requirements.txt
python3 run_experiments.py --data-dir ../data --results-dir ../rerun_results
```

The exact epoch budgets and training settings are frozen in `protocol.json` before a full run. `training.epochs` applies to both final classifiers; optional `warmup_epochs` sets a separate cross-entropy budget. The script refuses to run while `approved` is `false`. Once approved, it runs seeds 100–109 on each archive, for 30 paired splits and 90 model fits (30 cross-entropy warmups, 30 forward, 30 GCE). Rerun the same command to resume: completed records with matching protocol, source, and data fingerprints are skipped. An interrupted or incomplete record is recomputed. A mismatched complete result requires a new results directory or explicit `--overwrite-mismatched`.

Each split produces `../rerun_results/runs/<dataset>_seed<seed>.json` with source/data hashes, split hashes, seed, training settings and histories, estimated/used matrices, diagnostic values, clean-test accuracy, class recall, confusion matrix, and timing. The run produces `manifest.json`, `summary.json`, `individual_runs.csv`, `accuracy_summary.csv`, `transition_summary.csv`, and `accuracy_table.tex` in `../rerun_results/`. Run `python3 summarize_results.py --results-dir ../rerun_results` to regenerate summaries only after all 30 records are present and valid. It uses sample standard deviations (`ddof=1`) across independent splits and checks the ten splits differ within each archive. If the original measured `../results/` folder is provided, it can be summarized without retraining; the summary command rewrites its derived files. Use a new results folder when rerunning on another machine because its environment fingerprint will differ. A CPU rerun may take substantially longer than an Apple GPU run.

For forward correction, matrix row \(i\) contains \(P(\tilde Y=j\mid Y=i)\) across noisy-label columns \(j\), matching the matrices printed in the assignment instruction and the instructor's 26 October clarification. The lecture's matrix definition is the transpose of this convention. The code computes predicted noisy-class probabilities as `softmax(logits) @ T`.

The 80%/20% split and all three models' initial weights and training order use the same run seed. The cross-entropy warmup's softmax outputs are used as estimates of noisy-label posteriors. The warmup estimates the matrix and does not initialize either final classifier. No class-block order or inferred clean training labels are used. For Fashion, the known matrix error is descriptive only; it does not tune the estimator for that split. The clean test labels never enter model selection or transition estimation.

## Delivered run and checks

The delivered `../results/` contains 30 completed split records and summaries. All 90 fits ran on an Apple M2 Mac with the MPS graphics backend, macOS 15.6.1, Python 3.11.4, NumPy 1.26.3, and PyTorch 2.9.1. Recorded split durations total 1,167.7 seconds (about 19.5 minutes); archive hashing and summary generation add a little wall time. All records' fingerprints match the delivered training and estimator source and dataset hashes. The checks can be repeated from the package root with:

```sh
python3 -m unittest discover -s algorithm/tests -v
python3 algorithm/summarize_results.py --results-dir results
```

The delivered eight focused unit checks passed, and the summarizer verified ten distinct 80/20 splits for each archive, all 30 complete records, and consistency of each clean-test accuracy and class recall with its confusion matrix.
