# Công dụng: Điều phối thí nghiệm tối ưu hồi quy Logistic.
# Hoạt động: Chạy GD/SGD/mini-batch/Momentum, đối chiếu thư viện và xuất kết quả B3.

"""Reproducible B3 experiments on the locked Train/Val split; never reads Test."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
import warnings

import joblib
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression as SklearnLogistic
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS, TARGET, load_split
from src.evaluate import binary_metrics
from src.optim_linear import LogisticRegression, gradient_check, loss_gradient
from src.woe import WoEEncoder

LEARNING_RATES = (0.001, 0.01, 0.1, 1.0)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_inputs(processed, output, seed):
    """Check identity, ID order, labels and feature schema before fitting anything."""
    lock = json.loads((processed / "split_lock.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((processed / "split_manifest.csv").read_bytes()).hexdigest()
    if lock["seed"] != seed or lock["split_manifest_sha256"] != digest:
        raise ValueError("Seed or manifest differs from the locked split.")
    manifest = pd.read_csv(processed / "split_manifest.csv")
    frames, arrays, names = {}, {}, None
    for split in ["train", "val"]:
        frame = load_split(split, processed)
        expected = manifest.loc[manifest.split == split].sort_values("position").ID.to_numpy()
        if not frame.ID.is_unique or not np.array_equal(frame.ID, expected):
            raise ValueError(f"{split}: ID/order differs from manifest.")
        with np.load(processed / f"{split}_baseline.npz", allow_pickle=False) as data:
            if not np.array_equal(data["ids"], expected) or not np.array_equal(data["y"], frame[TARGET]):
                raise ValueError(f"{split}: matrix IDs/labels differ from CSV.")
            if names is not None and not np.array_equal(names, data["feature_names"]):
                raise ValueError("Feature order differs between Train and Val.")
            names = data["feature_names"].copy()
            arrays[split] = data["X"].astype(np.float64)
        frames[split] = frame
    if set(frames["train"].ID) & set(frames["val"].ID):
        raise ValueError("Train/Val customer overlap.")
    preprocessor = joblib.load(output / "artifacts/preprocessor.joblib")
    if not np.array_equal(names, preprocessor.get_feature_names_out()):
        raise ValueError("Preprocessor and matrix feature names differ.")
    for split in frames:
        expected = preprocessor.transform(frames[split][FEATURE_COLUMNS])
        if not np.allclose(arrays[split], expected, rtol=1e-12, atol=1e-12):
            raise ValueError(f"{split}: stored matrix does not match preprocessor.")
    return lock, frames, arrays, names


def curvature(X, l2):
    """Hessian at zero; one-hot redundancy can make the unpenalized matrix singular."""
    augmented = np.column_stack([X, np.ones(len(X))])
    hessian = augmented.T @ augmented / (4 * len(X))
    eig = np.linalg.eigvalsh(hessian)
    penalized = hessian + np.diag(np.r_[np.full(X.shape[1], l2), 0.0])
    regularized = np.linalg.eigvalsh(penalized)
    cutoff = max(float(eig[-1]) * 1e-12, 1e-15)
    return {"features": X.shape[1], "hessian_max_eigenvalue": float(eig[-1]),
            "numerical_rank": int((eig > cutoff).sum()), "parameters": X.shape[1] + 1,
            "rank_relative_tolerance": 1e-12,
            "unregularized_condition": float(eig[-1] / eig[0]) if eig[0] > cutoff else None,
            "regularized_min_eigenvalue": float(regularized[0]),
            "regularized_condition": float(regularized[-1] / regularized[0]) if regularized[0] > 0 else None,
            "gd_sufficient_step_bound": float(1 / regularized[-1])}


def export_experiment(output, experiment_id, model, X_val, val, metadata, *, curve=None):
    folder = output / "experiments" / experiment_id
    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(model, LogisticRegression):
        scores = model.predict_proba(X_val)
        weights, bias = model.coef_, model.intercept_
        if curve is None:
            curve = pd.DataFrame(model.history_)
    else:
        scores = model.predict_proba(X_val)[:, list(model.classes_).index(1)]
        weights, bias = model.coef_[0], model.intercept_[0]
    tags = {"experiment_id": experiment_id, "model": metadata["model"], "split": "val", "seed": metadata["seed"]}
    metrics = {**tags, **binary_metrics(val[TARGET], scores, threshold=0.5)}
    pd.DataFrame([metrics]).to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame({"ID": val.ID, "y": val[TARGET], "pd": scores,
                  "predicted": (scores >= 0.5).astype(int), "threshold": 0.5}).to_csv(folder / "predictions.csv", index=False)
    if curve is not None:
        curve = curve.copy()
        curve.insert(0, "experiment_id", experiment_id)
        curve.to_csv(folder / "learning_curve.csv", index=False)
    np.savez_compressed(folder / "parameters.npz", weights=weights, bias=bias,
                        feature_names=np.asarray(metadata["feature_names"]))
    save_json(folder / "metadata.json", {**metadata, **tags})
    return metrics


def make_figures(output, records, histories):
    fig = Figure(figsize=(15, 8), layout="constrained")
    axes = fig.subplots(2, 3)
    for column, feature_set in enumerate(["standardized", "unscaled", "woe"]):
        for row, algorithm in enumerate(["gd", "momentum"]):
            ax = axes[row, column]
            for record in records:
                if record["kind"] != "sweep" or record["feature_set"] != feature_set or record["algorithm"] != algorithm:
                    continue
                curve = histories[record["experiment_id"]]
                ax.plot(curve.updates, curve.train_objective, label=f"lr={record['learning_rate']:g}")
            ax.set(title=f"{feature_set} / {algorithm}", xlabel="Updates", ylabel="Train BCE + L2", yscale="log")
            ax.legend(fontsize=8)
    fig.savefig(output / "figures/b3_learning_rates.png", dpi=150)
    fig = Figure(figsize=(12, 5), layout="constrained")
    for ax, feature_set in zip(fig.subplots(1, 2), ["standardized", "woe"]):
        for algorithm in ["gd", "sgd", "mini_batch", "momentum"]:
            choices = [r for r in records if r["kind"] == "sweep" and r["feature_set"] == feature_set
                       and r["algorithm"] == algorithm]
            chosen = min(choices, key=lambda r: r["log_loss"])
            curve = histories[chosen["experiment_id"]]
            ax.plot(curve.updates, curve.train_loss, label=f"{algorithm}: Train")
            ax.plot(curve.updates, curve.val_loss, linestyle="--", label=f"{algorithm}: Val")
        ax.set(title=f"{feature_set}: best Val BCE per optimizer", xlabel="Updates (log scale)", ylabel="BCE", xscale="symlog")
        ax.legend(fontsize=7)
    fig.savefig(output / "figures/b3_optimizer_curves.png", dpi=150)


def run_logistic(*, processed_dir=ROOT / "data/processed", output_dir=ROOT / "results",
           seed=2033, epochs=300, sgd_epochs=8, mini_batch_epochs=40, l2=0.001):
    if l2 <= 0 or not np.isfinite(l2):
        raise ValueError("The B3 comparison requires positive finite L2; a separate no-L2 control is included.")
    output, processed = Path(output_dir).resolve(), Path(processed_dir).resolve()
    if (processed / "final_test_evaluation.json").exists():
        raise ValueError("Test evaluation was reserved/performed; preserve the frozen study.")
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if seed != config["seed"] or seed != 2026 + config["group"]:
        raise ValueError("B3 seed must match the project group and configuration.")
    for budget in [epochs, sgd_epochs, mini_batch_epochs]:
        if not isinstance(budget, int) or budget <= 0:
            raise ValueError("Epoch budgets must be positive integers.")
    for directory in ["tables", "figures", "artifacts", "experiments"]:
        (output / directory).mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    lock, frames, standardized, standard_names = load_inputs(processed, output, seed)
    y = frames["train"][TARGET].to_numpy()
    y_val = frames["val"][TARGET].to_numpy()
    # Keep exactly the same one-hot columns; change only numeric scaling.
    unscaled = {split: np.column_stack([frames[split][NUMERIC_COLUMNS].to_numpy(dtype=float),
                                       standardized[split][:, len(NUMERIC_COLUMNS):]]) for split in frames}
    encoder = WoEEncoder(categorical_columns=CATEGORICAL_COLUMNS)
    woe = {"train": encoder.fit_transform(frames["train"][FEATURE_COLUMNS], y),
           "val": encoder.transform(frames["val"][FEATURE_COLUMNS])}
    encoder.table_.to_csv(output / "tables/b3_woe_bins.csv", index=False)
    joblib.dump(encoder, output / "artifacts/b3_woe_encoder.joblib")
    representations = {"standardized": standardized, "unscaled": unscaled, "woe": woe}
    feature_names = {"standardized": standard_names.tolist(), "unscaled": standard_names.tolist(),
                     "woe": [f"woe__{name}" for name in FEATURE_COLUMNS]}
    for split in frames:
        np.savez_compressed(output / f"artifacts/b3_{split}_woe.npz", X=woe[split], y=frames[split][TARGET],
                            ids=frames[split].ID, feature_names=np.asarray(feature_names["woe"]))
    rng = np.random.default_rng(seed)
    checks = []
    for feature_set in ["standardized", "woe"]:
        X_small = representations[feature_set]["train"][:20]
        weights, bias = rng.normal(0, 0.1, X_small.shape[1]), 0.17
        for penalty in [0.0, l2]:
            checks.append({"feature_set": feature_set, "l2": penalty,
                           **gradient_check(X_small, y[:20], weights, bias, penalty)})
    pd.DataFrame(checks).to_csv(output / "tables/b3_gradient_checks.csv", index=False)
    if not all(item["passed"] for item in checks):
        raise RuntimeError("Gradient verification failed; experiments were not started.")
    environment = {"python": platform.python_version(), "packages": {
        name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scikit-learn", "threadpoolctl"]},
        "blas_threads": 1}
    source_files = ["run_logistic.py", "run_all.py", "src/optim_linear.py", "src/woe.py", "src/logistic_experiments.py",
                    "src/evaluate.py", "src/data_prep.py"]
    provenance = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in source_files}
    common = {**lock, "environment": environment, "code_sha256": provenance,
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "test_used_for_training_or_evaluation": False,
              "objective": "mean BCE + l2 * sum(weights**2) / 2; intercept unpenalized",
              "threshold_policy": "fixed 0.5 for B3; R3 threshold optimization is separate",
              "woe_scope": "Train quantile/category bins, smoothing=0.5; not final monotone R1 bins"}
    records, histories, reference_rows, curvature_rows = [], {}, [], []
    reference_objectives = {}

    def train_one(feature_set, algorithm, lr, budget, *, penalty=l2, kind="sweep", tol=0.0):
        data = representations[feature_set]
        experiment_id = f"B3_{feature_set}_{algorithm}_lr{lr:g}_l2{penalty:g}_e{budget}_{kind}_seed{seed}"
        print(f"B3: {experiment_id}", flush=True)
        model = LogisticRegression(optimizer=algorithm, learning_rate=lr, l2=penalty,
                                   max_epochs=budget, seed=seed, tol=tol).fit(
                                       data["train"], y, X_val=data["val"], y_val=y_val)
        meta = {**common, "model": "logistic_numpy", "algorithm": algorithm,
                "feature_set": feature_set, "feature_names": feature_names[feature_set],
                "kind": kind, "status": model.status_, "runtime_seconds": model.runtime_seconds_,
                "hyperparameters": {"learning_rate": lr, "l2": penalty, "max_epochs": budget,
                                    "batch_size": 256, "momentum": 0.9 if algorithm == "momentum" else 0,
                                    "initialization": "zero weights and intercept", "tol": tol,
                                    "shuffle": algorithm in {"sgd", "mini_batch"}}}
        metrics = export_experiment(output, experiment_id, model, data["val"], frames["val"], meta)
        last = model.history_[-1]
        records.append({**metrics, "feature_set": feature_set, "algorithm": algorithm, "kind": kind,
                        "learning_rate": lr, "l2": penalty, "epoch_budget": budget,
                        "epochs_completed": model.n_iter_, "updates": model.n_updates_,
                        "samples_seen": model.samples_seen_, "status": model.status_,
                        "train_objective": last["train_objective"], "gradient_norm": last["gradient_norm"],
                        "runtime_seconds": model.runtime_seconds_,
                        "loss_increased_from_initial": last["train_objective"] > model.history_[0]["train_objective"]})
        histories[experiment_id] = pd.DataFrame(model.history_)
        return model, metrics

    with threadpool_limits(limits=1):
        for feature_set, data in representations.items():
            curvature_rows.append({"feature_set": feature_set, "l2": l2, **curvature(data["train"], l2)})
            algorithms = ["gd", "momentum"] if feature_set == "unscaled" else ["gd", "sgd", "mini_batch", "momentum"]
            for algorithm in algorithms:
                budget = sgd_epochs if algorithm == "sgd" else mini_batch_epochs if algorithm == "mini_batch" else epochs
                for lr in LEARNING_RATES:
                    train_one(feature_set, algorithm, lr, budget)
        # No-L2 controls separate scaling effects from the changed regularization geometry.
        for feature_set in representations:
            train_one(feature_set, "gd", 0.1, epochs, penalty=0.0, kind="no_l2_control")
        for feature_set in ["standardized", "woe"]:
            data = representations[feature_set]
            own, own_metrics = train_one(feature_set, "momentum", 0.1, max(5000, epochs), kind="reference_alignment", tol=1e-8)
            # sklearn minimizes mean BCE + ||w||² / (2*C*n), so C=1/(n*l2).
            inverse_strength = 1 / (len(y) * l2)
            reference = SklearnLogistic(C=inverse_strength, solver="lbfgs", l1_ratio=0,
                                       tol=1e-11, max_iter=10000, random_state=seed)
            ref_started = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                reference.fit(data["train"], y)
            convergence_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
            ref_id = f"B3_{feature_set}_sklearn_l2{l2:g}_seed{seed}"
            ref_meta = {**common, "model": "logistic_sklearn", "algorithm": "lbfgs_reference",
                        "feature_set": feature_set, "feature_names": feature_names[feature_set],
                        "hyperparameters": {"C": inverse_strength, "l2_equivalent": l2, "solver": "lbfgs",
                                            "tol": 1e-11, "max_iter": 10000},
                        "runtime_seconds": time.perf_counter() - ref_started,
                        "iterations": int(reference.n_iter_[0]), "convergence_warnings": convergence_warnings}
            ref_metrics = export_experiment(output, ref_id, reference, data["val"], frames["val"], ref_meta)
            ref_objective = loss_gradient(data["train"], y, reference.coef_[0], reference.intercept_[0], l2)[0]
            reference_objectives[feature_set] = ref_objective
            differences = {f"{metric}_abs_difference": abs(own_metrics[metric] - ref_metrics[metric])
                           for metric in ["roc_auc", "gini", "ks", "log_loss", "brier"]}
            reference_rows.append({"feature_set": feature_set, "numpy_experiment_id": own_metrics["experiment_id"],
                                   "reference_experiment_id": ref_id, "C": inverse_strength, "l2": l2,
                                   "numpy_objective": own.history_[-1]["train_objective"],
                                   "reference_objective": ref_objective,
                                   "objective_gap": own.history_[-1]["train_objective"] - ref_objective,
                                   **differences, "within_0_005": all(v <= 0.005 for v in differences.values()),
                                   "reference_converged": not convergence_warnings})
    summary = pd.DataFrame(records)
    summary.to_csv(output / "tables/b3_experiments.csv", index=False)
    pd.DataFrame(reference_rows).to_csv(output / "tables/b3_sklearn_comparison.csv", index=False)
    pd.DataFrame(curvature_rows).to_csv(output / "tables/b3_curvature.csv", index=False)
    comparisons = []
    for feature_set, optimum in reference_objectives.items():
        target = optimum + 0.001
        for lr in LEARNING_RATES:
            row = {"feature_set": feature_set, "learning_rate": lr, "target_train_objective": target,
                   "criterion": "reference objective + 0.001; full-batch checkpoint after every update"}
            for algorithm in ["gd", "momentum"]:
                selected = next(r for r in records if r["kind"] == "sweep" and r["feature_set"] == feature_set
                                and r["algorithm"] == algorithm and r["learning_rate"] == lr)
                curve = histories[selected["experiment_id"]]
                hit = curve[curve.train_objective <= target]
                row[f"{algorithm}_updates_to_target"] = int(hit.iloc[0].updates) if not hit.empty else None
                row[f"{algorithm}_reached_target"] = not hit.empty
                row[f"{algorithm}_update_budget"] = epochs
            comparisons.append(row)
    pd.DataFrame(comparisons).to_csv(output / "tables/b3_momentum_updates.csv", index=False)
    make_figures(output, records, histories)
    candidates = summary[(summary.feature_set != "unscaled") & ~summary.loss_increased_from_initial
                         & summary.status.isin(["max_epochs", "converged"])]
    selected = candidates.sort_values(["log_loss", "experiment_id"]).iloc[0]
    result = {**common, "stage": "B3_train_val", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
              "runtime_seconds": time.perf_counter() - started, "numpy_experiments": len(records),
              "reference_experiments": len(reference_rows), "gradient_checks_passed": all(r["passed"] for r in checks),
              "reference_comparisons_passed": all(r["within_0_005"] and r["reference_converged"] for r in reference_rows),
              "selection_rule": "minimum Val BCE among finite standardized/WoE NumPy runs with improved Train objective",
              "selected_experiment_id": selected.experiment_id,
              "selected_val_roc_auc": float(selected.roc_auc), "selected_val_log_loss": float(selected.log_loss),
              "selected_val_brier": float(selected.brier),
              "budgets": {"gd_momentum_epochs": epochs, "sgd_epochs": sgd_epochs, "mini_batch_epochs": mini_batch_epochs},
              "limitations": ["Val used for configuration selection; no final Test evaluation",
                              "SGD/mini-batch have different epoch budgets; compare updates, samples_seen and runtime",
                              "WoE bins are a B3 baseline, not final monotone R1 bins or engineered B6 features",
                              "Independent cross-review and reproduction on another machine remain outstanding"]}
    save_json(output / "b3_run_metadata.json", result)
    trace_path = output / "tables/artifact_trace.csv"
    if trace_path.exists():
        trace = pd.read_csv(trace_path)
        trace = trace[~trace.producer.eq("src/logistic_experiments.py:run_logistic")]
        artifacts = [f"tables/{name}" for name in ["b3_experiments.csv", "b3_gradient_checks.csv", "b3_sklearn_comparison.csv",
                     "b3_curvature.csv", "b3_momentum_updates.csv", "b3_woe_bins.csv"]]
        artifacts += ["figures/b3_learning_rates.png", "figures/b3_optimizer_curves.png", "b3_run_metadata.json",
                      "artifacts/b3_woe_encoder.joblib", "artifacts/b3_train_woe.npz", "artifacts/b3_val_woe.npz"]
        artifacts += [f"experiments/{r['experiment_id']}/{name}" for r in records for name in
                      ["metadata.json", "metrics.csv", "predictions.csv", "learning_curve.csv", "parameters.npz"]]
        artifacts += [f"experiments/{r['reference_experiment_id']}/{name}" for r in reference_rows for name in
                      ["metadata.json", "metrics.csv", "predictions.csv", "parameters.npz"]]
        extra = pd.DataFrame([{"artifact": a, "requirement": "B3", "split": "train/val", "producer": "src/logistic_experiments.py:run_logistic",
                               "seed": seed, "source_sha256": lock["source_sha256"], "config": "b3_run_metadata.json"} for a in artifacts])
        pd.concat([trace, extra], ignore_index=True).to_csv(trace_path, index=False)
    print(json.dumps({k: result[k] for k in ["numpy_experiments", "gradient_checks_passed", "reference_comparisons_passed",
                                           "selected_experiment_id", "selected_val_roc_auc", "selected_val_log_loss", "runtime_seconds"]}, indent=2), flush=True)
    if not result["reference_comparisons_passed"]:
        raise RuntimeError("B3 reference verification failed; inspect b3_sklearn_comparison.csv.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=2033)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--sgd-epochs", type=int, default=8)
    parser.add_argument("--mini-batch-epochs", type=int, default=40)
    parser.add_argument("--l2", type=float, default=0.001)
    args = parser.parse_args(argv)
    run_logistic(**vars(args))


if __name__ == "__main__":
    main()
