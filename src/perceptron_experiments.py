# Công dụng: Điều phối thí nghiệm và so sánh PLA/Pocket.
# Hoạt động: Chạy nhiều seed/thứ tự/thang đo, kiểm tra khả tách và xuất bảng/hình.

"""PLA/Pocket experiments on the locked Train/Val split (B4); never reads Test."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import joblib
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.logistic_experiments import load_inputs, save_json
from src.data_prep import NUMERIC_COLUMNS, TARGET
from src.evaluate import binary_metrics
from src.features import NumpyPCA
from src.perceptron import Perceptron, linear_separability

ROOT = Path(__file__).resolve().parents[1]


def export_experiment(output, experiment_id, model, X_val, val, metadata):
    folder = output / "experiments" / experiment_id
    folder.mkdir(parents=True, exist_ok=True)
    scores = model.decision_function(X_val)
    tags = {"experiment_id": experiment_id, "model": metadata["model"],
            "split": "val", "seed": metadata["seed"]}
    metrics = {**tags, **binary_metrics(val[TARGET], scores, threshold=0, probabilities=False)}
    pd.DataFrame([metrics]).to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame({"ID": val.ID, "y": val[TARGET], "decision": scores,
                  "predicted": (scores >= 0).astype(int), "threshold": 0.0}).to_csv(
                      folder / "predictions.csv", index=False)
    curve = pd.DataFrame(model.history_)
    curve.insert(0, "experiment_id", experiment_id)
    curve.to_csv(folder / "learning_curve.csv", index=False)
    np.savez_compressed(folder / "parameters.npz", weights=model.coef_, bias=model.intercept_,
                        last_weights=model.last_coef_, last_bias=model.last_intercept_,
                        feature_names=np.asarray(metadata["feature_names"]))
    save_json(folder / "metadata.json", {**metadata, **tags,
                                         "update_digest": model.update_digest_})
    return metrics, curve


def _error_figures(output, records, histories):
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 2)
    for row, representation in enumerate(["standardized", "unscaled"]):
        for column, algorithm in enumerate(["pla", "pocket"]):
            ax = axes[row, column]
            for record in records:
                if record["feature_set"] != representation or record["algorithm"] != algorithm:
                    continue
                curve = histories[record["experiment_id"]]
                ax.plot(curve.epoch, curve.train_errors,
                        label=f"{record['order']} / {record['training_seed']}", alpha=0.8)
            ax.set(title=f"{representation} / {algorithm}", xlabel="Epoch",
                   ylabel="Full Train errors (y*g <= 0)")
            ax.legend(fontsize=7)
    fig.savefig(output / "figures/b4_train_errors.png", dpi=150)


def _decision_figure(output, models, train_2d, labels, seed):
    # A separate pair of 2D models is trained on ALL Train rows, not a slice of
    # the 87D boundary. Only the displayed points are subsampled for readability.
    low = np.quantile(train_2d, 0.01, axis=0)
    high = np.quantile(train_2d, 0.99, axis=0)
    pad = np.maximum((high - low) * 0.1, 0.1)
    gx, gy = np.meshgrid(np.linspace(low[0] - pad[0], high[0] + pad[0], 180),
                         np.linspace(low[1] - pad[1], high[1] + pad[1], 180))
    mesh = np.column_stack([gx.ravel(), gy.ravel()])
    rng = np.random.default_rng(seed)
    shown = np.concatenate([rng.choice(np.flatnonzero(labels == label),
                                       min(500, int(np.sum(labels == label))), replace=False)
                            for label in [-1, 1]])
    fig = Figure(figsize=(6 * len(models), 5), layout="constrained")
    for ax, (algorithm, model) in zip(fig.subplots(1, len(models)), models.items()):
        decisions = (model.decision_function(mesh) if isinstance(model, Perceptron)
                     else model.predict_proba(mesh) - .5).reshape(gx.shape)
        ax.contourf(gx, gy, (decisions >= 0).astype(int), levels=[-0.5, 0.5, 1.5],
                    colors=["#c7e5f0", "#f6c6c6"], alpha=0.65)
        if decisions.min() < 0 < decisions.max():
            ax.contour(gx, gy, decisions, levels=[0], colors="black", linewidths=1)
        ax.scatter(train_2d[shown, 0], train_2d[shown, 1], c=labels[shown],
                   cmap="coolwarm", s=5, alpha=0.35, vmin=-1, vmax=1)
        ax.set(title=f"{algorithm}: model fitted on Train PCA(2)", xlabel="PC1", ylabel="PC2",
               xlim=(low[0] - pad[0], high[0] + pad[0]), ylim=(low[1] - pad[1], high[1] + pad[1]))
    fig.savefig(output / "figures/b4_decision_regions.png", dpi=150)


def _comparison_table(output, summary, lock):
    rows = []
    # Validate reference identities and recompute metrics from saved predictions.
    # Using the base training seed avoids selecting the luckiest random seed.
    base_seed = lock["seed"]
    for algorithm in ["pla", "pocket"]:
        candidates = summary[(summary.algorithm == algorithm) & (summary.feature_set == "standardized")
                             & (summary.training_seed == base_seed)]
        best = candidates.sort_values(["roc_auc", "experiment_id"], ascending=[False, True]).iloc[0]
        rows.append({"model": algorithm, "experiment_id": best.experiment_id,
                     "feature_set": "standardized", "roc_auc": best.roc_auc,
                     "gini": best.gini, "ks": best.ks, "log_loss": None, "brier": None,
                     "cost_total": best.cost_total, "threshold": 0.0,
                     "selection": "best Val AUC order at base seed; final Train checkpoint"})
    references = output / "tables/b3_experiments.csv"
    if references.exists():
        refs = pd.read_csv(references)
        refs = refs[(refs.feature_set == "standardized") & refs.status.isin(["max_epochs", "converged"])]
        if not refs.empty:
            row = refs.sort_values(["log_loss", "experiment_id"]).iloc[0]
            folder = output / "experiments" / row.experiment_id
            meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            if any(meta[k] != lock[k] for k in ["source_sha256", "split_manifest_sha256", "seed"]):
                raise ValueError("Logistic reference uses a different split/seed.")
            p = pd.read_csv(folder / "predictions.csv")
            # Compare against B4's already verified Val prediction IDs and labels.
            anchor = pd.read_csv(output / "experiments" / rows[0]["experiment_id"] / "predictions.csv")
            if not np.array_equal(p[["ID", "y"]].to_numpy(), anchor[["ID", "y"]].to_numpy()):
                raise ValueError("Logistic reference IDs/labels do not match B4 Val.")
            metrics = binary_metrics(p.y, p.pd, threshold=float(row.threshold))
            rows.append({"model": "logistic_numpy", "experiment_id": row.experiment_id,
                         "feature_set": "standardized", **metrics,
                         "selection": "saved B3 standardized candidate with minimum Val log-loss"})
    mlp_folder = output / "experiments/b5_mlp_best_numpy"
    if (mlp_folder / "predictions.csv").exists():
        meta = json.loads((mlp_folder / "metadata.json").read_text(encoding="utf-8"))
        if any(meta[k] != lock[k] for k in ["source_sha256", "split_manifest_sha256", "seed"]):
            raise ValueError("MLP reference uses a different split/seed.")
        p = pd.read_csv(mlp_folder / "predictions.csv")
        anchor = pd.read_csv(output / "experiments" / rows[0]["experiment_id"] / "predictions.csv")
        if not np.array_equal(p[["ID", "y"]].to_numpy(), anchor[["ID", "y"]].to_numpy()):
            raise ValueError("MLP reference IDs/labels do not match B4 Val.")
        rows.append({"model": "mlp_numpy", "experiment_id": "b5_mlp_best_numpy",
                     "feature_set": "standardized", **binary_metrics(p.y, p.pd),
                     "selection": "B5 model selected on Val; identical locked baseline features"})
    return pd.DataFrame(rows)


def run_perceptron(*, processed_dir=ROOT / "data/processed", output_dir=ROOT / "results",
           input_dir=None, seed=2033, epochs=100, pocket_check="epoch", lp_seconds=30.0):
    """Five fixed-split training seeds + fixed-order controls, with both scalings.

    seed in metadata always identifies the locked split. training_seed is stored
    separately and controls only row permutations. Pocket selection is Train-only.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer.")
    if pocket_check not in {"epoch", "update"}:
        raise ValueError("pocket_check must be epoch or update.")
    if not np.isfinite(lp_seconds) or lp_seconds <= 0:
        raise ValueError("lp_seconds must be positive and finite.")
    output, processed = Path(output_dir).resolve(), Path(processed_dir).resolve()
    if (processed / "final_test_evaluation.json").exists():
        raise ValueError("Test evaluation was reserved/performed; preserve the frozen study.")
    source = output if input_dir is None else Path(input_dir).resolve()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if seed != config["seed"] or seed != 2026 + config["group"]:
        raise ValueError("B4 seed must match the project group and split.")
    for directory in ["tables", "figures", "artifacts", "experiments"]:
        (output / directory).mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    lock, frames, standardized, names = load_inputs(processed, source, seed)
    y = 2 * frames["train"][TARGET].to_numpy() - 1
    y_val = 2 * frames["val"][TARGET].to_numpy() - 1
    unscaled = {split: np.column_stack([frames[split][NUMERIC_COLUMNS].to_numpy(dtype=float),
                                       standardized[split][:, len(NUMERIC_COLUMNS):]]) for split in frames}
    raw_names = [f"unscaled__{c}" for c in NUMERIC_COLUMNS] + names[len(NUMERIC_COLUMNS):].tolist()
    seeds = list(range(seed, seed + 5))
    source_files = ["src/perceptron.py", "src/perceptron_experiments.py", "run_perceptron.py", "run_all.py",
                    "src/logistic_experiments.py", "src/data_prep.py", "src/features.py", "src/evaluate.py"]
    environment = {"python": platform.python_version(), "packages": {
        p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"]},
        "blas_threads": 1}
    common = {**lock, "environment": environment,
              "code_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in source_files},
              "test_used_for_training_or_evaluation": False,
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "label_convention": "fit: -1/+1; exported y/predicted: 0/1; decision >= 0 predicts default",
              "training_error": "count(y * decision <= 0), including zero for both classes",
              "loss_name": "mean perceptron loss max(0, -y*g), not BCE",
              "pocket_selection": f"minimum full-Train margin errors, checked each {pocket_check}; first tie wins"}
    records, histories, models, invariance_rows = [], {}, {}, []

    def train_one(feature_set, matrices, feature_names, algorithm, training_seed, shuffle, kind="main"):
        order = "shuffle" if shuffle else "fixed"
        suffix = f"_{pocket_check}" if algorithm == "pocket" else ""
        experiment_id = f"B4_{feature_set}_{algorithm}{suffix}_{order}_e{epochs}_trainseed{training_seed}_seed{seed}"
        model = Perceptron(algorithm=algorithm, learning_rate=1.0, max_epochs=epochs,
                           shuffle=shuffle, seed=training_seed, pocket_check=pocket_check).fit(
                               matrices["train"], y, X_val=matrices["val"], y_val=y_val)
        metadata = {**common, "model": algorithm, "algorithm": algorithm, "feature_set": feature_set,
                    "feature_names": list(feature_names), "training_seed": training_seed,
                    "hyperparameters": {"learning_rate": 1.0, "max_epochs": epochs, "shuffle": shuffle,
                                        "training_seed": training_seed, "pocket_check": pocket_check,
                                        "initial_weights": "zero", "threshold": 0.0},
                    "status": model.status_, "selected_epoch": model.best_epoch_ if algorithm == "pocket" else model.n_iter_}
        metrics, curve = export_experiment(output, experiment_id, model, matrices["val"], frames["val"], metadata)
        record = {**metrics, "feature_set": feature_set, "algorithm": algorithm, "kind": kind,
                  "order": order, "training_seed": training_seed, "epoch_budget": epochs,
                  "epochs_completed": model.n_iter_, "updates": model.n_updates_,
                  "train_errors": model.train_errors_, "train_error_rate": model.train_errors_ / len(y),
                  "best_epoch": model.best_epoch_, "status": model.status_,
                  "runtime_seconds": model.runtime_seconds_}
        records.append(record)
        histories[experiment_id], models[experiment_id] = curve, model
        print(f"{experiment_id}: Train errors={model.train_errors_}, Val AUC={metrics['roc_auc']:.6f}", flush=True)
        return model

    with threadpool_limits(limits=1):
        separability = linear_separability(standardized["train"], y, time_limit=lp_seconds)
        witness = separability["opposite_label_duplicate_indices"]
        if witness is not None:
            separability["witness_customer_ids"] = frames["train"].iloc[witness].ID.astype(int).tolist()
            separability["witness_labels"] = y[witness].astype(int).tolist()
        save_json(output / "b4_separability.json", {**lock, **separability})
        for feature_set, matrices, feature_names in [("standardized", standardized, names),
                                                      ("unscaled", unscaled, raw_names)]:
            for shuffle, training_seed in [(True, s) for s in seeds] + [(False, seed)]:
                for algorithm in ["pla", "pocket"]:
                    train_one(feature_set, matrices, feature_names, algorithm, training_seed, shuffle)

            # Use powers of two to test the mathematical scaling invariant
            # without injecting decimal representation noise at zero margins.
            # All three eta runs use full Train, identical order and zero init.
            budget = min(epochs, 10)
            for algorithm in ["pla", "pocket"]:
                reference = Perceptron(algorithm=algorithm, max_epochs=budget, seed=seed,
                                       pocket_check=pocket_check).fit(matrices["train"], y)
                for eta in [0.125, 1.0, 8.0]:
                    other = reference if eta == 1 else Perceptron(
                        algorithm=algorithm, learning_rate=eta, max_epochs=budget,
                        seed=seed, pocket_check=pocket_check).fit(matrices["train"], y)
                    weight_gap = float(np.max(np.abs(other.coef_ / eta - reference.coef_)))
                    bias_gap = float(abs(other.intercept_ / eta - reference.intercept_))
                    same_path = other.update_digest_ == reference.update_digest_
                    same_predictions = np.array_equal(other.predict(matrices["val"]), reference.predict(matrices["val"]))
                    invariant = same_path and same_predictions and np.allclose(other.coef_ / eta, reference.coef_, atol=1e-10, rtol=1e-12) and np.isclose(other.intercept_ / eta, reference.intercept_, atol=1e-10, rtol=1e-12)
                    invariance_rows.append({"feature_set": feature_set, "algorithm": algorithm,
                                            "learning_rate": eta, "epochs": budget,
                                            "same_update_sequence": same_path,
                                            "same_val_predictions": same_predictions,
                                            "scaled_weight_max_difference": weight_gap,
                                            "scaled_bias_difference": bias_gap,
                                            "updates": other.n_updates_, "passed": bool(invariant)})

        # A Train-fitted projection shared by the two supplementary 2D models.
        pca = NumpyPCA(n_components=2, standardize=False).fit(standardized["train"])
        joblib.dump(pca, output / "artifacts/b4_pca2.joblib")
        projected = {split: pca.transform(matrix) for split, matrix in standardized.items()}
        plane_models = {algorithm: train_one("pca2", projected, ["PC1", "PC2"], algorithm, seed, True, "decision_plane")
                        for algorithm in ["pla", "pocket"]}
        from src.optim_linear import LogisticRegression
        plane_models["logistic"] = LogisticRegression(optimizer="momentum", learning_rate=.1,
            l2=.001, max_epochs=300, seed=seed).fit(projected["train"], (y+1)/2)
        mlp_path = output / "artifacts/b5_mlp_best_numpy.joblib"
        if mlp_path.exists():
            from src.mlp import NumpyMLP
            ref = joblib.load(mlp_path)
            config = {k: getattr(ref, k) for k in ["hidden_sizes", "activation", "init", "lr", "l2",
                      "batch_size", "epochs", "optimizer", "momentum", "early_stopping", "patience", "seed"]}
            plane_models["mlp"] = NumpyMLP(**config).fit(projected["train"], (y+1)/2,
                                                        X_val=projected["val"], y_val=(y_val+1)/2)
        joblib.dump(plane_models, output / "artifacts/b4_plane_models.joblib")
        _decision_figure(output, plane_models, projected["train"], y, seed)

    summary = pd.DataFrame(records)
    summary.to_csv(output / "tables/b4_experiments.csv", index=False)
    invariance = pd.DataFrame(invariance_rows)
    invariance.to_csv(output / "tables/b4_learning_rate_invariance.csv", index=False)
    repeated = summary[(summary.kind == "main") & (summary.order == "shuffle")]
    aggregate = repeated.groupby(["feature_set", "algorithm", "order"]).agg(
        runs=("training_seed", "size"), roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        gini_mean=("gini", "mean"), gini_std=("gini", "std"), ks_mean=("ks", "mean"), ks_std=("ks", "std"),
        cost_mean=("cost_total", "mean"), cost_std=("cost_total", "std"),
        train_errors_mean=("train_errors", "mean"), train_errors_std=("train_errors", "std"),
        updates_mean=("updates", "mean"), updates_std=("updates", "std")).reset_index()
    aggregate.to_csv(output / "tables/b4_seed_summary.csv", index=False)
    _error_figures(output, records, histories)
    comparison = _comparison_table(output, summary, lock)
    comparison.to_csv(output / "tables/b4_model_comparison.csv", index=False)
    candidates = summary[(summary.kind == "main") & (summary.training_seed == seed)]
    selected = candidates.sort_values(["roc_auc", "experiment_id"], ascending=[False, True]).iloc[0]
    result = {**common, "stage": "B4_train_val", "training_seeds": seeds,
              "seed_policy": "fixed split seed; training seeds = seed + [0,1,2,3,4] affect permutations only",
              "epochs": epochs, "pocket_check": pocket_check, "experiments": len(summary),
              "invariance_checks": len(invariance), "invariance_passed": bool(invariance.passed.all()),
              "separability": separability["conclusion"],
              "selected_experiment_id": selected.experiment_id,
              "selected_val_roc_auc": float(selected.roc_auc),
              "selection_rule": "maximum Val AUC among main models at base training seed; first ID breaks ties",
              "logistic_comparison_available": bool((comparison.model == "logistic_numpy").any()),
              "mlp_comparison_available": bool((comparison.model == "mlp_numpy").any()),
              "decision_plane_models": list(plane_models),
              "completed_at_utc": datetime.now(timezone.utc).isoformat(),
              "runtime_seconds": time.perf_counter() - started,
              "limitations": [
                  "No Test training, tuning or evaluation; no final generalization claim",
                  "Pocket epoch mode keeps the best epoch checkpoint, not the best iterate after every update",
                  "Five-seed SD measures training-order variation on a fixed split, not a population confidence interval",
                  "2D boundaries use separately fitted PCA(2) models and are not slices of the full-dimensional model",
                  "B4.4 requires both MLP comparison and the MLP 2D boundary (see availability fields)",
                  "Independent cross-review and reproduction on another machine remain outstanding"]}
    save_json(output / "b4_run_metadata.json", result)
    trace_path = output / "tables/artifact_trace.csv"
    trace = pd.read_csv(trace_path) if trace_path.exists() else pd.DataFrame(columns=["producer"])
    # Replace earlier B4 trace rows too, including those using former module names.
    old_b4 = trace.producer.eq("src/perceptron_experiments.py:run_perceptron")
    if "requirement" in trace:
        old_b4 |= trace.requirement.eq("B4 PLA/Pocket")
    trace = trace[~old_b4]
    artifacts = ["b4_run_metadata.json", "b4_separability.json", "artifacts/b4_pca2.joblib"]
    artifacts += [f"tables/{n}" for n in ["b4_experiments.csv", "b4_seed_summary.csv", "b4_model_comparison.csv", "b4_learning_rate_invariance.csv"]]
    artifacts += ["figures/b4_train_errors.png", "figures/b4_decision_regions.png"]
    artifacts += [f"experiments/{r['experiment_id']}/{name}" for r in records
                  for name in ["metadata.json", "metrics.csv", "predictions.csv", "parameters.npz", "learning_curve.csv"]]
    extra = pd.DataFrame([{"artifact": a, "requirement": "B4 PLA/Pocket", "split": "train/val",
                           "producer": "src/perceptron_experiments.py:run_perceptron", "seed": seed,
                           "source_sha256": lock["source_sha256"], "config": "b4_run_metadata.json"} for a in artifacts])
    pd.concat([trace, extra], ignore_index=True).to_csv(trace_path, index=False)
    print(json.dumps({k: result[k] for k in ["experiments", "separability", "invariance_passed", "selected_experiment_id", "selected_val_roc_auc", "runtime_seconds"]}, indent=2), flush=True)
    if not result["invariance_passed"]:
        raise RuntimeError("Learning-rate invariance check failed; inspect the exported table.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--input-dir", type=Path, default=None, help="Existing results directory containing preprocessor.joblib.")
    parser.add_argument("--seed", type=int, default=2033)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--pocket-check", choices=["epoch", "update"], default="epoch")
    parser.add_argument("--lp-seconds", type=float, default=30.0)
    run_perceptron(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
