# Công dụng: Chạy toàn bộ quy trình dữ liệu và thực nghiệm.
# Hoạt động: Tạo bộ chia, rồi gọi các runner; --full-experiments chạy đủ các khối.

"""Prepare data/EDA; --full-experiments runs integrated credit-risk experiments on Train/Val."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd

from data.download_data import download_data
from src.data_prep import (CATEGORICAL_COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS, TARGET,
                           clean_features, data_dictionary, make_preprocessor, read_data,
                           split_data, split_summary)
from src.eda import generate_eda
from src.evaluate import binary_metrics

ROOT = Path(__file__).resolve().parent


def save_json(path, content):
    Path(path).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Must equal 2026 + configured group (2033).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--include-b3", action="store_true", help="Also run NumPy Logistic B3 on Train/Val.")
    parser.add_argument("--include-b4", action="store_true", help="Run PLA/Pocket B4 on Train/Val.")
    parser.add_argument("--include-b5", action="store_true", help="Run MLP B5/B6.5 on Train/Val.")
    parser.add_argument("--full-experiments", action="store_true", help="Run Logistic, MLP, PLA/Pocket and integrated credit-risk evaluation on Val.")
    args = parser.parse_args(argv)
    if (args.processed_dir / "final_test_evaluation.json").exists():
        parser.error("Final Test evaluation was reserved/performed; preserve the frozen study.")
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    seed = config["seed"] if args.seed is None else args.seed
    if seed != 2026 + config["group"] or seed != config["seed"]:
        parser.error("Seed must match group 07: 2026 + 7 = 2033. Change config deliberately for another group.")
    if [config[k] for k in ["train_fraction", "val_fraction", "test_fraction"]] != [0.6, 0.2, 0.2]:
        parser.error("This assignment requires the fixed 60/20/20 split.")

    print(f"Group {config['group']:02d}; SEED={seed}; stage=data + EDA + validation baseline", flush=True)
    raw_path, source = download_data()
    started = time.perf_counter()  # assignment excludes the download time
    raw = read_data(raw_path)
    raw_splits = split_data(raw, seed)
    splits = {name: clean_features(frame) for name, frame in raw_splits.items()}
    output, processed = args.output_dir.resolve(), args.processed_dir.resolve()
    for directory in [output / "tables", output / "figures", output / "artifacts", processed]:
        directory.mkdir(parents=True, exist_ok=True)

    manifest = pd.concat([
        pd.DataFrame({"split": name, "position": np.arange(len(frame)), "ID": frame.ID.to_numpy()})
        for name, frame in splits.items()
    ], ignore_index=True)
    manifest_bytes = manifest.to_csv(index=False, lineterminator="\n").encode("utf-8")
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    identity = {"seed": seed, "group": config["group"], "source_sha256": source["sha256"],
                "split_manifest_sha256": manifest_hash}
    lock_path = processed / "split_lock.json"
    if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Existing split lock differs. Use a new processed directory; do not silently change the shared split.")
    save_json(lock_path, identity)
    (processed / "split_manifest.csv").write_bytes(manifest_bytes)
    for name, frame in splits.items():
        frame.to_csv(processed / f"{name}.csv", index=False, encoding="utf-8")
    summary = split_summary(splits)
    summary.to_csv(output / "tables" / "split_summary.csv", index=False)
    data_dictionary().to_csv(output / "tables" / "data_dictionary.csv", index=False, encoding="utf-8-sig")
    save_json(output / "source_metadata.json", source)

    preprocessor = make_preprocessor()
    train = splits["train"]
    X_train = preprocessor.fit_transform(train[FEATURE_COLUMNS])
    X_val = preprocessor.transform(splits["val"][FEATURE_COLUMNS])
    names = preprocessor.get_feature_names_out().tolist()
    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError("Non-finite values after preprocessing.")
    for name, matrix in [("train", X_train), ("val", X_val)]:
        np.savez_compressed(processed / f"{name}_baseline.npz", X=matrix,
                            y=splits[name][TARGET].to_numpy(), ids=splits[name].ID.to_numpy(),
                            feature_names=np.asarray(names))
    joblib.dump(preprocessor, output / "artifacts" / "preprocessor.joblib")
    schema = {
        **identity, "target": TARGET, "id_column": "ID", "raw_feature_columns": FEATURE_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS, "categorical_columns": CATEGORICAL_COLUMNS,
        "baseline_feature_names": names, "baseline_dimension": len(names),
        "preprocessor_fit_split": "train", "test_transformed": False,
        "policies": {"EDUCATION": "0/5/6 -> 0 undocumented; 4 retained",
                     "MARRIAGE": "0 retained as undocumented category",
                     "PAY": "-2/0 retained without semantic claims; one-hot baseline",
                     "outliers": "preserved; train-only diagnostics, no clipping",
                     "unknown_category": "OneHotEncoder(handle_unknown='ignore'); record occurrences"},
    }
    save_json(processed / "schema.json", schema)
    unknowns = []
    for column in CATEGORICAL_COLUMNS:
        unseen = ~splits["val"][column].isin(train[column].unique())
        unknowns.append({"variable": column, "val_unseen_count": int(unseen.sum()),
                         "val_unseen_codes": ",".join(map(str, sorted(splits["val"].loc[unseen, column].unique())))})
    pd.DataFrame(unknowns).to_csv(output / "tables" / "val_unknown_categories.csv", index=False)

    trace = generate_eda(raw_splits["train"], output)
    train_prevalence = float(train[TARGET].mean())
    scores = np.full(len(splits["val"]), train_prevalence)
    baseline = binary_metrics(splits["val"][TARGET], scores, threshold=0.5)
    baseline.update({"model": "constant_train_prevalence", "split": "val", "seed": seed,
                     "pd_from_train": train_prevalence, "note": "Constant reference only; trained models are stored separately in experiments/."})
    pd.DataFrame([baseline]).to_csv(output / "tables" / "baseline_val_metrics.csv", index=False)
    pd.DataFrame({"ID": splits["val"].ID, "y": splits["val"][TARGET], "pd": scores}).to_csv(
        output / "tables" / "baseline_val_predictions.csv", index=False)
    for artifact, requirement, split, producer in [
        ("tables/split_summary.csv", "B1.4", "split bookkeeping only", "src/data_prep.py:split_summary"),
        ("tables/data_dictionary.csv", "B1.2", "schema", "src/data_prep.py:data_dictionary"),
        ("tables/val_unknown_categories.csv", "B1.4", "val", "run_all.py:main"),
        ("tables/baseline_val_metrics.csv", "B9 baseline (development only)", "val", "src/evaluate.py:binary_metrics"),
        ("tables/baseline_val_predictions.csv", "B9 baseline (development only)", "val", "run_all.py:main"),
    ]:
        trace.append({"artifact": artifact, "requirement": requirement, "split": split, "producer": producer})
    trace_frame = pd.DataFrame(trace)
    trace_frame["seed"] = seed
    trace_frame["source_sha256"] = source["sha256"]
    trace_frame["config"] = "config.json"
    trace_frame.to_csv(output / "tables" / "artifact_trace.csv", index=False)
    elapsed = time.perf_counter() - started
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "xlrd", "joblib"]
    code_paths = [ROOT / "run_all.py", ROOT / "config.json", ROOT / "requirements.txt",
                  ROOT / "requirements-lock.txt"]
    code_paths += sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "data").glob("*.py"))
    save_json(output / "run_metadata.json", {
        **identity, "stage": config["stage"], "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds_excluding_download": elapsed, "python": platform.python_version(),
        "platform": platform.platform(), "packages": {p: importlib.metadata.version(p) for p in packages},
        "code_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},
        "output_dir": str(output), "processed_dir": str(processed),
        "test_used_for_training_or_evaluation": False, "remaining": ["B3/B4/B5", "B6/B7", "R1-R4", "final Test evaluation", "final report"],
    })
    print(summary.to_string(index=False))
    print(f"Baseline arrays: train={X_train.shape}, val={X_val.shape}; Test reserved.")
    print(f"Validation constant baseline: AUC={baseline['roc_auc']:.4f}, Brier={baseline['brier']:.6f}")
    print(f"Completed in {elapsed:.2f}s excluding download. Outputs: {output}")
    if args.include_b3 or args.full_experiments:
        from src.logistic_experiments import run_logistic
        b3 = run_logistic(processed_dir=processed, output_dir=output, seed=seed)
        metadata_path = output / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata.update({"stage": "data_eda_logistic", "b3_summary": "b3_run_metadata.json",
                         "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                         "runtime_seconds_excluding_download": time.perf_counter() - started,
                         "remaining": ["B4/B5", "B6/B7", "R1-R4", "final Test evaluation", "final report"],
                         "b3_verification_passed": b3["gradient_checks_passed"] and b3["reference_comparisons_passed"]})
        save_json(metadata_path, metadata)

    stages = []
    if args.include_b5 or args.full_experiments:
        from src.mlp_experiments import run_mlp
        run_mlp(processed_dir=processed, output_dir=output, seed=seed)
        stages.append("B5/B6.5")
    if args.include_b4 or args.full_experiments:
        from src.perceptron_experiments import run_perceptron
        run_perceptron(processed_dir=processed, output_dir=output, seed=seed)
        stages.append("B4")
    if args.full_experiments:
        from src.credit_risk_experiments import run_credit_risk
        run_credit_risk(processed_dir=processed, output_dir=output, seed=seed)
        stages.append("credit_risk")
    if stages:
        metadata_path = output / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata.update(stage="credit_risk_train_val" if args.full_experiments else "integrated_train_val",
                        additional_stages=stages,
                        completed_at_utc=datetime.now(timezone.utc).isoformat(),
                        runtime_seconds_excluding_download=time.perf_counter()-started)
        if args.full_experiments:
            metadata["remaining"] = ["Group review and final Test evaluation", "Academic report, signed appendices and slides", "Independent reproduction"]
        save_json(metadata_path, metadata)


if __name__ == "__main__":
    main()
