# Công dụng: Cung cấp dữ liệu và công cụ xuất báo cáo cho giao diện.
# Hoạt động: Đối chiếu ID/chỉ số với Val rồi tạo bảng, CSV, Excel và biểu đồ.

"""Read-only, validated dashboard inputs and in-memory report exports."""

from dataclasses import dataclass
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.evaluate import binary_metrics

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class Experiment:
    metadata: dict
    metrics: dict
    predictions: pd.DataFrame
    learning_curve: pd.DataFrame | None = None

    @property
    def score_column(self):
        return "pd" if "pd" in self.predictions else "decision"


@dataclass
class _ValidationContext:
    config: dict
    lock: dict
    val_ids: np.ndarray
    val_y: np.ndarray


def _build_validation_context(root):
    root = Path(root)
    config = read_json(root / "config.json")
    lock = read_json(root / "data/processed/split_lock.json")
    manifest_path = root / "data/processed/split_manifest.csv"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != lock["split_manifest_sha256"]:
        raise ValueError("Hash split_manifest.csv không khớp bộ chia đã khóa.")
    manifest = pd.read_csv(manifest_path)
    val_ids = manifest.loc[manifest.split == "val"].sort_values("position").ID.to_numpy()
    val = pd.read_csv(root / "data/processed/val.csv", usecols=["ID", "default"]).set_index("ID")
    val_y = val.loc[val_ids, "default"].to_numpy()
    return _ValidationContext(config=config, lock=lock, val_ids=val_ids, val_y=val_y)


def validate_experiment(metadata, metrics, predictions, root=ROOT, *, _context=None):
    """Validate all Val rows against the locked split before displaying results."""
    ctx = _build_validation_context(root) if _context is None else _context
    config, lock, ids, expected_y = ctx.config, ctx.lock, ctx.val_ids, ctx.val_y
    for key in ("source_sha256", "split_manifest_sha256"):
        if metadata.get(key) != lock[key]:
            raise ValueError(f"Metadata: {key} không khớp bộ chia.")
    required = {"experiment_id", "model", "algorithm", "feature_set", "hyperparameters", "environment"}
    if required - metadata.keys():
        raise ValueError(f"Metadata thiếu: {sorted(required - metadata.keys())}")
    if metadata.get("split") != "val" or metadata.get("seed") != config["seed"]:
        raise ValueError("Chỉ nhận kết quả Val với seed chính của dự án.")
    if metrics.get("experiment_id") != metadata["experiment_id"]:
        raise ValueError("experiment_id của metrics không khớp metadata.")
    for key in ("model", "split", "seed"):
        if metrics.get(key) != metadata[key]:
            raise ValueError(f"Metrics: {key} không khớp metadata.")
    scores = [c for c in ("pd", "decision") if c in predictions]
    if len(scores) != 1:
        raise ValueError("Dự đoán cần đúng một cột pd hoặc decision.")
    score = scores[0]
    if list(predictions.columns) != ["ID", "y", score, "predicted", "threshold"]:
        raise ValueError("Sai cột/thứ tự dự đoán: ID,y,pd hoặc decision,predicted,threshold.")
    p = predictions
    if len(p) != 6000 or p.ID.duplicated().any() or not np.array_equal(p.ID, ids):
        raise ValueError("Dự đoán phải đủ 6.000 ID Val đúng thứ tự manifest.")
    if not np.array_equal(p.y, expected_y):
        raise ValueError("Nhãn y không khớp Val.")
    threshold = float(metrics["threshold"])
    if not np.isfinite(threshold) or not (p.threshold == threshold).all():
        raise ValueError("Ngưỡng không hữu hạn hoặc không khớp metrics.")
    if not np.array_equal(p.predicted, (p[score] >= threshold).astype(int)):
        raise ValueError("predicted không khớp score >= threshold.")
    computed = binary_metrics(p.y.to_numpy(), p[score].to_numpy(),
                              threshold=threshold, probabilities=score == "pd")
    counts = {"n", "tp", "fp", "fn", "tn", "cost_total"}
    for key, expected in computed.items():
        if key not in metrics:
            raise ValueError(f"Metrics thiếu {key}.")
        actual = metrics[key]
        valid = pd.isna(actual) if expected is None else (
            actual == expected if key in counts else np.isclose(actual, expected, atol=1e-8, rtol=0))
        if not valid:
            raise ValueError(f"Chỉ số {key} không khớp dự đoán.")
    return Experiment(metadata, computed, p.copy())


def load_experiments(root=ROOT):
    root = Path(root)
    experiments, errors = {}, []
    try:
        ctx = _build_validation_context(root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {}, [f"Split lock/Val: {exc}"]
    try:
        run = read_json(root / "results/run_metadata.json")
        rows = pd.read_csv(root / "results/tables/baseline_val_metrics.csv")
        if len(rows) != 1:
            raise ValueError("Baseline metrics phải có một dòng.")
        metrics = rows.iloc[0].to_dict()
        meta = {**run, "experiment_id": "baseline_constant_val", "model": metrics["model"],
                "split": "val", "algorithm": "constant", "feature_set": "train_prevalence",
                "hyperparameters": {"pd_from_train": metrics["pd_from_train"]},
                "environment": {"python": run["python"], "packages": run["packages"]}}
        metrics["experiment_id"] = meta["experiment_id"]
        p = pd.read_csv(root / "results/tables/baseline_val_predictions.csv")
        p["predicted"] = (p.pd >= metrics["threshold"]).astype(int)
        p["threshold"] = metrics["threshold"]
        experiments[meta["experiment_id"]] = validate_experiment(meta, metrics, p, root, _context=ctx)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"Baseline: {exc}")
    for folder in sorted((root / "results/experiments").glob("*")):
        if not folder.is_dir():
            continue
        try:
            meta = read_json(folder / "metadata.json")
            if meta["experiment_id"] != folder.name or folder.name in experiments:
                raise ValueError("experiment_id phải trùng tên thư mục và không trùng thí nghiệm khác.")
            metrics = pd.read_csv(folder / "metrics.csv")
            if len(metrics) != 1:
                raise ValueError("metrics.csv phải có một dòng cho ngưỡng chính thức.")
            exp = validate_experiment(meta, metrics.iloc[0].to_dict(),
                                      pd.read_csv(folder / "predictions.csv"), root, _context=ctx)
            curve_path = folder / "learning_curve.csv"
            if curve_path.exists():
                curve = pd.read_csv(curve_path)
                needed = ["epoch", "train_loss", "val_loss"]
                if not {"experiment_id", *needed}.issubset(curve.columns):
                    raise ValueError("learning_curve.csv thiếu cột.")
                if curve.empty or not (curve.experiment_id == folder.name).all() or not np.isfinite(curve[needed].to_numpy(dtype=float)).all():
                    raise ValueError("learning_curve.csv không hợp lệ.")
                exp.learning_curve = curve
            experiments[folder.name] = exp
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{folder.name}: {exc}")
    return experiments, errors


def report_tables(experiments, summary):
    metrics, predictions, configs = [], [], []
    for exp in experiments:
        tags = {k: exp.metadata[k] for k in ("experiment_id", "model", "split", "seed")}
        metrics.append({**tags, **exp.metrics})
        predictions.append(exp.predictions.assign(**tags))
        configs.append({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                        for k, v in exp.metadata.items()})
    return {"Metrics": pd.DataFrame(metrics),
            "Predictions": pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(),
            "Config": pd.DataFrame(configs), "DataSummary": summary.copy()}


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")


def excel_bytes(tables):
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


def comparison_png(metrics, metric):
    fig = Figure(figsize=(10, max(3, len(metrics) * 0.6)), layout="constrained")
    ax = fig.subplots()
    ax.barh(metrics.experiment_id, metrics[metric], color="#167d9a")
    ax.set(title=f"{metric} | Validation | official thresholds", xlabel=metric, ylabel="Experiment")
    ax.grid(axis="x", alpha=0.2)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160)
    return buffer.getvalue()
