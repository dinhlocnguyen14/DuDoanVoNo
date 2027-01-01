# Công dụng: Đánh giá Test một lần bằng mô hình/ngưỡng đã khóa.
# Hoạt động: Kiểm tra hash và bộ chia, tạo dấu đánh giá rồi xuất kết quả; không fit lại.

"""One final Test evaluation of a reviewed frozen bundle; never trains or tunes."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.logistic_experiments import save_json
from src.data_prep import load_split
from src.credit_risk_experiments import evaluate_bundle, write_report

ROOT = Path(__file__).resolve().parents[1]


def _matches_code_digest(raw_bytes, digest, lf_digest=None):
    if hashlib.sha256(raw_bytes).hexdigest() == digest:
        return True
    lf_bytes = raw_bytes.replace(b"\r\n", b"\n")
    if lf_digest is not None and hashlib.sha256(lf_bytes).hexdigest() == lf_digest:
        return True
    if hashlib.sha256(lf_bytes).hexdigest() == digest:
        return True
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
    return hashlib.sha256(crlf_bytes).hexdigest() == digest


def verify_frozen(processed, results):
    """Validate provenance before opening Test or reserving the evaluation."""
    processed, results = Path(processed), Path(results)
    freeze = json.loads((results / "credit_risk_freeze.json").read_text(encoding="utf-8"))
    lock = json.loads((processed / "split_lock.json").read_text(encoding="utf-8"))
    if any(freeze[k] != v for k, v in lock.items()):
        raise ValueError("Frozen model and current split lock differ.")
    if hashlib.sha256((processed / "split_manifest.csv").read_bytes()).hexdigest() != lock["split_manifest_sha256"]:
        raise ValueError("Split manifest changed.")
    path = results / "artifacts/credit_risk_bundle.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != freeze["bundle_sha256"]:
        raise ValueError("Frozen bundle changed; do not evaluate Test.")
    lf_map = freeze.get("code_lf_sha256") or {}
    for name, digest in freeze["code_sha256"].items():
        norm_name = name.replace("\\", "/")
        code_path = ROOT.joinpath(*norm_name.split("/"))
        raw_bytes = code_path.read_bytes()
        lf_digest = lf_map.get(norm_name) or lf_map.get(name)
        if not _matches_code_digest(raw_bytes, digest, lf_digest):
            raise ValueError(f"Code changed since freeze: {norm_name}")
    bundle = joblib.load(path)
    if bundle["lock"] != lock or bundle["thresholds"] != freeze["thresholds"] or list(bundle["models"]) != freeze["models"]:
        raise ValueError("Frozen model contents disagree with manifest.")
    return freeze, bundle


def run_final(*, processed_dir=ROOT / "data/processed", results_dir=ROOT / "results", confirm_frozen=False):
    if not confirm_frozen:
        raise ValueError("Review the frozen models first; use --confirm-frozen to evaluate Test once.")
    processed, results = Path(processed_dir).resolve(), Path(results_dir).resolve()
    freeze, bundle = verify_frozen(processed, results)
    # Exclusive, split-scoped marker prevents concurrent/repeated Test evaluation,
    # even if a different output directory is chosen later.
    marker = processed / "final_test_evaluation.json"
    state = dict(status="started", bundle_sha256=freeze["bundle_sha256"],
                 started_at_utc=datetime.now(timezone.utc).isoformat())
    with marker.open("x", encoding="utf-8") as stream:
        json.dump(state, stream, indent=2)
    try:
        test = load_split("test", processed, allow_test=True)
        manifest = pd.read_csv(processed / "split_manifest.csv")
        ids = manifest.loc[manifest.split == "test"].sort_values("position").ID.to_numpy()
        if not test.ID.is_unique or not np.array_equal(test.ID, ids):
            raise ValueError("Test IDs/order differ from locked split.")
        output = results / "final"
        with threadpool_limits(limits=1):
            tables = evaluate_bundle(bundle, test, output, split="test")
            write_report(tables, output, "test")
        state.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                     report=str(output / "credit_risk_report_test.html"), thresholds=freeze["thresholds"],
                     test_used_for_fitting_or_tuning=False)
    except Exception as exc:
        state.update(status="failed_after_reservation", error=str(exc))
        save_json(marker, state)
        raise
    save_json(marker, state)
    save_json(output / "final_evaluation_metadata.json", state)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--confirm-frozen", action="store_true")
    print(json.dumps(run_final(**vars(parser.parse_args(argv))), indent=2))
