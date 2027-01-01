# Công dụng: Tổng hợp thẻ điểm, chi phí và công bằng tín dụng.
# Hoạt động: Kết hợp các mô hình trên Train/Val, xuất báo cáo và khóa mô hình/ngưỡng.

"""Integrated credit-risk experiments: scorecard, costs, fairness and validation.

All fitting and threshold selection use Train/Val. The frozen bundle is consumed
by final_evaluation.py without fitting anything on Test.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import joblib
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.logistic_experiments import load_inputs, save_json, export_experiment
from src.mlp_experiments import build_b65_feature_sets
from src.data_prep import TARGET
from src.evaluate import binary_metrics, bootstrap_auc, metrics_by_group, select_threshold_on_val, threshold_curve
from src.hand_calc import select_b7_samples, verify_b7_1_linear
from src.linear_features import LinearFeatureMap, FittedPredictor
from src.mlp import NumpyMLP
from src.optim_linear import LogisticRegression
from src.pd_analysis import evaluate_pd_accuracy, plot_pd_diagnostics, explain_mlp_gradient_input
from src.perceptron import Perceptron
from src.scorecard import Scorecard
from src.progress_report import write_progress_pdf

ROOT = Path(__file__).resolve().parents[1]


class ConstantPredictor:
    probabilities = True

    def __init__(self, prevalence):
        self.prevalence = float(prevalence)

    def scores(self, frame):
        return np.full(len(frame), self.prevalence)


def model_scores(model, frame):
    return model.predict_proba(frame) if isinstance(model, Scorecard) else model.scores(frame)


def paired_auc_difference(y, left, right, seed=2033, n_bootstrap=1000):
    """Paired stratified resamples: CI for AUC(left)-AUC(right), conditional on fit."""
    y, left, right = np.asarray(y), np.asarray(left), np.asarray(right)
    if n_bootstrap < 1000 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Need both classes and at least 1000 resamples.")
    if left.shape != y.shape or right.shape != y.shape or not np.isfinite([left, right]).all():
        raise ValueError("Paired scores must be finite and aligned.")
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in [0, 1]]
    gaps = []
    for _ in range(n_bootstrap):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        gaps.append(roc_auc_score(y[idx], left[idx]) - roc_auc_score(y[idx], right[idx]))
    low, high = np.quantile(gaps, [.025, .975])
    return dict(auc_difference=float(roc_auc_score(y, left)-roc_auc_score(y, right)),
                ci_low=float(low), ci_high=float(high), excludes_zero=bool(low > 0 or high < 0),
                n_bootstrap=n_bootstrap)


def evaluate_bundle(bundle, frame, output, *, split):
    """Pure evaluation with frozen thresholds; no model/transform fitting."""
    output = Path(output)
    for name in ["tables", "figures"]:
        (output / name).mkdir(parents=True, exist_ok=True)
    y = frame[TARGET].to_numpy()
    rows, costs, groups, errors, pd_results, pd_rows = [], [], [], [], {}, []
    score_map = {}
    fig = Figure(figsize=(9, 6), layout="constrained")
    ax = fig.subplots()
    for name, model in bundle["models"].items():
        scores = model_scores(model, frame)
        score_map[name] = scores
        probabilistic = isinstance(model, Scorecard) or model.probabilities
        threshold = .5 if probabilistic else 0.
        metrics = binary_metrics(y, scores, threshold=threshold, probabilities=probabilistic)
        ci = bootstrap_auc(y, scores, seed=bundle["seed"])
        rows.append(dict(model=name, split=split, **metrics, auc_ci_low=ci["ci_low"], auc_ci_high=ci["ci_high"]))
        prediction = pd.DataFrame(dict(ID=frame.ID.to_numpy(), y=y, score=scores,
                                       predicted=(scores >= threshold).astype(int)))
        prediction.to_csv(output / f"tables/credit_risk_{name}_{split}_predictions.csv", index=False)
        if probabilistic and name != "baseline":
            for policy, tau in [("theoretical_1_6", 1/6), ("val_optimal", bundle["thresholds"][name])]:
                costs.append(dict(model=name, split=split, policy=policy, threshold_source="fixed_theory" if policy.startswith("theoretical") else "val",
                                  **binary_metrics(y, scores, threshold=tau)))
                by_group = metrics_by_group(y, scores, frame.SEX.to_numpy(), threshold=tau)
                by_group.insert(0, "model", name)
                by_group["policy"], by_group["split"] = policy, split
                groups.extend(by_group.to_dict("records"))
            curve = threshold_curve(y, scores)
            curve.to_csv(output / f"tables/r3_{name}_{split}_curve.csv", index=False)
            ax.plot(curve.flag_rate, curve.miss_rate, label=name)
            tau = bundle["thresholds"][name]
            wrong = (scores >= tau) != y
            candidates = frame.loc[wrong, ["ID", "PAY_0", "LIMIT_BAL", "BILL_AMT1"]].copy()
            candidates["y"], candidates["pd"], candidates["threshold"] = y[wrong], scores[wrong], tau
            candidates["error_type"] = np.where(candidates.y == 1, "false_negative", "false_positive")
            candidates["observed_cohort"] = np.where(candidates.PAY_0 > 0, "recent_delinquency", "no_positive_recent_delinquency_code")
            candidates["distance_from_threshold"] = np.abs(candidates.pd - tau)
            # At least 10 when available, balanced by error type and reproducibly ordered.
            selected = candidates.sort_values(["distance_from_threshold", "ID"], ascending=[False, True])
            selected = pd.concat([selected.groupby("error_type", sort=True).head(5), selected.head(10)]).drop_duplicates("ID").head(10)
            selected.insert(0, "model", name)
            errors.extend(selected.to_dict("records"))
        if name in {"logistic_original", "scorecard", "mlp"}:
            result = evaluate_pd_accuracy(y, scores, n=50)
            pd_results[name] = result
            pd_rows.append(dict(model=name, split=split, **{k: result[k] for k in
                           ["r2", "intercept_A", "slope_B", "brier", "n_total", "n_smoothed", "n_window"]}))
            result["reliability_df"].to_csv(output / f"tables/r2_{name}_{split}_reliability.csv", index=False)
            pd.DataFrame({"pd": result["pd_interior"], "empirical_P": result["empirical_P"]}).to_csv(
                output / f"tables/r2_{name}_{split}_smoothing.csv", index=False)
    ax.set(xlabel="Intervention rate", ylabel="Missed-default rate", title=f"R3 strategy curves ({split}; evaluation only)")
    ax.legend(fontsize=8)
    fig.savefig(output / f"figures/r3_strategy_{split}.png", dpi=150)
    plot_pd_diagnostics(pd_results, output / f"figures/r2_pd_{split}.png")
    tables = {"model_comparison": pd.DataFrame(rows), "r3_costs": pd.DataFrame(costs),
              "r4_groups": pd.DataFrame(groups), "r2_pd": pd.DataFrame(pd_rows), "error_analysis": pd.DataFrame(errors)}
    differences = []
    for left, right in [("logistic_engineered", "logistic_original"), ("mlp", "logistic_engineered"),
                        ("logistic_without_sensitive", "logistic_original"), ("mlp_without_sensitive", "mlp")]:
        differences.append(dict(left=left, right=right, split=split,
            **paired_auc_difference(y, score_map[left], score_map[right], seed=bundle["seed"])))
    tables["paired_auc_differences"] = pd.DataFrame(differences)
    card = bundle["models"]["scorecard"]
    components = card.components(frame.iloc[:3]).reset_index(drop=True)
    components.insert(0, "ID", frame.iloc[:3].ID.to_numpy())
    components["pd"] = card.predict_proba(frame.iloc[:3])
    tables["r1_three_customers"] = components
    # Use the SAME five customers for scorecard and MLP explanations.
    top = np.argsort(-score_map["scorecard"], kind="stable")[:5]
    top_frame = frame.iloc[top]
    tables["r4_scorecard_reasons"] = card.explain(top_frame)
    mlp = bundle["models"]["mlp"]
    explanation = explain_mlp_gradient_input(mlp.model, mlp.transformer.transform(top_frame),
                                             mlp.transformer.feature_names_, top_k=3)
    explanation.insert(0, "ID", explanation.sample_idx.map(dict(enumerate(top_frame.ID.to_numpy()))))
    tables["r4_mlp_same_customers"] = explanation
    tables["r1_points"] = card.points_table()
    tables["r1_bin_checks"] = card.bin_checks_
    # PCA describes the frozen Train fit, including when reporting Test.
    pca_rows = []
    transform = bundle["models"]["logistic_pca"].transformer
    for group, pca in [("BILL", transform.bill_pca_), ("PAY", transform.pay_pca_)]:
        for i, (eig, ratio) in enumerate(zip(pca.eigenvalues_, pca.explained_variance_ratio_)):
            pca_rows.append(dict(group=group, component=i+1, eigenvalue=eig, explained_ratio=ratio,
                                 cumulative=float(np.sum(pca.explained_variance_ratio_[:i+1])),
                                 loadings=json.dumps(pca.components_[i].tolist()), fitted_on="train"))
    tables["pca"] = pd.DataFrame(pca_rows)
    for name, table in tables.items():
        table.to_csv(output / f"tables/{name}_{split}.csv", index=False)
    return tables


def write_report(tables, output, split):
    """Reviewable results report; no claimed causal explanations or Test tuning."""
    sections = ["<!doctype html><html lang='vi'><meta charset='utf-8'><title>Đánh giá rủi ro tín dụng</title>",
        "<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:20px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}h2{margin-top:32px}</style>",
        f"<h1>Rủi ro tín dụng — kết quả {html.escape(split)}</h1>",
        "<p>Seed 2033; Train/Val/Test 60/20/20. Ngưỡng thực nghiệm chỉ chọn trên Val. "
        "Khoảng tin cậy bootstrap điều kiện theo mô hình và bộ chia; không phản ánh toàn bộ bất định huấn luyện.</p>",
        "<p>Đây là báo cáo kỹ thuật bàn giao, chưa thay thế báo cáo học thuật chung có trích dẫn, phụ lục ký tên và slide.</p>"]
    if split == "val":
        sections.append("<p><strong>Chỉ là kết quả phát triển trên Val; chưa đánh giá Test và chưa có kết luận tổng quát cuối.</strong></p>")
    comparison = tables["model_comparison"].set_index("model")
    pd_table = tables["r2_pd"].set_index("model")
    sections.append("<h2>Diễn giải các câu hỏi nghiên cứu</h2>")
    delta = comparison.loc["logistic_engineered", "roc_auc"] - comparison.loc["logistic_original", "roc_auc"]
    mlp_gap = comparison.loc["mlp", "roc_auc"] - comparison.loc["logistic_engineered", "roc_auc"]
    sections.append(f"<p>(1) Đặc trưng nghiệp vụ đổi AUC Logistic {delta:+.6f}; MLP so với Logistic có đặc trưng mới {mlp_gap:+.6f}. "
                    "Dùng bảng chênh lệch AUC bootstrap ghép cặp để đánh giá độ bất định; không suy ra ý nghĩa từ hai CI riêng lẻ.</p>")
    if "b65_all_models" in tables:
        feature_table = tables["b65_all_models"].pivot(index="feature_set", columns="model", values="roc_auc")
        enhanced = feature_table.loc["original_plus_7_new"]
        sections.append(f"<p>B6.5 cùng bộ gốc+mới: AUC MLP={enhanced['mlp_numpy']:.6f}, "
                        f"Logistic={enhanced['logistic_numpy']:.6f}. Bảng bốn bộ và đường học giúp kiểm tra "
                        "liệu thêm chiều có cải thiện hay làm tăng dư thừa/overfit; không khẳng định Hughes chỉ từ một chênh lệch nhỏ.</p>")
    sections.append(f"<p>(2) Brier Logistic gốc {pd_table.loc['logistic_original','brier']:.6f}; MLP {pd_table.loc['mlp','brier']:.6f}. "
                    "R² làm trơn và Brier đo khía cạnh khác nhau; R² cao không bảo đảm A=0, B=1. Mốc R²≈0,965 của [5] là tham chiếu, không phải ngưỡng nghiệm thu.</p>")
    bill_pc1 = tables["pca"].query("group == 'BILL' and component == 1").iloc[0]
    sections.append(f"<p>(3) PC1 của sáu tháng BILL giữ {100*bill_pc1.explained_ratio:.2f}% phương sai trên Train; loadings trong bảng PCA. Nếu sáu hệ số tải BILL cùng dấu và gần nhau, "
                    "PC1 phản ánh mức dư nợ chung qua sáu tháng; cần diễn giải cùng dữ liệu thực.</p>")
    for a, b in [("logistic_without_sensitive", "logistic_original"), ("mlp_without_sensitive", "mlp")]:
        sections.append(f"<p>(4) {a}: ΔAUC={comparison.loc[a,'roc_auc']-comparison.loc[b,'roc_auc']:+.6f}. "
                        "So sánh chênh lệch tỉ lệ gắn cờ/bỏ sót theo giới ở cùng ngưỡng 1/6, và riêng ở chính sách tối ưu Val. "
                        "Bỏ thuộc tính nhạy cảm không loại bỏ proxy và không tự bảo đảm công bằng.</p>")
    sections.append("<h2>Chi phí, lỗi và giới hạn</h2><p>Ngưỡng 1/6 tối ưu theo chi phí 5FN+FP khi PD hiệu chỉnh đúng. "
                    "Ngưỡng Val có thể giảm chi phí trên Val do được chọn trên chính tập này; cần kiểm chứng Test cùng R2. "
                    "Các nhóm lỗi là mô tả quan sát, không chứng minh nguyên nhân. Gradient×input phụ thuộc mã hóa/thang đo; "
                    "điểm thành phần thấp diễn giải đóng góp mô hình, không phải quan hệ nhân quả. "
                    "Dữ liệu một ngân hàng/2005 hạn chế ngoại suy. Khi triển khai cần giám sát phân phối biến, Brier, "
                    "chi phí và tỉ lệ bỏ sót theo nhóm; dùng nhãn đến trễ, đánh giá lại định kỳ trước cập nhật mô hình.</p>")
    for name, table in tables.items():
        sections.extend([f"<h2>{html.escape(name)}</h2>", table.to_html(index=False, float_format=lambda x: f"{x:.6f}")])
    for name in [f"r2_pd_{split}.png", f"r3_strategy_{split}.png"]:
        sections.append(f"<img style='max-width:100%' src='figures/{name}' alt='{name}'>")
    sections.append("</html>")
    path = Path(output) / f"credit_risk_report_{split}.html"
    path.write_text("\n".join(sections), encoding="utf-8")
    return path


def run_credit_risk(*, processed_dir=ROOT / "data/processed", output_dir=ROOT / "results", seed=2033):
    processed, output = Path(processed_dir).resolve(), Path(output_dir).resolve()
    if (processed / "final_test_evaluation.json").exists():
        raise ValueError("Test evaluation was reserved/performed; do not refit or retune this frozen study.")
    started = time.perf_counter()
    lock, frames, arrays, baseline_names = load_inputs(processed, output, seed)
    train, val = frames["train"], frames["val"]
    y, yv = train[TARGET].to_numpy(), val[TARGET].to_numpy()
    for relative in ["tables", "figures", "artifacts", "experiments"]:
        (output / relative).mkdir(parents=True, exist_ok=True)
    required = [output / "artifacts/b5_mlp_best_numpy.joblib", output / "tables/b4_experiments.csv"]
    if not all(p.exists() for p in required):
        raise ValueError("Run B5 and B4 first (or run_all.py --full-experiments).")
    models, feature_rows, pca_rows = {}, [], []
    common = {**lock, "environment": {"python": platform.python_version(), "packages": {
        name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]}},
        "test_used_for_training_or_evaluation": False}
    with threadpool_limits(limits=1):
        print("[CreditRisk] Logistic on four shared feature sets", flush=True)
        expected_sets = {sid: (xt, xv) for sid, _, xt, xv in build_b65_feature_sets(frames, arrays)}
        for kind, key in [("original_baseline", "logistic_original"), ("original_plus_7_new", "logistic_engineered"),
                          ("pca_bill2_pay5", "logistic_pca"), ("iv_selected", "logistic_iv")]:
            transform = LinearFeatureMap(kind).fit(train)
            xt, xv = transform.transform(train), transform.transform(val)
            for actual, expected in zip([xt, xv], expected_sets[kind]):
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
            model = LogisticRegression(optimizer="momentum", learning_rate=.1, l2=.001,
                                        max_epochs=500, seed=seed).fit(xt, y, X_val=xv, y_val=yv)
            if model.status_ not in {"max_epochs", "converged"}:
                raise RuntimeError(f"{key} failed: {model.status_}")
            models[key] = FittedPredictor(model, transform)
            metrics = export_experiment(output, f"CREDIT_{key}", model, xv, val,
                {**common, "model": "logistic_numpy", "algorithm": "momentum", "feature_set": kind,
                 "feature_names": transform.feature_names_, "hyperparameters": dict(lr=.1, l2=.001, epochs=500)})
            ci = bootstrap_auc(yv, model.predict_proba(xv), seed=seed)
            feature_rows.append(dict(feature_set=kind, n_features=xt.shape[1], **metrics,
                                     auc_ci_low=ci["ci_low"], auc_ci_high=ci["ci_high"]))
            pd.DataFrame({"feature": transform.feature_names_}).to_csv(output / f"tables/b65_{key}_features.csv", index=False)
            if kind == "pca_bill2_pay5":
                for group, pca in [("BILL", transform.bill_pca_), ("PAY", transform.pay_pca_)]:
                    for i, (eig, ratio) in enumerate(zip(pca.eigenvalues_, pca.explained_variance_ratio_)):
                        pca_rows.append(dict(group=group, component=i+1, eigenvalue=eig, explained_ratio=ratio,
                                             cumulative=float(np.sum(pca.explained_variance_ratio_[:i+1])),
                                             loadings=json.dumps(pca.components_[i].tolist())))
        pd.DataFrame(feature_rows).to_csv(output / "tables/b65_logistic_feature_sets.csv", index=False)
        mlp_features = pd.read_csv(output / "tables/b65_mlp_feature_sets.csv")
        combined_features = pd.concat([pd.DataFrame(feature_rows).assign(model="logistic_numpy"),
                                       mlp_features.assign(model="mlp_numpy")], ignore_index=True)
        combined_features.to_csv(output / "tables/b65_all_models.csv", index=False)
        curves = Figure(figsize=(12, 5), layout="constrained")
        for ax, key in zip(curves.subplots(1, 2), ["logistic_original", "logistic_engineered"]):
            history = pd.DataFrame(models[key].model.history_)
            ax.plot(history.epoch, history.train_loss, label="Train")
            ax.plot(history.epoch, history.val_loss, label="Val")
            ax.set(title=key, xlabel="Epoch", ylabel="BCE")
            ax.legend()
        curves.savefig(output / "figures/b65_logistic_learning_curves.png", dpi=150)
        print("[CreditRisk] Scorecard and sensitivity experiments", flush=True)
        models["scorecard"] = Scorecard(seed=seed).fit(train, y, val=val, y_val=yv)
        card = models["scorecard"]
        card.points_table().to_csv(output / "tables/r1_scorecard_points.csv", index=False)
        card.bin_checks_.to_csv(output / "tables/r1_bin_checks.csv", index=False)
        export_experiment(output, "CREDIT_scorecard", card.model_, card.transform(val), val,
            {**common, "model": "logistic_numpy", "algorithm": "gd", "feature_set": "R1_train_monotone_woe",
             "feature_names": [f"{c}_woe" for c in card.feature_names_],
             "hyperparameters": dict(lr=.1, l2=.001, epochs=1000, factor=card.factor, offset=card.offset)})
        reduced = LinearFeatureMap(exclude_sensitive=True).fit(train)
        xr, vr = reduced.transform(train), reduced.transform(val)
        linear = LogisticRegression(optimizer="momentum", learning_rate=.1, l2=.001, max_epochs=500, seed=seed).fit(xr, y, X_val=vr, y_val=yv)
        models["logistic_without_sensitive"] = FittedPredictor(linear, reduced)
        mlp = joblib.load(required[0])
        mlp_meta = json.loads((output / "experiments/b5_mlp_best_numpy/metadata.json").read_text(encoding="utf-8"))
        if any(mlp_meta[k] != lock[k] for k in ["seed", "source_sha256", "split_manifest_sha256"]):
            raise ValueError("MLP split identity mismatch.")
        original = models["logistic_original"].transformer
        models["mlp"] = FittedPredictor(mlp, original)
        saved = pd.read_csv(output / "experiments/b5_mlp_best_numpy/predictions.csv")
        np.testing.assert_array_equal(saved.ID, val.ID)
        np.testing.assert_array_equal(saved.y, yv)
        np.testing.assert_array_equal(mlp_meta["feature_names"], baseline_names)
        np.testing.assert_allclose(mlp.predict_proba(arrays["val"]), saved.pd, atol=1e-12)
        cfg = {k: getattr(mlp, k) for k in ["hidden_sizes", "activation", "init", "lr", "l2", "batch_size",
                                           "epochs", "optimizer", "momentum", "early_stopping", "patience", "seed"]}
        reduced_mlp = NumpyMLP(**cfg).fit(xr, y, X_val=vr, y_val=yv)
        models["mlp_without_sensitive"] = FittedPredictor(reduced_mlp, reduced)
        models["baseline"] = ConstantPredictor(y.mean())
        # Read verified B4 weights without selecting a lucky training seed.
        b4 = pd.read_csv(output / "tables/b4_experiments.csv")
        for algorithm in ["pla", "pocket"]:
            candidates = b4[(b4.algorithm == algorithm) & (b4.feature_set == "standardized") & (b4.training_seed == seed)]
            row = candidates.sort_values(["roc_auc", "experiment_id"], ascending=[False, True]).iloc[0]
            folder = output / "experiments" / row.experiment_id
            meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            if any(meta[k] != lock[k] for k in ["seed", "source_sha256", "split_manifest_sha256"]):
                raise ValueError("B4 split identity mismatch.")
            with np.load(folder / "parameters.npz", allow_pickle=False) as params:
                hp = meta["hyperparameters"]
                p = Perceptron(algorithm=algorithm, learning_rate=hp["learning_rate"], max_epochs=hp["max_epochs"],
                               shuffle=hp["shuffle"], seed=hp["training_seed"], pocket_check=hp["pocket_check"])
                np.testing.assert_array_equal(params["feature_names"], baseline_names)
                p.coef_, p.intercept_, p.n_features_in_ = params["weights"].copy(), float(params["bias"]), len(baseline_names)
            models[algorithm] = FittedPredictor(p, original, probabilities=False)
            saved = pd.read_csv(folder / "predictions.csv")
            np.testing.assert_array_equal(saved.ID, val.ID)
            np.testing.assert_array_equal(saved.y, yv)
            np.testing.assert_allclose(models[algorithm].scores(val), saved.decision, atol=1e-10)
        thresholds = {name: select_threshold_on_val(yv, model_scores(model, val))[0]
                      for name, model in models.items() if name not in {"pla", "pocket", "baseline"}}
        bundle = dict(seed=seed, lock=lock, models=models, thresholds=thresholds,
                      selection_split="val", test_used=False)
        ids, features, x6, y6 = select_b7_samples(train, seed)
        hand = verify_b7_1_linear(x6, y6)
        save_json(output / "b7_1_verification.json", dict(ids=ids.tolist(), features=features, X=x6.tolist(), y=y6.tolist(), **hand))
        hand_table = pd.DataFrame(hand["pla_steps"])
        hand_table.insert(1, "ID", ids)
        hand_table.to_csv(output / "tables/b7_1_pla_steps.csv", index=False)
        sample_table = pd.DataFrame(x6, columns=features)
        sample_table.insert(0, "ID", ids)
        sample_table["y"] = y6
        sample_table.to_csv(output / "tables/b7_samples.csv", index=False)
        print("[CreditRisk] R2/R3/R4, bootstrap comparisons and error tables on Val", flush=True)
        tables = evaluate_bundle(bundle, val, output, split="val")
        tables.update(b65_logistic=pd.DataFrame(feature_rows), pca=pd.DataFrame(pca_rows),
                      b65_all_models=combined_features,
                      r1_points=card.points_table(), r1_bin_checks=card.bin_checks_,
                      b7_samples=sample_table, b7_pla=hand_table,
                      b7_gd=pd.DataFrame([hand["gd"]]))
        pd.DataFrame(pca_rows).to_csv(output / "tables/credit_risk_pca_summary.csv", index=False)
        write_report(tables, output, "val")
        write_progress_pdf(output, tables, hand)
        path = output / "artifacts/credit_risk_bundle.joblib"
        joblib.dump(bundle, path)
        restored = joblib.load(path)
        for name in models:
            np.testing.assert_allclose(model_scores(restored["models"][name], val), model_scores(models[name], val), rtol=0, atol=0)
    source_files = (sorted((ROOT / "src").glob("*.py")) + sorted(ROOT.glob("run_*.py"))
                    + [ROOT / "config.json", ROOT / "requirements-lock.txt"])
    model_configs = {}
    for name, predictor in models.items():
        if isinstance(predictor, ConstantPredictor):
            model_configs[name] = dict(prevalence=predictor.prevalence)
            continue
        model = predictor.model_ if isinstance(predictor, Scorecard) else predictor.model
        keys = ["optimizer", "learning_rate", "l2", "max_epochs", "batch_size", "momentum", "seed",
                "hidden_sizes", "activation", "init", "lr", "epochs", "early_stopping", "patience",
                "algorithm", "shuffle", "pocket_check"]
        model_configs[name] = {k: getattr(model, k) for k in keys if hasattr(model, k)}
        if isinstance(predictor, Scorecard):
            model_configs[name].update(features=predictor.feature_names_, factor=predictor.factor, offset=predictor.offset)
        else:
            model_configs[name].update(feature_set=predictor.transformer.kind,
                                       exclude_sensitive=predictor.transformer.exclude_sensitive)
    manifest = {**lock, "bundle_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "code_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                "code_lf_sha256": {
                    p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                    for p in source_files
                },
                "models": list(models), "model_configs": model_configs, "environment": common["environment"],
                "thresholds": thresholds, "threshold_selection_split": "val",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "runtime_seconds": time.perf_counter()-started, "test_evaluated": False,
                "remaining": ["Group review of frozen models before final Test", "Final academic report and signed appendices", "Independent reproduction"]}
    save_json(output / "credit_risk_freeze.json", manifest)
    trace_path = output / "tables/artifact_trace.csv"
    trace = pd.read_csv(trace_path) if trace_path.exists() else pd.DataFrame(columns=["producer"])
    if "artifact" in trace.columns:
        trace["artifact"] = trace["artifact"].astype(str).str.replace("\\", "/", regex=False)
    trace = trace[~trace.producer.eq("src/credit_risk_experiments.py:run_credit_risk")]
    names = [p for p in (output / "tables").glob("*.csv") if p.name.endswith("_val.csv") or p.name.startswith(("b65_logistic", "r1_", "b7_", "credit_risk_"))]
    names += [output / "credit_risk_freeze.json", output / "credit_risk_report_val.html", output / "credit_risk_progress.pdf", path, output / "b7_1_verification.json"]
    names += [output / "figures/r2_pd_val.png", output / "figures/r3_strategy_val.png"]
    names += list((output / "tables").glob("b5_*.csv")) + list((output / "tables").glob("b65_*.csv"))
    names += list((output / "tables").glob("credit_risk_*_predictions.csv"))
    names += list((output / "figures").glob("b5_*.png")) + list((output / "figures").glob("b65_*.png"))
    names += list((output / "artifacts").glob("b5_*.joblib"))
    for folder in list((output / "experiments").glob("CREDIT_*")) + list((output / "experiments").glob("b5_*")):
        names += [p for p in folder.iterdir() if p.is_file()]
    names = sorted(set(names))
    extra = pd.DataFrame([dict(artifact=p.relative_to(output).as_posix(), requirement="CreditRisk B6.5/B7/R1-R4/B9", split="train/val",
                               producer="src/credit_risk_experiments.py:run_credit_risk", seed=seed,
                               source_sha256=lock["source_sha256"], config="credit_risk_freeze.json") for p in names])
    combined_trace = pd.concat([trace, extra], ignore_index=True).drop_duplicates(subset=["artifact"], keep="last")
    combined_trace.to_csv(trace_path, index=False)
    print(f"CreditRisk delivery complete on Val in {manifest['runtime_seconds']:.1f}s", flush=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=2033)
    run_credit_risk(**vars(parser.parse_args(argv)))
