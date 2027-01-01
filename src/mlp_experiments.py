# Công dụng: Điều phối thí nghiệm MLP trên bốn bộ đặc trưng.
# Hoạt động: Kiểm tra gradient, chọn cấu hình bằng Val và lưu mô hình cùng kết quả.

"""Chạy toàn bộ thí nghiệm B5 (MLP thuần NumPy) và B6.5 (4 bộ đặc trưng cho MLP).

Quy tắc bắt buộc:
- Chỉ sử dụng bộ chia Train/Val đã khóa (`split_lock.json`, `split_manifest.csv`).
- KHÔNG bao giờ đọc `test.csv`.
- Mọi bộ tiền xử lý (StandardScaler, OneHotEncoder, NumpyPCA, select_by_iv) chỉ fit trên Train.
- Xuất kết quả tương thích 100% với `src/dashboard.py` và `tests/test_dashboard.py`.
"""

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

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logistic_experiments import load_inputs, save_json
from src.data_prep import (
    BILL_COLUMNS,
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    PAYMENT_COLUMNS,
    TARGET,
)
from src.evaluate import binary_metrics, bootstrap_auc
from src.features import (
    ENGINEERED_COLUMNS,
    NumpyPCA,
    add_engineered_features,
    select_by_iv,
)
from src.mlp import NumpyMLP, gradient_check


# =============================================================================
# 1. B5.2 — KIỂM TRA ĐẠO HÀM (GRADIENT CHECK)
# =============================================================================


def run_mlp_gradient_checks(output_dir, seed=2033):
    """Chạy kiểm tra gradient sai phân trung tâm trên 3 kiến trúc và lưu bảng CSV."""
    rng = np.random.default_rng(seed)
    X_small = rng.normal(loc=0.0, scale=1.0, size=(12, 5))
    y_small = rng.integers(0, 2, size=12).astype(np.float64)

    eps = 1e-5
    l2_val = 1e-3

    configs = [
        ("1_layer_8_sigmoid", (8,), "sigmoid", "xavier"),
        ("2_layer_6_4_tanh", (6, 4), "tanh", "xavier"),
        ("2_layer_6_4_relu", (6, 4), "relu", "he"),
    ]

    all_frames = []
    for config_name, hidden_sizes, activation, init in configs:
        model = NumpyMLP(
            hidden_sizes=hidden_sizes,
            activation=activation,
            init=init,
            l2=l2_val,
            seed=seed,
        )
        max_rel_error, detail_df = gradient_check(model, X_small, y_small, eps=eps)
        if max_rel_error > 1e-6:
            raise RuntimeError(
                f"Gradient check thất bại cho {config_name}: max_rel_error={max_rel_error:.3e}"
            )

        table = detail_df.copy()
        table.insert(0, "config", config_name)
        table["hidden_sizes"] = str(hidden_sizes)
        table["activation"] = activation
        table["init"] = init
        table["l2"] = l2_val
        table["eps"] = eps
        table["passed"] = table["rel_error"] <= 1e-6
        all_frames.append(table)

    result_df = pd.concat(all_frames, ignore_index=True)
    save_path = output_dir / "tables" / "b5_gradient_check.csv"
    result_df.to_csv(save_path, index=False)
    return result_df


# =============================================================================
# 2. XUẤT THÍ NGHIỆM TƯƠNG THÍCH STREAMLIT DASHBOARD
# =============================================================================


def export_mlp_experiment(
    output_dir,
    experiment_id,
    scores_val,
    val_df,
    metadata,
    curve_df=None,
):
    """Lưu đủ metadata.json, metrics.csv, predictions.csv và learning_curve.csv."""
    folder = output_dir / "experiments" / experiment_id
    folder.mkdir(parents=True, exist_ok=True)

    y_val = val_df[TARGET].to_numpy()
    threshold = 0.5

    tags = {
        "experiment_id": experiment_id,
        "model": metadata["model"],
        "split": "val",
        "seed": metadata["seed"],
    }

    computed = binary_metrics(y_val, scores_val, threshold=threshold, probabilities=True)
    metrics_row = {**tags, **computed}

    metrics_df = pd.DataFrame([metrics_row])
    metrics_df.to_csv(folder / "metrics.csv", index=False)

    predicted = (scores_val >= threshold).astype(int)
    preds_df = pd.DataFrame(
        {
            "ID": val_df["ID"].to_numpy(),
            "y": y_val,
            "pd": scores_val,
            "predicted": predicted,
            "threshold": threshold,
        }
    )
    preds_df.to_csv(folder / "predictions.csv", index=False)

    if curve_df is not None and not curve_df.empty:
        curve_out = curve_df.copy()
        curve_out.insert(0, "experiment_id", experiment_id)
        curve_out.to_csv(folder / "learning_curve.csv", index=False)

    full_meta = {**metadata, **tags}
    save_json(folder / "metadata.json", full_meta)
    return metrics_row


# =============================================================================
# 3. VẼ BIỂU ĐỒ OFFLINE (HEADLESS MATPLOTLIB FIGURE)
# =============================================================================


def make_b5_figures(output_dir, histories, best_id, best_epoch):
    """Tạo 2 hình chuẩn báo cáo: đường học tập & so sánh khởi tạo / tối ưu."""
    figures_dir = output_dir / "figures"

    # Hình 1: Learning Curves (Best MLP & Tác động L2 + Early Stopping)
    fig1 = Figure(figsize=(12, 4.8), layout="constrained")
    ax_left, ax_right = fig1.subplots(1, 2)

    best_curve = histories[best_id]
    ax_left.plot(best_curve["epoch"], best_curve["train_loss"], marker="o", markersize=3, label="Train BCE")
    ax_left.plot(best_curve["epoch"], best_curve["val_loss"], marker="s", markersize=3, label="Val BCE")
    if best_epoch is not None:
        ax_left.axvline(best_epoch, color="#d97706", linestyle="--", label=f"Best epoch = {best_epoch}")
    ax_left.set_title(f"Best NumpyMLP ({best_id}): Train vs Val BCE")
    ax_left.set_xlabel("Epoch")
    ax_left.set_ylabel("Binary Cross-Entropy")
    ax_left.grid(alpha=0.25)
    ax_left.legend(fontsize=8)

    no_reg_curve = histories["reg_no_l2"]
    reg_curve = histories["arch_32_16"]
    ax_right.plot(no_reg_curve["epoch"], no_reg_curve["train_loss"], color="#ef4444", label="L2=0, không ES (Train)")
    ax_right.plot(no_reg_curve["epoch"], no_reg_curve["val_loss"], color="#ef4444", linestyle="--", label="L2=0, không ES (Val)")
    ax_right.plot(reg_curve["epoch"], reg_curve["train_loss"], color="#0284c7", label="L2=1e-3 + ES (Train)")
    ax_right.plot(reg_curve["epoch"], reg_curve["val_loss"], color="#0284c7", linestyle="--", label="L2=1e-3 + ES (Val)")
    ax_right.set_title("Chính quy hóa L2 + Early Stopping trên (32, 16) ReLU")
    ax_right.set_xlabel("Epoch")
    ax_right.set_ylabel("Binary Cross-Entropy")
    ax_right.grid(alpha=0.25)
    ax_right.legend(fontsize=8)

    fig1.savefig(figures_dir / "b5_learning_curves.png", dpi=150)

    # Hình 2: So sánh Khởi tạo (zeros/xavier/he) & Bộ tối ưu (SGD vs Momentum)
    fig2 = Figure(figsize=(12, 4.8), layout="constrained")
    ax_init, ax_opt = fig2.subplots(1, 2)

    init_styles = [
        ("init_zeros", "Zeros (lỗi đối xứng)", "#ef4444"),
        ("init_xavier", "Xavier", "#f59e0b"),
        ("init_he", "He (khuyến nghị cho ReLU)", "#10b981"),
    ]
    for exp_key, label, color in init_styles:
        curve = histories[exp_key]
        ax_init.plot(curve["epoch"], curve["val_loss"], marker="o", markersize=3, color=color, label=label)
    ax_init.set_title("Khởi tạo trọng số trên (32, 16) ReLU (Val BCE)")
    ax_init.set_xlabel("Epoch")
    ax_init.set_ylabel("Val BCE")
    ax_init.grid(alpha=0.25)
    ax_init.legend(fontsize=8)

    sgd_curve = histories["opt_sgd"]
    mom_curve = histories["init_he"]
    ax_opt.plot(sgd_curve["epoch"], sgd_curve["train_loss"], color="#6366f1", label="Mini-batch SGD (Train)")
    ax_opt.plot(sgd_curve["epoch"], sgd_curve["val_loss"], color="#6366f1", linestyle="--", label="Mini-batch SGD (Val)")
    ax_opt.plot(mom_curve["epoch"], mom_curve["train_loss"], color="#0ea5e9", label="Momentum 0.9 (Train)")
    ax_opt.plot(mom_curve["epoch"], mom_curve["val_loss"], color="#0ea5e9", linestyle="--", label="Momentum 0.9 (Val)")
    ax_opt.set_title("Bộ tối ưu SGD vs Momentum trên (32, 16) ReLU")
    ax_opt.set_xlabel("Epoch")
    ax_opt.set_ylabel("Binary Cross-Entropy")
    ax_opt.grid(alpha=0.25)
    ax_opt.legend(fontsize=8)

    fig2.savefig(figures_dir / "b5_init_optimizer.png", dpi=150)


# =============================================================================
# 4. B6.5 — 4 BỘ ĐẶC TRƯNG CHO MLP (CHỈ FIT TRANSFORMER TRÊN TRAIN)
# =============================================================================


def _fit_transform_mixed(train_df, val_df, numeric_cols, categorical_cols):
    """Chuẩn hóa cột số + One-hot cột phân loại; chỉ fit trên Train rồi transform Val."""
    transformers = []
    if len(numeric_cols) > 0:
        transformers.append(("numeric", StandardScaler(), numeric_cols))
    if len(categorical_cols) > 0:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        transformers.append(("categorical", ohe, categorical_cols))

    ct = ColumnTransformer(transformers, remainder="drop")
    X_tr = np.asarray(ct.fit_transform(train_df), dtype=np.float64)
    X_va = np.asarray(ct.transform(val_df), dtype=np.float64)
    return X_tr, X_va


def build_b65_feature_sets(frames, baseline_arrays):
    """Xây dựng 4 bộ đặc trưng B6.5 trên Train/Val hoàn toàn không rò rỉ."""
    train_df = frames["train"]
    val_df = frames["val"]

    # (i) Gốc: ma trận baseline 87 cột đã khóa
    X_tr_orig = baseline_arrays["train"]
    X_va_orig = baseline_arrays["val"]

    # (ii) Gốc + 7 biến mới
    train_eng = add_engineered_features(train_df)
    val_eng = add_engineered_features(val_df)
    num_plus_7 = list(NUMERIC_COLUMNS) + list(ENGINEERED_COLUMNS)
    X_tr_plus7, X_va_plus7 = _fit_transform_mixed(
        train_eng, val_eng, num_plus_7, list(CATEGORICAL_COLUMNS)
    )

    # (iii) PCA: nén 6 cột BILL_AMT -> k=2 và 6 cột PAY_AMT -> k=5, ghép với LIMIT_BAL, AGE và phân loại
    pca_bill = NumpyPCA(n_components=2, standardize=True)
    Z_bill_tr = pca_bill.fit_transform(train_df[BILL_COLUMNS].to_numpy(dtype=np.float64))
    Z_bill_va = pca_bill.transform(val_df[BILL_COLUMNS].to_numpy(dtype=np.float64))

    pca_pay = NumpyPCA(n_components=5, standardize=True)
    Z_pay_tr = pca_pay.fit_transform(train_df[PAYMENT_COLUMNS].to_numpy(dtype=np.float64))
    Z_pay_va = pca_pay.transform(val_df[PAYMENT_COLUMNS].to_numpy(dtype=np.float64))

    other_num = ["LIMIT_BAL", "AGE"]
    X_other_tr, X_other_va = _fit_transform_mixed(
        train_df, val_df, other_num, list(CATEGORICAL_COLUMNS)
    )
    X_tr_pca = np.hstack([Z_bill_tr, Z_pay_tr, X_other_tr])
    X_va_pca = np.hstack([Z_bill_va, Z_pay_va, X_other_va])

    # (iv) Sau chọn đặc trưng theo IV >= 0.02 (chỉ tính IV trên Train)
    all_candidate_cols = list(FEATURE_COLUMNS) + list(ENGINEERED_COLUMNS)
    selected_cols, _ = select_by_iv(train_eng, all_candidate_cols, target_col=TARGET, min_iv=0.02)

    sel_num = [c for c in selected_cols if c not in CATEGORICAL_COLUMNS]
    sel_cat = [c for c in selected_cols if c in CATEGORICAL_COLUMNS]
    X_tr_iv, X_va_iv = _fit_transform_mixed(train_eng, val_eng, sel_num, sel_cat)

    return [
        ("original_baseline", "(i) Gốc (baseline 87 cột)", X_tr_orig, X_va_orig),
        ("original_plus_7_new", "(ii) Gốc + 7 biến mới", X_tr_plus7, X_va_plus7),
        ("pca_bill2_pay5", "(iii) PCA (BILL k=2, PAY k=5 + còn lại)", X_tr_pca, X_va_pca),
        ("iv_selected", f"(iv) Sau chọn IV>=0.02 ({len(selected_cols)} biến gốc/mới)", X_tr_iv, X_va_iv),
    ]


def run_b65_feature_comparison(output_dir, frames, baseline_arrays, best_cfg, seed=2033):
    """Huấn luyện cùng cấu hình NumpyMLP tốt nhất trên 4 bộ đặc trưng và tính 95% Bootstrap CI."""
    y_train = frames["train"][TARGET].to_numpy(dtype=np.float64)
    y_val = frames["val"][TARGET].to_numpy(dtype=np.float64)

    feature_sets = build_b65_feature_sets(frames, baseline_arrays)
    rows = []

    for set_id, description, X_tr, X_va in feature_sets:
        t0 = time.perf_counter()
        model = NumpyMLP(
            hidden_sizes=best_cfg["hidden_sizes"],
            activation=best_cfg["activation"],
            init=best_cfg["init"],
            lr=best_cfg["lr"],
            l2=best_cfg["l2"],
            batch_size=best_cfg["batch_size"],
            epochs=best_cfg["epochs"],
            optimizer=best_cfg["optimizer"],
            momentum=best_cfg["momentum"],
            early_stopping=best_cfg["early_stopping"],
            patience=best_cfg["patience"],
            seed=seed,
        )
        model.fit(X_tr, y_train, X_val=X_va, y_val=y_val)
        runtime_sec = time.perf_counter() - t0

        pd_val = model.predict_proba(X_va)
        metrics = binary_metrics(y_val, pd_val, threshold=0.5, probabilities=True)
        ci = bootstrap_auc(y_val, pd_val, seed=seed, n_bootstrap=1000)

        rows.append(
            {
                "feature_set": set_id,
                "description": description,
                "n_features": int(X_tr.shape[1]),
                "roc_auc": metrics["roc_auc"],
                "auc_ci_low": ci["ci_low"],
                "auc_ci_high": ci["ci_high"],
                "gini": metrics["gini"],
                "ks": metrics["ks"],
                "log_loss": metrics["log_loss"],
                "brier": metrics["brier"],
                "best_epoch": model.best_epoch_ if model.best_epoch_ is not None else len(model.history_),
                "epochs_run": len(model.history_),
                "runtime_seconds": round(runtime_sec, 4),
            }
        )

    b65_df = pd.DataFrame(rows)
    b65_df.to_csv(output_dir / "tables" / "b65_mlp_feature_sets.csv", index=False)
    return b65_df


# =============================================================================
# 5. ĐIỀU PHỐI TOÀN BỘ THÍ NGHIỆM B5 + B6.5
# =============================================================================


def run_mlp(processed_dir=ROOT / "data/processed", output_dir=ROOT / "results", seed=2033):
    """Chạy đầy đủ B5.2–B5.5 và B6.5 trên bộ chia đã khóa; trả về dict kết quả tóm tắt."""
    processed = Path(processed_dir).resolve()
    output = Path(output_dir).resolve()
    if (processed / "final_test_evaluation.json").exists():
        raise ValueError("Test evaluation was reserved/performed; preserve the frozen study.")

    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if seed != config["seed"] or seed != 2026 + config["group"]:
        raise ValueError("Seed B5 phải khớp với config.json của nhóm (2033).")

    for sub in ["tables", "figures", "experiments", "artifacts"]:
        (output / sub).mkdir(parents=True, exist_ok=True)

    total_started = time.perf_counter()

    # Tải dữ liệu Train/Val đã khóa và kiểm tra tính toàn vẹn
    lock, frames, arrays, feature_names = load_inputs(processed, output, seed)
    X_train = arrays["train"]
    y_train = frames["train"][TARGET].to_numpy(dtype=np.float64)
    X_val = arrays["val"]
    y_val = frames["val"][TARGET].to_numpy(dtype=np.float64)

    # Thông tin truy vết môi trường và mã nguồn cho metadata.json
    environment = {
        "python": platform.python_version(),
        "packages": {
            pkg: importlib.metadata.version(pkg)
            for pkg in ["numpy", "pandas", "scikit-learn", "matplotlib", "threadpoolctl"]
        },
        "blas_threads": 1,
    }
    tracked_files = [
        "run_mlp.py",
        "src/mlp.py",
        "src/mlp_experiments.py",
        "src/features.py",
        "src/evaluate.py",
        "src/data_prep.py",
    ]
    code_hashes = {
        rel_path: hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
        for rel_path in tracked_files
    }
    common_meta = {
        **lock,
        "environment": environment,
        "code_sha256": code_hashes,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_used_for_training_or_evaluation": False,
        "objective": "mean BCE + (l2 / 2) * sum_l ||W_l||_F^2; biases unpenalized",
        "threshold_policy": "fixed 0.5 for B5; R3 threshold optimization is separate",
    }

    with threadpool_limits(limits=1):
        # 1. B5.2: Gradient check
        print("[B5.2] Chạy kiểm tra đạo hàm (Gradient Check)...", flush=True)
        gc_df = run_mlp_gradient_checks(output, seed=seed)

        # 2. B5.3–B5.4: Ma trận thí nghiệm MLP trên tập baseline
        print("[B5.3-B5.4] Chạy ma trận thí nghiệm NumpyMLP trên Train/Val...", flush=True)
        exp_specs = [
            # Kiến trúc (>= 3 kiến trúc)
            ("arch_32", "architecture", (32,), "relu", "he", 0.05, 1e-3, 256, 25, "momentum", 0.9, True, 5),
            ("arch_32_16", "architecture", (32, 16), "relu", "he", 0.05, 1e-3, 256, 25, "momentum", 0.9, True, 5),
            ("arch_64_32", "architecture", (64, 32), "relu", "he", 0.05, 1e-3, 256, 25, "momentum", 0.9, True, 5),
            ("arch_64_32_16", "architecture", (64, 32, 16), "relu", "he", 0.05, 1e-3, 256, 25, "momentum", 0.9, True, 5),
            # Hàm kích hoạt (>= 2 hàm: relu đã có ở arch_32_16, thêm tanh & sigmoid)
            ("act_tanh", "activation", (32, 16), "tanh", "xavier", 0.05, 1e-3, 256, 25, "momentum", 0.9, True, 5),
            ("act_sigmoid", "activation", (32, 16), "sigmoid", "xavier", 0.05, 1e-3, 256, 25, "momentum", 0.9, True, 5),
            # Khởi tạo (zeros vs xavier vs he cùng 20 epoch để vẽ đường hội tụ rõ ràng)
            ("init_zeros", "initialization", (32, 16), "relu", "zeros", 0.05, 1e-3, 256, 20, "momentum", 0.9, False, 5),
            ("init_xavier", "initialization", (32, 16), "relu", "xavier", 0.05, 1e-3, 256, 20, "momentum", 0.9, False, 5),
            ("init_he", "initialization", (32, 16), "relu", "he", 0.05, 1e-3, 256, 20, "momentum", 0.9, False, 5),
            # Bộ tối ưu & Chính quy hóa (SGD vs Momentum; L2=0 không ES vs L2=1e-3 + ES)
            ("opt_sgd", "optimizer", (32, 16), "relu", "he", 0.05, 1e-3, 256, 20, "sgd", 0.0, False, 5),
            ("reg_no_l2", "regularization", (32, 16), "relu", "he", 0.05, 0.0, 256, 25, "momentum", 0.9, False, 5),
        ]

        records = []
        histories = {}
        fitted_models = {}
        spec_by_id = {}

        for spec in exp_specs:
            (
                exp_id,
                group_name,
                hidden_sizes,
                activation,
                init,
                lr,
                l2,
                batch_size,
                epochs,
                optimizer,
                momentum,
                early_stopping,
                patience,
            ) = spec

            cfg = {
                "hidden_sizes": hidden_sizes,
                "activation": activation,
                "init": init,
                "lr": lr,
                "l2": l2,
                "batch_size": batch_size,
                "epochs": epochs,
                "optimizer": optimizer,
                "momentum": momentum,
                "early_stopping": early_stopping,
                "patience": patience,
            }
            spec_by_id[exp_id] = cfg

            t0 = time.perf_counter()
            model = NumpyMLP(**cfg, seed=seed)
            model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
            runtime_sec = time.perf_counter() - t0

            pd_val = model.predict_proba(X_val)
            metrics = binary_metrics(y_val, pd_val, threshold=0.5, probabilities=True)

            curve_df = pd.DataFrame(model.history_)
            histories[exp_id] = curve_df
            fitted_models[exp_id] = (model, pd_val)

            records.append(
                {
                    "experiment_id": exp_id,
                    "group": group_name,
                    "backend": "numpy",
                    "hidden_sizes": str(hidden_sizes),
                    "activation": activation,
                    "init": init,
                    "optimizer": optimizer,
                    "lr": lr,
                    "l2": l2,
                    "early_stopping": early_stopping,
                    "epochs_run": len(model.history_),
                    "best_epoch": model.best_epoch_ if model.best_epoch_ is not None else len(model.history_),
                    "roc_auc": metrics["roc_auc"],
                    "gini": metrics["gini"],
                    "ks": metrics["ks"],
                    "log_loss": metrics["log_loss"],
                    "brier": metrics["brier"],
                    "cost_total": metrics["cost_total"],
                    "runtime_seconds": round(runtime_sec, 4),
                }
            )

        # Chọn NumpyMLP tốt nhất theo Val ROC-AUC (ưu tiên log_loss thấp hơn nếu hòa)
        best_record = max(records, key=lambda r: (r["roc_auc"], -r["log_loss"]))
        best_id = best_record["experiment_id"]
        best_cfg = spec_by_id[best_id]
        best_model, best_pd_val = fitted_models[best_id]

        # 3. B5.5: Đối chứng sklearn MLPClassifier cùng kiến trúc tốt nhất
        print(f"[B5.5] Đối chứng sklearn MLPClassifier với kiến trúc tốt nhất {best_cfg['hidden_sizes']}...", flush=True)
        sk_activation = "logistic" if best_cfg["activation"] == "sigmoid" else best_cfg["activation"]
        sk_model = MLPClassifier(
            hidden_layer_sizes=best_cfg["hidden_sizes"],
            activation=sk_activation,
            solver="sgd",
            alpha=best_cfg["l2"],
            batch_size=best_cfg["batch_size"],
            learning_rate_init=best_cfg["lr"],
            momentum=best_cfg["momentum"] if best_cfg["optimizer"] == "momentum" else 0.0,
            nesterovs_momentum=False,
            max_iter=best_cfg["epochs"],
            early_stopping=False,
            random_state=seed,
        )
        t_sk = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            sk_model.fit(X_train, y_train)
        sk_runtime = time.perf_counter() - t_sk

        sk_pd_val = sk_model.predict_proba(X_val)[:, 1]
        sk_metrics = binary_metrics(y_val, sk_pd_val, threshold=0.5, probabilities=True)

        records.append(
            {
                "experiment_id": "b5_mlp_sklearn_ref",
                "group": "sklearn_reference",
                "backend": "sklearn",
                "hidden_sizes": str(best_cfg["hidden_sizes"]),
                "activation": best_cfg["activation"],
                "init": "sklearn_default",
                "optimizer": best_cfg["optimizer"],
                "lr": best_cfg["lr"],
                "l2": best_cfg["l2"],
                "early_stopping": False,
                "epochs_run": int(sk_model.n_iter_),
                "best_epoch": int(sk_model.n_iter_),
                "roc_auc": sk_metrics["roc_auc"],
                "gini": sk_metrics["gini"],
                "ks": sk_metrics["ks"],
                "log_loss": sk_metrics["log_loss"],
                "brier": sk_metrics["brier"],
                "cost_total": sk_metrics["cost_total"],
                "runtime_seconds": round(sk_runtime, 4),
            }
        )

        val_exp_df = pd.DataFrame(records)
        val_exp_df.to_csv(output / "tables" / "b5_val_experiments.csv", index=False)

        # 4. Xuất 2 thí nghiệm chuẩn Streamlit vào results/experiments/
        print("[Export] Xuất b5_mlp_best_numpy và b5_mlp_sklearn_ref cho Dashboard...", flush=True)
        numpy_meta = {
            **common_meta,
            "model": "mlp_numpy",
            "algorithm": best_cfg["optimizer"],
            "feature_set": "baseline_87",
            "feature_names": feature_names.tolist(),
            "selected_from_experiment": best_id,
            "hyperparameters": {
                **best_cfg,
                "hidden_sizes": list(best_cfg["hidden_sizes"]),
                "best_epoch": best_model.best_epoch_,
            },
        }
        export_mlp_experiment(
            output,
            "b5_mlp_best_numpy",
            best_pd_val,
            frames["val"],
            numpy_meta,
            curve_df=histories[best_id],
        )
        # Integration needs the fitted checkpoint, not a later retraining on Test.
        import joblib
        joblib.dump(best_model, output / "artifacts" / "b5_mlp_best_numpy.joblib")
        joblib.dump(sk_model, output / "artifacts" / "b5_mlp_sklearn_ref.joblib")

        sk_meta = {
            **common_meta,
            "model": "mlp_sklearn",
            "algorithm": "sgd_momentum_reference",
            "feature_set": "baseline_87",
            "feature_names": feature_names.tolist(),
            "hyperparameters": {
                "hidden_layer_sizes": list(best_cfg["hidden_sizes"]),
                "activation": sk_activation,
                "alpha": best_cfg["l2"],
                "batch_size": best_cfg["batch_size"],
                "learning_rate_init": best_cfg["lr"],
                "momentum": best_cfg["momentum"],
                "max_iter": best_cfg["epochs"],
            },
        }
        export_mlp_experiment(
            output,
            "b5_mlp_sklearn_ref",
            sk_pd_val,
            frames["val"],
            sk_meta,
            curve_df=None,
        )

        # 5. Vẽ biểu đồ B5
        print("[Figures] Lưu b5_learning_curves.png và b5_init_optimizer.png...", flush=True)
        make_b5_figures(output, histories, best_id, best_model.best_epoch_)

        # 6. B6.5: So sánh 4 bộ đặc trưng cho MLP trên Train/Val
        print("[B6.5] So sánh 4 bộ đặc trưng cho MLP + 95% Bootstrap CI...", flush=True)
        b65_df = run_b65_feature_comparison(output, frames, arrays, best_cfg, seed=seed)

    total_runtime = time.perf_counter() - total_started
    print(f"\nHoàn thành B5 + B6.5 trong {total_runtime:.2f}s.", flush=True)
    return {
        "gradient_check": gc_df,
        "val_experiments": val_exp_df,
        "best_numpy_id": best_id,
        "b65_feature_sets": b65_df,
        "total_runtime_seconds": round(total_runtime, 2),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Chạy thí nghiệm B5 (MLP) và B6.5 trên bộ chia đã khóa.")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=2033, help="Hạt giống của nhóm (mặc định: 2033).")
    args = parser.parse_args(argv)

    summary = run_mlp(processed_dir=args.processed_dir, output_dir=args.output_dir, seed=args.seed)

    print("\n=== TÓM TẮT B5 (VAL) ===")
    cols_b5 = ["experiment_id", "hidden_sizes", "activation", "init", "optimizer", "l2", "roc_auc", "log_loss", "runtime_seconds"]
    print(summary["val_experiments"][cols_b5].to_string(index=False))

    print("\n=== TÓM TẮT B6.5 (4 BỘ ĐẶC TRƯNG CHO MLP - VAL) ===")
    cols_b65 = ["feature_set", "n_features", "roc_auc", "auc_ci_low", "auc_ci_high", "gini", "ks", "log_loss", "brier"]
    print(summary["b65_feature_sets"][cols_b65].to_string(index=False))


if __name__ == "__main__":
    main()
