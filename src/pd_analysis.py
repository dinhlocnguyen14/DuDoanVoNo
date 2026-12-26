# Công dụng: Phân tích độ tin cậy PD và giải thích MLP.
# Hoạt động: Làm trơn PD sau sắp xếp, tính Brier/reliability và gradient nhân đầu vào.

"""Phân tích chất lượng PD (R2) và Công bằng / Giải thích MLP (R4).

Triển khai hai khối ứng dụng chính cho bài toán Dự báo vỡ nợ thẻ tín dụng:
- R2 (Yeh & Lien 2009): Phương pháp Sorting Smoothing (cửa sổ 2n+1 = 101 mẫu),
  hồi quy tuyến tính OLS giữa PD thực nghiệm và PD dự báo (R^2, hệ số chặn A,
  hệ số góc B), Brier score và biểu đồ chẩn đoán (scatter + reliability diagram).
- R4 (Công bằng & Giải thích): Loại bỏ thuộc tính nhạy cảm (SEX, MARRIAGE, AGE)
  và tính đóng góp đặc trưng của NumpyMLP theo công thức Gradient * Input thuần NumPy.
"""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from src.mlp import _ACTIVATIONS


# Danh sách thuộc tính nhạy cảm cần loại bỏ khi kiểm định công bằng (R4)
SENSITIVE_COLUMNS = ["SEX", "MARRIAGE", "AGE"]


# =============================================================================
# 1. R2 — SORTING SMOOTHING METHOD & ĐÁNH GIÁ CHẤT LƯỢNG PD (YEH & LIEN 2009)
# =============================================================================
def _validate_pd_inputs(y_true, pd_pred):
    """Kiểm tra mảng nhãn nhị phân y_true (0/1) và xác suất dự báo pd_pred trong [0, 1]."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    pd_arr = np.asarray(pd_pred, dtype=np.float64)

    if y_arr.ndim != 1 or pd_arr.ndim != 1:
        raise ValueError("y_true và pd_pred phải là mảng 1 chiều.")
    if len(y_arr) != len(pd_arr) or len(y_arr) == 0:
        raise ValueError("y_true và pd_pred phải khác rỗng và có cùng độ dài.")
    if not np.isfinite(y_arr).all() or not np.isfinite(pd_arr).all():
        raise ValueError("y_true và pd_pred không được chứa NaN hoặc Inf.")
    if not np.isin(y_arr, [0.0, 1.0]).all():
        raise ValueError("y_true chỉ được chứa nhãn nhị phân 0 và 1.")
    if np.any(pd_arr < 0.0) or np.any(pd_arr > 1.0):
        raise ValueError("pd_pred phải nằm trong đoạn [0, 1].")

    return y_arr, pd_arr


def sorting_smoothing_method(y_true, pd_pred, n=50):
    """Ước lượng xác suất vỡ nợ thực nghiệm bằng Sorting Smoothing (Yeh & Lien 2009).

    Quy trình:
        1. Sắp xếp các mẫu theo PD dự báo tăng dần (dùng mergesort ổn định).
        2. Với mỗi vị trí bên trong i từ n đến N - n - 1 (cửa sổ 2n + 1 mẫu,
           mặc định n = 50 -> cửa sổ 101 mẫu, bỏ 50 mẫu ở mỗi đầu):
               P_i = trung bình(y_sorted[i - n : i + n + 1])

    Trả về:
        (pd_interior, empirical_P): hai mảng 1D float64 cùng độ dài N - 2n.
    """
    y_arr, pd_arr = _validate_pd_inputs(y_true, pd_pred)

    n_half = int(n)
    if n_half < 0:
        raise ValueError("n phải là số nguyên không âm.")

    n_total = len(y_arr)
    if n_total <= 2 * n_half:
        raise ValueError(
            f"Số mẫu ({n_total}) phải lớn hơn 2 * n ({2 * n_half}) để tạo cửa sổ làm mượt."
        )

    # Bước 1: Sắp xếp tăng dần theo PD dự báo bằng sắp xếp ổn định
    sort_order = np.argsort(pd_arr, kind="mergesort")
    pd_sorted = pd_arr[sort_order]
    y_sorted = y_arr[sort_order]

    # Bước 2: Trích xuất các vị trí bên trong (bỏ n mẫu ở đầu và n mẫu ở cuối)
    start_idx = n_half
    end_idx = n_total - n_half
    n_interior = end_idx - start_idx

    pd_interior = pd_sorted[start_idx:end_idx].astype(np.float64, copy=True)
    empirical_P = np.empty(n_interior, dtype=np.float64)

    # Bước 3: Tính trung bình trượt trên cửa sổ [i - n, i + n] cho từng vị trí i
    for offset in range(n_interior):
        center = start_idx + offset
        window_y = y_sorted[center - n_half : center + n_half + 1]
        empirical_P[offset] = float(np.mean(window_y))

    return pd_interior, empirical_P


def compute_reliability_bins(y_true, pd_pred, n_bins=10):
    """Chia PD dự báo thành n_bins khoảng đều trên [0, 1] cho Reliability Diagram."""
    y_arr, pd_arr = _validate_pd_inputs(y_true, pd_pred)
    num_bins = int(n_bins)
    if num_bins <= 0:
        raise ValueError("n_bins phải là số nguyên dương.")

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    rows = []

    for idx in range(num_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])

        # Khoảng cuối cùng bao gồm cả biên phải 1.0
        if idx < num_bins - 1:
            in_bin = (pd_arr >= low) & (pd_arr < high)
        else:
            in_bin = (pd_arr >= low) & (pd_arr <= high)

        count = int(np.sum(in_bin))
        if count > 0:
            mean_pred = float(np.mean(pd_arr[in_bin]))
            empirical_rate = float(np.mean(y_arr[in_bin]))
        else:
            mean_pred = np.nan
            empirical_rate = np.nan

        rows.append(
            {
                "bin_idx": idx,
                "bin_low": low,
                "bin_high": high,
                "count": count,
                "mean_pred_pd": mean_pred,
                "empirical_rate": empirical_rate,
            }
        )

    reliability_df = pd.DataFrame(rows)
    return reliability_df


def evaluate_pd_accuracy(y_true, pd_pred, n=50):
    """Đánh giá độ chính xác của xác suất vỡ nợ PD theo Yeh & Lien (2009).

    Hồi quy tuyến tính OLS:
        P_i = A + B * pd_i
    Mô hình hiệu chỉnh lý tưởng có A = 0, B = 1, R^2 gần 1 và Brier nhỏ.

    Trả về dict chứa các chỉ số tổng hợp cùng mảng đường cong làm mượt và bảng reliability.
    """
    y_arr, pd_arr = _validate_pd_inputs(y_true, pd_pred)

    # Bước 1: Làm mượt Sorting Smoothing để ước lượng PD thực nghiệm P_i
    pd_interior, empirical_P = sorting_smoothing_method(y_arr, pd_arr, n=n)

    # Bước 2: Hồi quy tuyến tính OLS thuần NumPy: P_i = A + B * pd_i
    x_mean = float(np.mean(pd_interior))
    y_mean = float(np.mean(empirical_P))

    x_centered = pd_interior - x_mean
    y_centered = empirical_P - y_mean

    ss_xx = float(np.sum(x_centered * x_centered))
    ss_xy = float(np.sum(x_centered * y_centered))

    if ss_xx > 0.0:
        slope_B = float(ss_xy / ss_xx)
    else:
        slope_B = 0.0
    intercept_A = float(y_mean - slope_B * x_mean)

    # Bước 3: Tính hệ số xác định R^2 trên đường làm mượt
    p_fitted = intercept_A + slope_B * pd_interior
    residuals = empirical_P - p_fitted
    ss_res = float(np.sum(residuals * residuals))
    ss_tot = float(np.sum(y_centered * y_centered))

    if ss_tot > 0.0:
        r2 = float(1.0 - (ss_res / ss_tot))
    else:
        r2 = 0.0

    # Bước 4: Tính Brier score trên toàn bộ tập mẫu gốc và bảng reliability 10 bin
    brier = float(np.mean((pd_arr - y_arr) ** 2))
    reliability_df = compute_reliability_bins(y_arr, pd_arr, n_bins=10)

    result = {
        "r2": r2,
        "intercept_A": intercept_A,
        "slope_B": slope_B,
        "brier": brier,
        "n_total": int(len(y_arr)),
        "n_smoothed": int(len(pd_interior)),
        "n_window": int(2 * int(n) + 1),
        "pd_interior": pd_interior,
        "empirical_P": empirical_P,
        "reliability_df": reliability_df,
    }
    return result


def plot_pd_diagnostics(model_results, save_path):
    """Vẽ hình chẩn đoán chất lượng PD gồm 2 khung (headless, không dùng pyplot).

    Tham số:
        model_results: dict dạng {ten_mo_hinh: ket_qua}, trong đó ket_qua có thể là
            - dict trả về từ evaluate_pd_accuracy(...), hoặc
            - dict chứa {"y_true": ..., "pd_pred": ...} (sẽ tự gọi evaluate_pd_accuracy).
        save_path: đường dẫn tệp ảnh PNG cần lưu.
    """
    if not isinstance(model_results, dict) or len(model_results) == 0:
        raise ValueError("model_results phải là dict khác rỗng ánh xạ tên mô hình -> kết quả.")

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(12.0, 5.2))
    canvas = FigureCanvasAgg(fig)
    ax_smooth = fig.add_subplot(1, 2, 1)
    ax_rel = fig.add_subplot(1, 2, 2)

    # Đường chuẩn lý tưởng y = x trên cả 2 biểu đồ
    ax_smooth.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="black", linewidth=1.2, label="Lý tưởng (y = x)")
    ax_rel.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="black", linewidth=1.2, label="Hiệu chỉnh hoàn hảo")

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

    for idx, (model_name, raw_entry) in enumerate(model_results.items()):
        color = colors[idx % len(colors)]

        if "pd_interior" in raw_entry and "empirical_P" in raw_entry:
            eval_info = raw_entry
        elif "y_true" in raw_entry and "pd_pred" in raw_entry:
            eval_info = evaluate_pd_accuracy(raw_entry["y_true"], raw_entry["pd_pred"])
        else:
            raise ValueError(
                f"Kết quả của '{model_name}' phải từ evaluate_pd_accuracy hoặc chứa y_true/pd_pred."
            )

        pd_int = eval_info["pd_interior"]
        emp_p = eval_info["empirical_P"]
        slope_B = eval_info["slope_B"]
        intercept_A = eval_info["intercept_A"]
        r2 = eval_info["r2"]
        brier = eval_info["brier"]

        # Khung trái: Sorting Smoothing scatter + đường hồi quy OLS
        ax_smooth.scatter(pd_int, emp_p, s=6, alpha=0.25, color=color)

        x_line = np.linspace(float(np.min(pd_int)), float(np.max(pd_int)), 100)
        y_line = intercept_A + slope_B * x_line
        label_smooth = (
            f"{model_name} (R²={r2:.4f}, A={intercept_A:.3f}, B={slope_B:.3f})"
        )
        ax_smooth.plot(x_line, y_line, color=color, linewidth=2.0, label=label_smooth)

        # Khung phải: Reliability Diagram 10 bin đều
        rel_df = eval_info.get("reliability_df")
        if rel_df is not None:
            valid_bins = rel_df[rel_df["count"] > 0]
            label_rel = f"{model_name} (Brier={brier:.4f})"
            ax_rel.plot(
                valid_bins["mean_pred_pd"],
                valid_bins["empirical_rate"],
                marker="o",
                linewidth=1.8,
                color=color,
                label=label_rel,
            )

    ax_smooth.set_title("Sorting Smoothing (Yeh & Lien 2009)")
    ax_smooth.set_xlabel("PD dự báo")
    ax_smooth.set_ylabel("PD thực nghiệm làm mượt (cửa sổ 101)")
    ax_smooth.set_xlim(0.0, 1.0)
    ax_smooth.set_ylim(0.0, 1.0)
    ax_smooth.grid(True, linestyle=":", alpha=0.5)
    ax_smooth.legend(loc="upper left", fontsize=8)

    ax_rel.set_title("Biểu đồ độ tin cậy (Reliability Diagram - 10 bin)")
    ax_rel.set_xlabel("PD dự báo trung bình trong bin")
    ax_rel.set_ylabel("Tỷ lệ vỡ nợ thực tế trong bin")
    ax_rel.set_xlim(0.0, 1.0)
    ax_rel.set_ylim(0.0, 1.0)
    ax_rel.grid(True, linestyle=":", alpha=0.5)
    ax_rel.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    canvas.print_figure(str(out_path), dpi=150, bbox_inches="tight")
    return out_path


# =============================================================================
# 2. R4 — CÔNG BẰNG (LOẠI BỎ BIẾN NHẠY CẢM) & GIẢI THÍCH MLP (GRADIENT * INPUT)
# =============================================================================
def remove_sensitive_features(df, sensitive_cols=SENSITIVE_COLUMNS):
    """Trả về bản sao DataFrame đã loại bỏ các thuộc tính nhạy cảm (SEX, MARRIAGE, AGE).

    Giữ nguyên cột ID, cột nhãn default và tất cả các đặc trưng còn lại.
    Người gọi có thể lưu riêng df["SEX"] trước khi loại bỏ để tính metrics_by_group.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df phải là pandas.DataFrame.")

    cols_to_drop = [col for col in sensitive_cols if col in df.columns]
    cleaned_df = df.drop(columns=cols_to_drop).copy()
    return cleaned_df


def compute_mlp_gradient_input(model, X, target="logit"):
    """Tính ma trận đóng góp Gradient * Input (n_samples, n_features) thuần NumPy cho NumpyMLP.

    Lan truyền ngược giải tích đạo hàm của đầu ra (logit z_L hoặc xác suất p_hat)
    theo đầu vào X qua toàn bộ các tầng của NumpyMLP:
        - Nếu target == "logit": d(z_L)/d(z_L) = 1 (tránh bão hòa sigmoid)
        - Nếu target == "proba": d(p_hat)/d(z_L) = p_hat * (1 - p_hat)
    Sau đó nhân từng phần tử: attribution = (d_out / dX) * X.
    """
    if model.weights_ is None or model.biases_ is None:
        raise RuntimeError("Mô hình NumpyMLP chưa được huấn luyện.")
    if target not in {"logit", "proba"}:
        raise ValueError("target phải là 'logit' hoặc 'proba'.")

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError("X phải là mảng 2D khác rỗng.")
    if X_arr.shape[1] != model.n_features_in_:
        raise ValueError(
            f"Số đặc trưng của X ({X_arr.shape[1]}) không khớp với mô hình ({model.n_features_in_})."
        )
    if not np.isfinite(X_arr).all():
        raise ValueError("X chứa giá trị NaN hoặc Inf.")

    # Bước 1: Lan truyền xuôi để lấy danh sách A_l và Z_l ở mọi tầng
    _, act_deriv = _ACTIVATIONS[model.activation]
    probs, cache = model._forward(X_arr)
    A_list = cache["A"]
    Z_list = cache["Z"]
    num_layers = len(model.weights_)

    # Bước 2: Khởi tạo đạo hàm tại tầng ra Z_L
    if target == "logit":
        grad = np.ones((X_arr.shape[0], 1), dtype=np.float64)
    else:
        p_col = probs.reshape(-1, 1)
        grad = p_col * (1.0 - p_col)

    # Bước 3: Lan truyền ngược từ tầng L-1 về tầng 0 để thu được d(out)/dX
    for layer_idx in range(num_layers - 1, -1, -1):
        W_curr = model.weights_[layer_idx]
        grad = grad @ W_curr.T

        if layer_idx > 0:
            Z_prev = Z_list[layer_idx - 1]
            A_prev = A_list[layer_idx]
            act_slope = act_deriv(Z_prev, a=A_prev)
            grad = grad * act_slope

    # Bước 4: Nhân gradient theo đầu vào với chính giá trị đầu vào X
    attributions = grad * X_arr
    return attributions


def explain_mlp_gradient_input(model, X, feature_names, top_k=3, target="logit"):
    """Giải thích top-k đặc trưng ảnh hưởng mạnh nhất cho từng mẫu bằng Gradient * Input.

    Trả về DataFrame gồm các cột:
        [sample_idx, rank, feature, value, attribution, direction]
    được sắp xếp giảm dần theo |attribution| trong từng mẫu.
    """
    feature_list = list(feature_names)
    attributions = compute_mlp_gradient_input(model, X, target=target)
    X_arr = np.asarray(X, dtype=np.float64)

    n_samples, n_features = X_arr.shape
    if len(feature_list) != n_features:
        raise ValueError(
            f"Độ dài feature_names ({len(feature_list)}) không khớp số cột X ({n_features})."
        )

    k = int(top_k)
    if k <= 0:
        raise ValueError("top_k phải là số nguyên dương.")
    k = min(k, n_features)

    rows = []
    for sample_idx in range(n_samples):
        sample_attr = attributions[sample_idx]
        sample_vals = X_arr[sample_idx]

        # Sắp xếp giảm dần theo trị tuyệt đối |attribution|
        abs_attr = np.abs(sample_attr)
        top_indices = np.argsort(-abs_attr, kind="mergesort")[:k]

        for rank_idx, feat_idx in enumerate(top_indices, start=1):
            attr_val = float(sample_attr[feat_idx])
            feat_val = float(sample_vals[feat_idx])
            direction = "tang_rui_ro" if attr_val >= 0.0 else "giam_rui_ro"

            rows.append(
                {
                    "sample_idx": sample_idx,
                    "rank": rank_idx,
                    "feature": feature_list[feat_idx],
                    "value": feat_val,
                    "attribution": attr_val,
                    "direction": direction,
                }
            )

    explanation_df = pd.DataFrame(
        rows,
        columns=["sample_idx", "rank", "feature", "value", "attribution", "direction"],
    )
    return explanation_df


def top_risk_explanations(model, X, ids, feature_names, top_n=5, top_k=3, target="logit"):
    """Chọn top_n khách hàng có PD dự báo cao nhất và giải thích top_k yếu tố rủi ro từ MLP."""
    X_arr = np.asarray(X, dtype=np.float64)
    ids_arr = np.asarray(ids)

    if ids_arr.ndim != 1 or len(ids_arr) != X_arr.shape[0]:
        raise ValueError("ids phải là mảng 1D có cùng số mẫu với X.")

    n_select = int(top_n)
    if n_select <= 0:
        raise ValueError("top_n phải là số nguyên dương.")
    n_select = min(n_select, X_arr.shape[0])

    # Bước 1: Dự báo PD và chọn top_n khách hàng có PD cao nhất
    pd_pred = model.predict_proba(X_arr)
    risk_order = np.argsort(-pd_pred, kind="mergesort")[:n_select]

    X_top = X_arr[risk_order]
    ids_top = ids_arr[risk_order]
    pd_top = pd_pred[risk_order]

    # Bước 2: Giải thích Gradient * Input cho nhóm khách hàng rủi ro cao nhất
    raw_expl = explain_mlp_gradient_input(
        model=model,
        X=X_top,
        feature_names=feature_names,
        top_k=top_k,
        target=target,
    )

    # Bước 3: Gắn mã khách hàng, thứ hạng rủi ro và PD dự báo
    enriched_rows = []
    for _, row in raw_expl.iterrows():
        local_idx = int(row["sample_idx"])
        enriched_rows.append(
            {
                "customer_rank": local_idx + 1,
                "customer_id": int(ids_top[local_idx]),
                "pd_pred": float(pd_top[local_idx]),
                "feature_rank": int(row["rank"]),
                "feature": row["feature"],
                "value": float(row["value"]),
                "attribution": float(row["attribution"]),
                "direction": row["direction"],
            }
        )

    result_df = pd.DataFrame(
        enriched_rows,
        columns=[
            "customer_rank",
            "customer_id",
            "pd_pred",
            "feature_rank",
            "feature",
            "value",
            "attribution",
            "direction",
        ],
    )
    return result_df


# =============================================================================
# 3. CHẠY KIỂM CHỨNG NHANH TRÊN TẬP VAL (TUYỆT ĐỐI KHÔNG ĐỌC TEST)
# =============================================================================
if __name__ == "__main__":
    from src.data_prep import load_split
    from src.mlp import NumpyMLP

    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "data" / "processed"

    # Tải tập Train và Val baseline (không bao giờ đọc test.csv)
    train_npz = np.load(processed_dir / "train_baseline.npz", allow_pickle=False)
    val_npz = np.load(processed_dir / "val_baseline.npz", allow_pickle=False)

    X_train = train_npz["X"]
    y_train = train_npz["y"]
    X_val = val_npz["X"]
    y_val = val_npz["y"]
    ids_val = val_npz["ids"]
    feature_names = val_npz["feature_names"].tolist()

    # Huấn luyện nhanh NumpyMLP trên Train với Early Stopping trên Val
    mlp_model = NumpyMLP(
        hidden_sizes=(32, 16),
        activation="relu",
        init="he",
        lr=0.05,
        l2=1e-3,
        batch_size=256,
        epochs=25,
        optimizer="momentum",
        momentum=0.9,
        early_stopping=True,
        patience=5,
        seed=2033,
    )
    mlp_model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    pd_val = mlp_model.predict_proba(X_val)

    # --- Kiểm chứng R2: Sorting Smoothing & PD Accuracy trên Val ---
    r2_res = evaluate_pd_accuracy(y_val, pd_val, n=50)
    print("=== R2: ĐÁNH GIÁ CHẤT LƯỢNG PD TRÊN TẬP VAL (SORTING SMOOTHING, n=50) ===")
    print(
        f"n_total={r2_res['n_total']} | n_smoothed={r2_res['n_smoothed']} | "
        f"window={r2_res['n_window']}"
    )
    print(
        f"R^2 = {r2_res['r2']:.4f} | Intercept A = {r2_res['intercept_A']:.4f} | "
        f"Slope B = {r2_res['slope_B']:.4f} | Brier = {r2_res['brier']:.4f}"
    )

    fig_path = project_root / "results" / "figures" / "r2_pd_val_check.png"
    saved_path = plot_pd_diagnostics({"NumpyMLP (32,16)": r2_res}, fig_path)
    print(f"Đã lưu biểu đồ chẩn đoán PD tại: {saved_path}")

    # --- Kiểm chứng R4: Loại bỏ biến nhạy cảm & Giải thích Gradient * Input ---
    val_df = load_split("val", processed_dir)
    val_no_sens = remove_sensitive_features(val_df)
    print("\n=== R4: KIỂM TRA LOẠI BỎ THUỘC TÍNH NHẠY CẢM ===")
    print(
        f"Số cột Val ban đầu: {val_df.shape[1]} -> Sau khi bỏ {SENSITIVE_COLUMNS}: "
        f"{val_no_sens.shape[1]}"
    )

    top_expl_df = top_risk_explanations(
        model=mlp_model,
        X=X_val,
        ids=ids_val,
        feature_names=feature_names,
        top_n=5,
        top_k=3,
    )
    print("\n=== R4: TOP 5 KHÁCH HÀNG RỦI RO CAO NHẤT TRÊN VAL (GRADIENT * INPUT) ===")
    print(top_expl_df.to_string(index=False))
