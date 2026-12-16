# Công dụng: Đối chiếu tính tay Logistic, PLA, MLP, PCA và LDA.
# Hoạt động: Chọn sáu mẫu theo seed, tính từng bước và kiểm tra với thuật toán đã cài.

"""Kiểm chứng tính tay B7.1 GD/PLA, B7.2 MLP và B7.3 PCA/LDA 6x2.

Tái sử dụng trực tiếp các hàm và lớp chuẩn của dự án:
- `fisher_score`, `NumpyPCA`, `NumpyLDA` từ `src.features`
- `sigmoid` từ `src.mlp`
- `FEATURE_COLUMNS`, `TARGET`, `load_split` từ `src.data_prep`

Tất cả phép tính được viết tường minh từng bước (float64) và in làm tròn 4 chữ số
thập phân để đối chiếu trực tiếp với bài tính tay (sai khác yêu cầu <= 1e-4).
"""

from pathlib import Path

import numpy as np

from src.data_prep import FEATURE_COLUMNS, TARGET, load_split
from src.features import NumpyLDA, NumpyPCA, fisher_score
from src.mlp import sigmoid


def verify_b7_1_linear(X_6x2, y_6):
    """One unregularized GD step (eta=.1) and one fixed PLA pass (eta=1)."""
    from src.optim_linear import LogisticRegression, loss_gradient
    from src.perceptron import Perceptron

    X = np.asarray(X_6x2, dtype=np.float64)
    y = np.asarray(y_6, dtype=np.float64)
    if X.shape != (6, 2) or y.shape != (6,) or not np.isin(y, [0, 1]).all() or not np.isfinite(X).all():
        raise ValueError("B7.1 requires finite 6x2 inputs and six 0/1 labels.")
    augmented = np.column_stack([X, np.ones(6)])
    gradient = augmented.T @ (np.full(6, .5) - y) / 6
    updated = -.1 * gradient
    after = sigmoid(augmented @ updated)
    loss_after = float(np.mean(np.logaddexp(0, augmented @ updated) - y * (augmented @ updated)))
    model = LogisticRegression(optimizer="gd", learning_rate=.1, l2=0, max_epochs=1).fit(X, y)
    np.testing.assert_allclose(np.r_[model.coef_, model.intercept_], updated, atol=1e-14)
    loss, gw, gb = loss_gradient(X, y, np.zeros(2), 0., 0.)
    np.testing.assert_allclose(np.r_[gw, gb], gradient, atol=1e-14)
    weights, steps = np.zeros(3), []
    for i, (x, label) in enumerate(zip(augmented, 2*y-1)):
        decision = float(x @ weights)
        update = label * decision <= 0
        if update:
            weights += label * x
        steps.append(dict(step=i+1, label=int(label), decision=decision,
                          signed_margin=float(label*decision), updated=bool(update),
                          w1=float(weights[0]), w2=float(weights[1]), bias=float(weights[2])))
    pla = Perceptron(max_epochs=1, shuffle=False).fit(X, 2*y-1)
    np.testing.assert_allclose(np.r_[pla.coef_, pla.intercept_], weights, atol=1e-14)
    return dict(gd=dict(predictions_before=[.5]*6, loss_before=float(loss),
                        gradient=gradient.tolist(), parameters_after=updated.tolist(),
                        predictions_after=after.tolist(), loss_after=loss_after, learning_rate=.1),
                pla_steps=steps, pla_parameters_after=weights.tolist(),
                verified_against_implementations=True)


# =============================================================================
# 1. CHỌN 6 MẪU VÀ 2 ĐẶC TRƯNG CHUẨN HÓA THEO QUY TẮC B7 (SEED = 2033)
# =============================================================================
def select_b7_samples(train_df, seed=2033):
    """Chọn đúng 6 mẫu (3 dương, 3 âm, xen kẽ +, -, +, -, +, -) và 2 đặc trưng Fisher cao nhất.

    Quy trình (theo trang 8 PDF & KE_HOACH mục 5.6):
        1. Dùng `np.random.default_rng(seed)` lấy không hoàn lại 3 chỉ số lớp 1 và
           3 chỉ số lớp 0 theo đúng thứ tự hiện hành của `train_df`.
        2. Xen kẽ thứ tự mẫu: +, -, +, -, +, -.
        3. Tính `fisher_score` trên toàn bộ `FEATURE_COLUMNS` của `train_df`,
           chọn 2 đặc trưng có Fisher lớn nhất.
        4. Chuẩn hóa z-score 2 đặc trưng theo mean và std (ddof=0) của toàn tập Train.

    Trả về:
        (ids_6, feature_names_2, X_6x2, y_6)
    """
    y_all = train_df[TARGET].to_numpy(dtype=np.int64)
    ids_all = train_df["ID"].to_numpy(dtype=np.int64)

    # Bước 1: Chọn 3 mẫu dương (default == 1) và 3 mẫu âm (default == 0) không hoàn lại
    rng = np.random.default_rng(seed)
    pos_indices = np.flatnonzero(y_all == 1)
    neg_indices = np.flatnonzero(y_all == 0)

    if len(pos_indices) < 3 or len(neg_indices) < 3:
        raise ValueError("train_df phải có ít nhất 3 mẫu dương và 3 mẫu âm.")

    pos_pick = rng.choice(pos_indices, size=3, replace=False)
    neg_pick = rng.choice(neg_indices, size=3, replace=False)

    # Bước 2: Xen kẽ thứ tự +, -, +, -, +, -
    selected_indices = []
    for k in range(3):
        selected_indices.append(int(pos_pick[k]))
        selected_indices.append(int(neg_pick[k]))
    selected_indices = np.array(selected_indices, dtype=np.int64)

    # Bước 3: Xếp hạng toàn bộ 23 đặc trưng gốc theo Fisher score trên Train
    fisher_scores = []
    for col in FEATURE_COLUMNS:
        score = fisher_score(train_df[col], y_all)
        fisher_scores.append((col, score))

    fisher_scores.sort(key=lambda item: item[1], reverse=True)
    feature_names_2 = [fisher_scores[0][0], fisher_scores[1][0]]

    # Bước 4: Chuẩn hóa z-score bằng mean và std (ddof=0) của tập Train
    X_train_2 = train_df[feature_names_2].to_numpy(dtype=np.float64)
    train_mean = X_train_2.mean(axis=0)
    train_std = X_train_2.std(axis=0, ddof=0)
    safe_std = np.where(train_std > 0.0, train_std, 1.0)

    X_6_raw = X_train_2[selected_indices]
    X_6x2 = (X_6_raw - train_mean) / safe_std

    ids_6 = ids_all[selected_indices]
    y_6 = y_all[selected_indices]

    return ids_6, feature_names_2, X_6x2, y_6


# =============================================================================
# 2. B7.2 — KIỂM CHỨNG TÍNH TAY MLP 2-2-1 (1 BƯỚC FORWARD + BACKWARD + FD CHECK)
# =============================================================================
def _mlp_2_2_1_loss(x, y, W1, b1, w2, b2):
    """Hàm phụ tính mất mát BCE đơn mẫu cho mạng 2-2-1 dùng sigmoid ở cả 2 tầng."""
    z1 = W1 @ x + b1
    a1 = sigmoid(z1)
    z2 = float(np.dot(w2, a1) + b2)
    y_hat = float(sigmoid(z2))
    loss = float(-(y * np.log(y_hat) + (1.0 - y) * np.log(1.0 - y_hat)))
    return loss


def verify_b7_2_mlp(X_6x2, y_6, eps=1e-5):
    """Kiểm chứng từng bước B7.2 cho mạng MLP 2-2-1 trên mẫu đầu tiên (X_6x2[0], y_6[0]).

    Quy ước trọng số (KE_HOACH mục 5.6):
        - W1 có 2 hàng: hàng 0 = (0.2, -0.3) cho nơ-ron ẩn 1,
                        hàng 1 = (0.4,  0.1) cho nơ-ron ẩn 2.
          Với vector cột x = (x1, x2)^T: z1 = W1 @ x + b1.
        - b1 = (0, 0), w2 = (0.5, -0.6), b2 = 0, lr = 0.5.
        - Hàm kích hoạt: sigmoid ở cả tầng ẩn và tầng ra; mất mát: BCE không L2.
        - Kiểm tra đạo hàm bằng sai phân hữu hạn trung tâm (eps=1e-5) tại W1[0, 0].
    """
    X_arr = np.asarray(X_6x2, dtype=np.float64)
    y_arr = np.asarray(y_6, dtype=np.float64)

    x = X_arr[0].copy()
    y = float(y_arr[0])

    # Khởi tạo tham số đúng theo đề bài B7.2
    W1 = np.array([[0.2, -0.3], [0.4, 0.1]], dtype=np.float64)
    b1 = np.array([0.0, 0.0], dtype=np.float64)
    w2 = np.array([0.5, -0.6], dtype=np.float64)
    b2 = 0.0
    lr = 0.5

    # --- Bước 1: Lan truyền xuôi (Forward) trước cập nhật ---
    z1 = W1 @ x + b1
    a1 = sigmoid(z1)
    z2 = float(np.dot(w2, a1) + b2)
    y_hat = float(sigmoid(z2))
    loss_before = float(-(y * np.log(y_hat) + (1.0 - y) * np.log(1.0 - y_hat)))

    # --- Bước 2: Lan truyền ngược (Backward - quy tắc dây chuyền) ---
    # Tầng ra (sigmoid + BCE rút gọn): dL/dz2 = y_hat - y
    dL_dz2 = float(y_hat - y)
    dL_dw2 = dL_dz2 * a1
    dL_db2 = dL_dz2

    # Tầng ẩn: dL/dz1 = (dL/dz2 * w2) * (a1 * (1 - a1))
    dL_da1 = dL_dz2 * w2
    da1_dz1 = a1 * (1.0 - a1)
    dL_dz1 = dL_da1 * da1_dz1

    # Gradient theo W1 (tích ngoài dL/dz1 và x^T) và b1
    dL_dW1 = np.outer(dL_dz1, x)
    dL_db1 = dL_dz1.copy()

    # --- Bước 3: Cập nhật tham số bằng Gradient Descent (lr = 0.5) ---
    W1_new = W1 - lr * dL_dW1
    b1_new = b1 - lr * dL_db1
    w2_new = w2 - lr * dL_dw2
    b2_new = float(b2 - lr * dL_db2)

    # --- Bước 4: Lan truyền xuôi sau cập nhật để kiểm tra loss giảm ---
    z1_new = W1_new @ x + b1_new
    a1_new = sigmoid(z1_new)
    z2_new = float(np.dot(w2_new, a1_new) + b2_new)
    y_hat_new = float(sigmoid(z2_new))
    loss_after = float(-(y * np.log(y_hat_new) + (1.0 - y) * np.log(1.0 - y_hat_new)))

    # --- Bước 5: Kiểm tra sai phân hữu hạn trung tâm trên phần tử W1[0, 0] ---
    W1_plus = W1.copy()
    W1_plus[0, 0] = W1_plus[0, 0] + eps
    loss_plus = _mlp_2_2_1_loss(x, y, W1_plus, b1, w2, b2)

    W1_minus = W1.copy()
    W1_minus[0, 0] = W1_minus[0, 0] - eps
    loss_minus = _mlp_2_2_1_loss(x, y, W1_minus, b1, w2, b2)

    fd_grad_W1_00 = float((loss_plus - loss_minus) / (2.0 * eps))
    analytic_grad_W1_00 = float(dL_dW1[0, 0])
    fd_abs_diff = float(abs(analytic_grad_W1_00 - fd_grad_W1_00))

    if fd_abs_diff > 1e-6:
        raise AssertionError(
            f"Sai số sai phân hữu hạn tại W1[0, 0] vượt ngưỡng 1e-6: {fd_abs_diff:.3e}"
        )

    return {
        "x": x,
        "y": y,
        "lr": lr,
        "W1": W1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "z1": z1,
        "a1": a1,
        "z2": z2,
        "y_hat": y_hat,
        "loss_before": loss_before,
        "dL_dz2": dL_dz2,
        "dL_dw2": dL_dw2,
        "dL_db2": dL_db2,
        "dL_dz1": dL_dz1,
        "dL_dW1": dL_dW1,
        "dL_db1": dL_db1,
        "W1_new": W1_new,
        "b1_new": b1_new,
        "w2_new": w2_new,
        "b2_new": b2_new,
        "z1_new": z1_new,
        "a1_new": a1_new,
        "z2_new": z2_new,
        "y_hat_new": y_hat_new,
        "loss_after": loss_after,
        "fd_eps": float(eps),
        "analytic_grad_W1_00": analytic_grad_W1_00,
        "fd_grad_W1_00": fd_grad_W1_00,
        "fd_abs_diff": fd_abs_diff,
    }


# =============================================================================
# 3. B7.3 — KIỂM CHỨNG TÍNH TAY PCA VÀ FISHER LDA TRÊN MA TRẬN 6x2
# =============================================================================
def verify_b7_3_pca_lda(X_6x2, y_6):
    """Kiểm chứng từng bước B7.3 (PCA và Fisher LDA) bằng NumpyPCA & NumpyLDA của dự án."""
    X_arr = np.asarray(X_6x2, dtype=np.float64)
    y_arr = np.asarray(y_6, dtype=np.int64)
    n_samples = X_arr.shape[0]

    # --- Phần A: PCA trên ma trận 6x2 (không chuẩn hóa lại vì đã z-score theo Train) ---
    pca = NumpyPCA(n_components=None, standardize=False)
    pca.fit(X_arr)

    X_centered = X_arr - pca.mean_
    cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)
    Z_pca = pca.transform(X_arr)
    first_sample_proj = Z_pca[0]

    pca_result = {
        "mean": pca.mean_.copy(),
        "cov": cov_matrix,
        "eigenvalues": pca.eigenvalues_.copy(),
        "eigenvectors": pca.components_.copy(),  # mỗi hàng là 1 véc tơ riêng đơn vị
        "explained_variance_ratio": pca.explained_variance_ratio_.copy(),
        "projected_all": Z_pca,
        "projected_first": first_sample_proj.copy(),
    }

    # --- Phần B: Fisher LDA 2 lớp trên ma trận 6x2 ---
    lda = NumpyLDA(reg=0.0)
    lda.fit(X_arr, y_arr)

    X0 = X_arr[y_arr == 0]
    X1 = X_arr[y_arr == 1]
    diff_0 = X0 - lda.mean_0_
    diff_1 = X1 - lda.mean_1_
    S_W = (diff_0.T @ diff_0) + (diff_1.T @ diff_1)
    det_SW = float(np.linalg.det(S_W))
    is_singular = abs(det_SW) < 1e-12

    projections_all = lda.transform(X_arr).ravel()

    lda_result = {
        "m0": lda.mean_0_.copy(),
        "m1": lda.mean_1_.copy(),
        "S_W": S_W,
        "det_S_W": det_SW,
        "is_singular": is_singular,
        "w": lda.w_.copy(),
        "projections": projections_all,
    }

    return {"pca": pca_result, "lda": lda_result}


def _fmt_vec(vec):
    """Định dạng vector 1D làm tròn 4 chữ số thập phân."""
    parts = [f"{float(val):.4f}" for val in vec]
    return "[" + ", ".join(parts) + "]"


def _fmt_mat(mat):
    """Định dạng ma trận 2D làm tròn 4 chữ số thập phân."""
    rows = [_fmt_vec(row) for row in mat]
    return "[" + "; ".join(rows) + "]"


# =============================================================================
# 4. CHẠY IN KẾT QUẢ ĐỐI CHIẾU 4 CHỮ SỐ THẬP PHÂN CHO B7.2 & B7.3
# =============================================================================
if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "data" / "processed"
    train_df = load_split("train", processed_dir)

    ids_6, feature_names_2, X_6x2, y_6 = select_b7_samples(train_df, seed=2033)

    print("=== B7: 6 MẪU ĐƯỢC CHỌN (SEED=2033, XEN KẼ +, -, +, -, +, -) ===")
    print(f"2 đặc trưng Fisher cao nhất (Train): {feature_names_2}")
    print(f"{'STT':<4} {'ID':<8} {'y':<3} {feature_names_2[0]:>12} {feature_names_2[1]:>12}")
    for idx in range(len(ids_6)):
        print(
            f"{idx + 1:<4} {int(ids_6[idx]):<8} {int(y_6[idx]):<3} "
            f"{X_6x2[idx, 0]:>12.4f} {X_6x2[idx, 1]:>12.4f}"
        )

    b71 = verify_b7_1_linear(X_6x2, y_6)
    print("\n=== B7.1: LOGISTIC GD (eta=0.1, BCE không L2) VÀ PLA (eta=1) ===")
    print(f"J trước = {b71['gd']['loss_before']:.4f}; gradient = {_fmt_vec(b71['gd']['gradient'])}")
    print(f"[w1,w2,b] sau = {_fmt_vec(b71['gd']['parameters_after'])}; J sau = {b71['gd']['loss_after']:.4f}")
    for step in b71["pla_steps"]:
        print(f"Bước {step['step']}: g={step['decision']:.4f}, y*g={step['signed_margin']:.4f}, "
              f"cập nhật={step['updated']}, w=[{step['w1']:.4f}, {step['w2']:.4f}], b={step['bias']:.4f}")

    # --- B7.2: MLP 2-2-1 ---
    b72 = verify_b7_2_mlp(X_6x2, y_6, eps=1e-5)
    print("\n=== B7.2: KIỂM CHỨNG TÍNH TAY MLP 2-2-1 (MẪU ĐẦU TIÊN) ===")
    print(f"x = {_fmt_vec(b72['x'])}, y = {int(b72['y'])}, lr = {b72['lr']:.4f}")
    print(f"Forward trước cập nhật:")
    print(f"  z1          = {_fmt_vec(b72['z1'])}")
    print(f"  a1          = {_fmt_vec(b72['a1'])}")
    print(f"  z2          = {b72['z2']:.4f}")
    print(f"  y_hat       = {b72['y_hat']:.4f}")
    print(f"  loss_before = {b72['loss_before']:.4f}")
    print(f"Backward (Gradient):")
    print(f"  dL/dz2      = {b72['dL_dz2']:.4f}")
    print(f"  dL/dw2      = {_fmt_vec(b72['dL_dw2'])}")
    print(f"  dL/db2      = {b72['dL_db2']:.4f}")
    print(f"  dL/dz1      = {_fmt_vec(b72['dL_dz1'])}")
    print(f"  dL/dW1      = {_fmt_mat(b72['dL_dW1'])}")
    print(f"  dL/db1      = {_fmt_vec(b72['dL_db1'])}")
    print(f"Tham số sau cập nhật (lr = {b72['lr']:.4f}):")
    print(f"  W1_new      = {_fmt_mat(b72['W1_new'])}")
    print(f"  b1_new      = {_fmt_vec(b72['b1_new'])}")
    print(f"  w2_new      = {_fmt_vec(b72['w2_new'])}")
    print(f"  b2_new      = {b72['b2_new']:.4f}")
    print(f"Forward sau cập nhật:")
    print(f"  y_hat_new   = {b72['y_hat_new']:.4f}")
    print(f"  loss_after  = {b72['loss_after']:.4f} (giảm {b72['loss_before'] - b72['loss_after']:.4f})")
    print(f"Kiểm tra sai phân hữu hạn tại W1[0, 0] (eps={b72['fd_eps']:.0e}):")
    print(
        f"  analytic = {b72['analytic_grad_W1_00']:.8f} | "
        f"numeric = {b72['fd_grad_W1_00']:.8f} | "
        f"|diff| = {b72['fd_abs_diff']:.3e} (<= 1e-6: ĐẠT)"
    )

    # --- B7.3: PCA & LDA ---
    b73 = verify_b7_3_pca_lda(X_6x2, y_6)
    pca_res = b73["pca"]
    lda_res = b73["lda"]

    print("\n=== B7.3A: KIỂM CHỨNG TÍNH TAY PCA TRÊN MA TRẬN 6x2 ===")
    print(f"  mean (6 mẫu)             = {_fmt_vec(pca_res['mean'])}")
    print(f"  cov (chia n-1 = 5)       = {_fmt_mat(pca_res['cov'])}")
    print(f"  eigenvalues (lambda)     = {_fmt_vec(pca_res['eigenvalues'])}")
    print(f"  eigenvector PC1 (v1)     = {_fmt_vec(pca_res['eigenvectors'][0])}")
    print(f"  eigenvector PC2 (v2)     = {_fmt_vec(pca_res['eigenvectors'][1])}")
    print(f"  explained_variance_ratio = {_fmt_vec(pca_res['explained_variance_ratio'])}")
    print(f"  tọa độ chiếu mẫu đầu     = {_fmt_vec(pca_res['projected_first'])}")

    print("\n=== B7.3B: KIỂM CHỨNG TÍNH TAY FISHER LDA TRÊN MA TRẬN 6x2 ===")
    print(f"  m0 (lớp 0 - không vỡ nợ) = {_fmt_vec(lda_res['m0'])}")
    print(f"  m1 (lớp 1 - vỡ nợ)       = {_fmt_vec(lda_res['m1'])}")
    print(f"  S_W                      = {_fmt_mat(lda_res['S_W'])}")
    print(f"  det(S_W)                 = {lda_res['det_S_W']:.4f} (suy biến: {lda_res['is_singular']})")
    print(f"  hướng đơn vị w           = {_fmt_vec(lda_res['w'])}")
    print(f"  tọa độ chiếu 6 mẫu (z)   = {_fmt_vec(lda_res['projections'])}")
