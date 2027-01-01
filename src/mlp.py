# Công dụng: Tự cài đặt mạng neural nhiều lớp bằng NumPy.
# Hoạt động: Lan truyền thuận/ngược theo batch, tối ưu SGD/Momentum và kiểm tra gradient.

"""Multi-Layer Perceptron (MLP) tự cài đặt bằng thuần NumPy (float64).

Triển khai khối B5 cho bài toán Dự báo vỡ nợ thẻ tín dụng (Nhóm G=7, SEED=2033):
- Hỗ trợ nhiều tầng ẩn với các hàm kích hoạt: sigmoid, tanh, relu.
- Khởi tạo trọng số: zeros/constant (minh họa lỗi đối xứng), xavier, he.
- Hàm mục tiêu: BCE trung bình tại tầng ra sigmoid + L2 chỉ phạt ma trận trọng số W_l
  (KHÔNG bao giờ phạt bias b_l):
      J = BCE_mean + (l2 / 2) * sum_l ||W_l||_F^2
- Lan truyền ngược tường minh theo 4 bước BP1-BP4, không dùng autograd.
- Tối ưu hóa mini-batch SGD và SGD + Momentum, hỗ trợ Early Stopping trên tập Val.
- Kiểm tra đạo hàm bằng sai phân hữu hạn trung tâm (central finite difference).
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd


# =============================================================================
# 1. CÁC HÀM KÍCH HOẠT VÀ ĐẠO HÀM (PURE NUMPY FLOAT64)
# =============================================================================
def sigmoid(z):
    """Hàm sigmoid ổn định số học (tránh tràn số exp khi |z| lớn)."""
    z_arr = np.asarray(z, dtype=np.float64)
    abs_z = np.abs(z_arr)
    exp_neg_abs = np.exp(-abs_z)
    pos_branch = 1.0 / (1.0 + exp_neg_abs)
    neg_branch = exp_neg_abs / (1.0 + exp_neg_abs)
    return np.where(z_arr >= 0.0, pos_branch, neg_branch)


def sigmoid_derivative(z, a=None):
    """Đạo hàm sigmoid'(z) = a * (1 - a) với a = sigmoid(z)."""
    if a is None:
        a = sigmoid(z)
    return a * (1.0 - a)


def tanh(z):
    """Hàm kích hoạt tanh trên float64."""
    z_arr = np.asarray(z, dtype=np.float64)
    return np.tanh(z_arr)


def tanh_derivative(z, a=None):
    """Đạo hàm tanh'(z) = 1 - tanh(z)^2."""
    if a is None:
        a = tanh(z)
    return 1.0 - a * a


def relu(z):
    """Hàm kích hoạt ReLU(z) = max(0, z)."""
    z_arr = np.asarray(z, dtype=np.float64)
    return np.maximum(0.0, z_arr)


def relu_derivative(z, a=None):
    """Đạo hàm ReLU'(z) = 1 nếu z > 0, ngược lại 0."""
    z_arr = np.asarray(z, dtype=np.float64)
    return (z_arr > 0.0).astype(np.float64)


_ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
    "relu": (relu, relu_derivative),
}


# =============================================================================
# 2. HÀM KIỂM TRA DỮ LIỆU ĐẦU VÀO
# =============================================================================
def _validate_X(X):
    """Chuyển X sang float64 liên tục 2D và kiểm tra tính hữu hạn."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("X phải là mảng 2D khác rỗng có dạng (n_samples, n_features).")
    if not np.isfinite(X_arr).all():
        raise ValueError("X chứa giá trị NaN hoặc Inf.")
    return np.ascontiguousarray(X_arr)


def _validate_xy(X, y):
    """Kiểm tra cặp (X, y) với nhãn nhị phân 0/1."""
    X_arr = _validate_X(X)
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError("y phải là mảng 1D có cùng số mẫu với X.")
    if not np.isfinite(y_arr).all() or not np.isin(y_arr, [0.0, 1.0]).all():
        raise ValueError("y chỉ được chứa nhãn nhị phân 0 và 1.")
    return X_arr, y_arr


# =============================================================================
# 3. LỚP MÔ HÌNH NUMPY MLP
# =============================================================================
class NumpyMLP:
    """Mạng nơ-ron đa tầng (MLP) phân loại nhị phân cài đặt thuần NumPy.

    Hợp đồng API (KE_HOACH mục 10.5):
    - fit(X, y, X_val=None, y_val=None) -> self
    - predict_proba(X) -> mảng 1D float64 dạng (n,) trong [0, 1] (PD lớp 1)
    - predict(X, threshold=0.5) -> mảng 1D int {0, 1} theo (predict_proba >= threshold)
    """

    def __init__(
        self,
        hidden_sizes=(32,),
        activation="relu",
        init="he",
        lr=0.05,
        l2=1e-4,
        batch_size=256,
        epochs=30,
        optimizer="momentum",
        momentum=0.9,
        early_stopping=False,
        patience=5,
        seed=2033,
    ):
        # Kiểm tra cấu trúc tầng ẩn
        hidden_tuple = tuple(int(h) for h in hidden_sizes)
        if len(hidden_tuple) == 0 or any(h <= 0 for h in hidden_tuple):
            raise ValueError("hidden_sizes phải gồm ít nhất 1 số nguyên dương.")

        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation không hợp lệ: {activation}. Chọn trong {list(_ACTIVATIONS)}.")

        if init not in {"zeros", "constant", "xavier", "he"}:
            raise ValueError(f"init không hợp lệ: {init}. Chọn zeros, constant, xavier hoặc he.")

        if optimizer not in {"sgd", "momentum"}:
            raise ValueError(f"optimizer không hợp lệ: {optimizer}. Chọn sgd hoặc momentum.")

        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr phải là số dương hữu hạn.")
        if not np.isfinite(l2) or l2 < 0.0:
            raise ValueError("l2 phải là số không âm hữu hạn.")
        if not np.isfinite(momentum) or not (0.0 <= momentum < 1.0):
            raise ValueError("momentum phải nằm trong [0, 1).")
        if int(batch_size) <= 0 or int(epochs) <= 0 or int(patience) <= 0:
            raise ValueError("batch_size, epochs và patience phải là số nguyên dương.")

        self.hidden_sizes = hidden_tuple
        self.activation = activation
        self.init = init
        self.lr = float(lr)
        self.l2 = float(l2)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.optimizer = optimizer
        self.momentum = float(momentum)
        self.early_stopping = bool(early_stopping)
        self.patience = int(patience)
        self.seed = int(seed)

        self._act_fn, self._act_deriv = _ACTIVATIONS[self.activation]

        # Trạng thái được gán sau khi khởi tạo / huấn luyện
        self.weights_ = None
        self.biases_ = None
        self.n_features_in_ = None
        self.history_ = []
        self.best_epoch_ = None
        self.best_val_loss_ = None
        self.status_ = None

    def _init_params(self, input_dim):
        """Khởi tạo danh sách ma trận trọng số W_l và vector bias b_l."""
        rng = np.random.default_rng(self.seed)
        layer_dims = [int(input_dim)] + list(self.hidden_sizes) + [1]

        weights = []
        biases = []
        num_layers = len(layer_dims) - 1

        for layer_idx in range(num_layers):
            fan_in = layer_dims[layer_idx]
            fan_out = layer_dims[layer_idx + 1]

            if self.init == "zeros":
                # Toàn 0: các nơ-ron đối xứng hoàn toàn, không học được biểu diễn đa dạng
                W = np.zeros((fan_in, fan_out), dtype=np.float64)
            elif self.init == "constant":
                # Hằng số dương giống nhau: vẫn giữ tính đối xứng giữa các nơ-ron
                W = np.full((fan_in, fan_out), 0.1, dtype=np.float64)
            elif self.init == "xavier":
                # Glorot/Xavier normal: phù hợp với sigmoid và tanh
                std = np.sqrt(2.0 / (fan_in + fan_out))
                W = rng.normal(loc=0.0, scale=std, size=(fan_in, fan_out))
                W = W.astype(np.float64)
            else:
                # He normal: phù hợp với ReLU để giữ phương sai kích hoạt ổn định
                std = np.sqrt(2.0 / fan_in)
                W = rng.normal(loc=0.0, scale=std, size=(fan_in, fan_out))
                W = W.astype(np.float64)

            b = np.zeros(fan_out, dtype=np.float64)
            weights.append(W)
            biases.append(b)

        self.weights_ = weights
        self.biases_ = biases
        self.n_features_in_ = int(input_dim)

    def _forward(self, X):
        """Lan truyền xuôi qua toàn bộ các tầng.

        Trả về:
        - probs: mảng 1D float64 dạng (n,) là xác suất vỡ nợ lớp 1.
        - cache: dict chứa danh sách A = [A_0, ..., A_L] và Z = [Z_1, ..., Z_L].
        """
        A_list = [X]
        Z_list = []

        A_curr = X
        num_layers = len(self.weights_)

        for layer_idx in range(num_layers):
            W = self.weights_[layer_idx]
            b = self.biases_[layer_idx]

            # Tổ hợp tuyến tính Z^(l) = A^(l-1) @ W^(l) + b^(l)
            Z = A_curr @ W + b
            Z_list.append(Z)

            # Tầng ẩn dùng hàm kích hoạt đã chọn; tầng ra luôn dùng sigmoid
            is_output_layer = layer_idx == num_layers - 1
            if is_output_layer:
                A_curr = sigmoid(Z)
            else:
                A_curr = self._act_fn(Z)

            A_list.append(A_curr)

        probs = A_curr.ravel()
        cache = {"A": A_list, "Z": Z_list}
        return probs, cache

    def compute_loss(self, y, probs, include_l2=True):
        """Tính hàm mất mát BCE trung bình và tổng hàm mục tiêu có L2.

        Quy ước (README mục 6):
            BCE_mean = -(1/n) * sum [y*log(p) + (1-y)*log(1-p)]
            J = BCE_mean + (l2 / 2) * sum_l ||W_l||_F^2   (không phạt b_l)

        Trả về: (bce_loss, total_objective) kiểu float.
        """
        eps = 1e-15
        p_safe = np.clip(probs, eps, 1.0 - eps)

        pos_term = y * np.log(p_safe)
        neg_term = (1.0 - y) * np.log(1.0 - p_safe)
        bce_loss = float(-np.mean(pos_term + neg_term))

        l2_penalty = 0.0
        if include_l2 and self.l2 > 0.0:
            weight_sq_sum = 0.0
            for W in self.weights_:
                weight_sq_sum += float(np.sum(W * W))
            l2_penalty = 0.5 * self.l2 * weight_sq_sum

        total_objective = float(bce_loss + l2_penalty)
        return bce_loss, total_objective

    def _backward(self, X, y, cache):
        """Lan truyền ngược tường minh theo 4 công thức BP1-BP4.

        Trả về: (grads_W, grads_b) cùng độ dài với self.weights_ và self.biases_.
        """
        n_samples = X.shape[0]
        y_col = y.reshape(-1, 1)

        A_list = cache["A"]
        Z_list = cache["Z"]
        num_layers = len(self.weights_)

        grads_W = [None] * num_layers
        grads_b = [None] * num_layers

        # BP1: Sai số tại tầng ra (kết hợp sigmoid + BCE cho công thức rút gọn)
        # delta^(L) = dL/dZ^(L) * n = A^(L) - y
        A_out = A_list[num_layers]
        delta = A_out - y_col

        # Duyệt ngược từ tầng ra L-1 về tầng đầu tiên 0
        for layer_idx in range(num_layers - 1, -1, -1):
            A_prev = A_list[layer_idx]
            W_curr = self.weights_[layer_idx]

            # BP3: Gradient theo trọng số W^(l) kèm đạo hàm L2 (l2 * W^(l))
            grad_W_data = (A_prev.T @ delta) / n_samples
            grad_W = grad_W_data + self.l2 * W_curr
            grads_W[layer_idx] = grad_W

            # BP4: Gradient theo bias b^(l) (KHÔNG cộng L2)
            grad_b = np.sum(delta, axis=0) / n_samples
            grads_b[layer_idx] = grad_b

            # BP2: Truyền sai số ngược về tầng trước đó nếu chưa tới tầng đầu
            if layer_idx > 0:
                Z_prev = Z_list[layer_idx - 1]
                dA_prev = delta @ W_curr.T
                act_slope = self._act_deriv(Z_prev, a=A_prev)
                delta = dA_prev * act_slope

        return grads_W, grads_b

    def fit(self, X, y, X_val=None, y_val=None):
        """Huấn luyện MLP bằng mini-batch SGD hoặc Momentum.

        Nếu early_stopping=True và có (X_val, y_val), mô hình theo dõi val_loss
        và khôi phục bộ trọng số tốt nhất khi dừng sớm hoặc kết thúc huấn luyện.
        """
        X_train, y_train = _validate_xy(X, y)

        if (X_val is None) != (y_val is None):
            raise ValueError("Phải cung cấp cả X_val và y_val, hoặc để cả hai là None.")

        has_val = X_val is not None
        if has_val:
            X_val_arr, y_val_arr = _validate_xy(X_val, y_val)
            if X_val_arr.shape[1] != X_train.shape[1]:
                raise ValueError("X_val phải có cùng số đặc trưng với X.")
        else:
            X_val_arr, y_val_arr = None, None

        n_samples, n_features = X_train.shape
        self._init_params(n_features)

        # Bộ đệm vận tốc cho Momentum (khởi tạo bằng 0)
        num_layers = len(self.weights_)
        v_W = [np.zeros_like(W) for W in self.weights_]
        v_b = [np.zeros_like(b) for b in self.biases_]

        rng = np.random.default_rng(self.seed)
        self.history_ = []
        self.best_epoch_ = None
        self.best_val_loss_ = None
        self.status_ = "max_epochs"

        use_early_stopping = self.early_stopping and has_val
        best_val_loss = np.inf
        best_epoch = 0
        best_weights = None
        best_biases = None
        no_improve_epochs = 0

        for epoch in range(1, self.epochs + 1):
            prev_weights = [W.copy() for W in self.weights_]
            prev_biases = [b.copy() for b in self.biases_]
            # Trộn ngẫu nhiên thứ tự mẫu ở đầu mỗi epoch
            perm = rng.permutation(n_samples)

            with np.errstate(over="ignore", invalid="ignore"):
                for start in range(0, n_samples, self.batch_size):
                    end = start + self.batch_size
                    batch_idx = perm[start:end]

                    X_batch = X_train[batch_idx]
                    y_batch = y_train[batch_idx]

                    # Bước 1: Forward
                    _, cache = self._forward(X_batch)

                    # Bước 2: Backward (BP1-BP4)
                    grads_W, grads_b = self._backward(X_batch, y_batch, cache)

                    # Bước 3: Cập nhật tham số (SGD hoặc Momentum heavy-ball)
                    for layer_idx in range(num_layers):
                        if self.optimizer == "sgd":
                            self.weights_[layer_idx] = self.weights_[layer_idx] - self.lr * grads_W[layer_idx]
                            self.biases_[layer_idx] = self.biases_[layer_idx] - self.lr * grads_b[layer_idx]
                        else:
                            v_W[layer_idx] = self.momentum * v_W[layer_idx] + grads_W[layer_idx]
                            v_b[layer_idx] = self.momentum * v_b[layer_idx] + grads_b[layer_idx]
                            self.weights_[layer_idx] = self.weights_[layer_idx] - self.lr * v_W[layer_idx]
                            self.biases_[layer_idx] = self.biases_[layer_idx] - self.lr * v_b[layer_idx]

                # Đánh giá loss cuối epoch trên toàn bộ Train (và Val nếu có)
                train_probs, _ = self._forward(X_train)
                train_loss, train_objective = self.compute_loss(y_train, train_probs, include_l2=True)

                if has_val:
                    val_probs, _ = self._forward(X_val_arr)
                    val_loss, _ = self.compute_loss(y_val_arr, val_probs, include_l2=False)
                else:
                    val_loss = None

            weights_finite = all(np.isfinite(W).all() for W in self.weights_) and all(
                np.isfinite(b).all() for b in self.biases_
            )
            losses_finite = np.isfinite(train_loss) and np.isfinite(train_objective) and (
                not has_val or np.isfinite(val_loss)
            )
            if not (weights_finite and losses_finite):
                self.weights_ = prev_weights
                self.biases_ = prev_biases
                self.status_ = "non_finite_update"
                break

            self.history_.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_objective": train_objective,
                    "val_loss": val_loss,
                }
            )

            # Kiểm tra điều kiện Early Stopping trên val_loss
            if use_early_stopping:
                if val_loss < best_val_loss - 1e-12:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    best_weights = [W.copy() for W in self.weights_]
                    best_biases = [b.copy() for b in self.biases_]
                    no_improve_epochs = 0
                else:
                    no_improve_epochs += 1
                    if no_improve_epochs >= self.patience:
                        self.status_ = "early_stopped"
                        break

        # Khôi phục trọng số tốt nhất nếu dùng Early Stopping
        if use_early_stopping and best_weights is not None:
            self.weights_ = best_weights
            self.biases_ = best_biases
            self.best_epoch_ = best_epoch
            self.best_val_loss_ = float(best_val_loss)

        return self

    def predict_proba(self, X):
        """Dự báo xác suất vỡ nợ (PD lớp 1) dạng mảng 1D float64 trong [0, 1]."""
        if self.weights_ is None or self.biases_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")
        X_arr = _validate_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Số đặc trưng không khớp: mô hình cần {self.n_features_in_}, nhận {X_arr.shape[1]}."
            )
        probs, _ = self._forward(X_arr)
        return probs

    def predict(self, X, threshold=0.5):
        """Dự báo nhãn nhị phân 0/1 theo ngưỡng threshold."""
        if not np.isfinite(threshold):
            raise ValueError("threshold phải là số hữu hạn.")
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)


# =============================================================================
# 4. KIỂM TRA ĐẠO HÀM (CENTRAL FINITE DIFFERENCE GRADIENT CHECK)
# =============================================================================
def gradient_check(model, X, y, eps=1e-5):
    """Kiểm tra đạo hàm giải tích so với sai phân hữu hạn trung tâm trên mọi W_l, b_l.

    Công thức sai phân trung tâm:
        dJ/dtheta_i ≈ (J(theta_i + eps) - J(theta_i - eps)) / (2 * eps)

    Trả về:
    - max_rel_error (float): sai số tương đối lớn nhất trên tất cả các tầng/tham số.
    - detail_df (pd.DataFrame): bảng chi tiết gồm cột [layer, param, max_abs_diff, rel_error].
    """
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps phải là số dương hữu hạn.")

    X_arr, y_arr = _validate_xy(X, y)

    if model.weights_ is None or model.biases_ is None:
        model._init_params(X_arr.shape[1])

    # Tính gradient giải tích bằng forward + backward
    _, cache = model._forward(X_arr)
    grads_W, grads_b = model._backward(X_arr, y_arr, cache)

    rows = []
    num_layers = len(model.weights_)

    for layer_idx in range(num_layers):
        # --- Kiểm tra ma trận trọng số W_l ---
        W = model.weights_[layer_idx]
        num_grad_W = np.zeros_like(W)

        n_rows, n_cols = W.shape
        for r in range(n_rows):
            for c in range(n_cols):
                orig_val = W[r, c]

                W[r, c] = orig_val + eps
                probs_plus, _ = model._forward(X_arr)
                _, loss_plus = model.compute_loss(y_arr, probs_plus, include_l2=True)

                W[r, c] = orig_val - eps
                probs_minus, _ = model._forward(X_arr)
                _, loss_minus = model.compute_loss(y_arr, probs_minus, include_l2=True)

                # Khôi phục giá trị gốc
                W[r, c] = orig_val
                num_grad_W[r, c] = (loss_plus - loss_minus) / (2.0 * eps)

        diff_W = grads_W[layer_idx] - num_grad_W
        max_abs_W = float(np.max(np.abs(diff_W)))
        denom_W = float(np.linalg.norm(grads_W[layer_idx]) + np.linalg.norm(num_grad_W))
        rel_err_W = float(np.linalg.norm(diff_W) / max(denom_W, 1e-15))

        rows.append(
            {
                "layer": layer_idx + 1,
                "param": f"W{layer_idx + 1}",
                "max_abs_diff": max_abs_W,
                "rel_error": rel_err_W,
            }
        )

        # --- Kiểm tra vector bias b_l ---
        b = model.biases_[layer_idx]
        num_grad_b = np.zeros_like(b)

        for j in range(b.shape[0]):
            orig_val = b[j]

            b[j] = orig_val + eps
            probs_plus, _ = model._forward(X_arr)
            _, loss_plus = model.compute_loss(y_arr, probs_plus, include_l2=True)

            b[j] = orig_val - eps
            probs_minus, _ = model._forward(X_arr)
            _, loss_minus = model.compute_loss(y_arr, probs_minus, include_l2=True)

            # Khôi phục giá trị gốc
            b[j] = orig_val
            num_grad_b[j] = (loss_plus - loss_minus) / (2.0 * eps)

        diff_b = grads_b[layer_idx] - num_grad_b
        max_abs_b = float(np.max(np.abs(diff_b)))
        denom_b = float(np.linalg.norm(grads_b[layer_idx]) + np.linalg.norm(num_grad_b))
        rel_err_b = float(np.linalg.norm(diff_b) / max(denom_b, 1e-15))

        rows.append(
            {
                "layer": layer_idx + 1,
                "param": f"b{layer_idx + 1}",
                "max_abs_diff": max_abs_b,
                "rel_error": rel_err_b,
            }
        )

    detail_df = pd.DataFrame(rows, columns=["layer", "param", "max_abs_diff", "rel_error"])
    max_rel_error = float(detail_df["rel_error"].max())
    return max_rel_error, detail_df


# =============================================================================
# 5. CHẠY KIỂM CHỨNG NHANH (GRADIENT CHECK + BASELINE VAL + SKLEARN SANITY)
# =============================================================================
if __name__ == "__main__":
    from sklearn.neural_network import MLPClassifier

    from src.evaluate import binary_metrics

    print("=== 1. KIỂM TRA ĐẠO HÀM (GRADIENT CHECK, eps=1e-5, float64) ===")
    rng_gc = np.random.default_rng(2033)
    X_gc = rng_gc.normal(loc=0.0, scale=1.0, size=(12, 5))
    y_gc = rng_gc.integers(0, 2, size=12).astype(np.float64)

    gc_configs = [
        ("1 tầng ẩn (8,) sigmoid", (8,), "sigmoid", "xavier"),
        ("2 tầng ẩn (6, 4) tanh", (6, 4), "tanh", "xavier"),
        ("2 tầng ẩn (6, 4) relu", (6, 4), "relu", "he"),
    ]

    for label, hidden_sizes, activation, init in gc_configs:
        mlp_gc = NumpyMLP(
            hidden_sizes=hidden_sizes,
            activation=activation,
            init=init,
            l2=1e-3,
            seed=2033,
        )
        max_rel_err, detail_df = gradient_check(mlp_gc, X_gc, y_gc, eps=1e-5)
        print(f"\n[{label}] max_rel_error = {max_rel_err:.3e}")
        print(detail_df.to_string(index=False))
        assert max_rel_err <= 1e-6, f"Gradient check thất bại cho {label}: {max_rel_err:.3e}"

    print("\nTất cả cấu hình Gradient Check đều đạt rel_error <= 1e-6.")

    print("\n=== 2. HUẤN LUYỆN BASELINE NUMPY MLP TRÊN TẬP TRAIN/VAL ===")
    project_root = Path(__file__).resolve().parent.parent
    train_npz = np.load(project_root / "data" / "processed" / "train_baseline.npz", allow_pickle=False)
    val_npz = np.load(project_root / "data" / "processed" / "val_baseline.npz", allow_pickle=False)

    X_train = train_npz["X"]
    y_train = train_npz["y"]
    X_val = val_npz["X"]
    y_val = val_npz["y"]

    t0 = time.perf_counter()
    model = NumpyMLP(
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
    model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    numpy_runtime = time.perf_counter() - t0

    pd_val_numpy = model.predict_proba(X_val)
    metrics_numpy = binary_metrics(y_val, pd_val_numpy, threshold=0.5)

    print(
        f"NumpyMLP (32, 16) ReLU + Momentum | epochs_run={len(model.history_)} "
        f"(best_epoch={model.best_epoch_}) | runtime={numpy_runtime:.2f}s"
    )
    print(
        f"  Val ROC-AUC={metrics_numpy['roc_auc']:.4f} | Gini={metrics_numpy['gini']:.4f} | "
        f"KS={metrics_numpy['ks']:.4f} | Brier={metrics_numpy['brier']:.4f} | "
        f"Log-loss={metrics_numpy['log_loss']:.4f}"
    )

    print("\n=== 3. ĐỐI CHỨNG NHANH VỚI SKLEARN MLPClassifier ===")
    t1 = time.perf_counter()
    sk_model = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="sgd",
        alpha=1e-3,
        batch_size=256,
        learning_rate_init=0.05,
        momentum=0.9,
        nesterovs_momentum=False,
        max_iter=25,
        early_stopping=False,
        random_state=2033,
    )
    sk_model.fit(X_train, y_train)
    sk_runtime = time.perf_counter() - t1

    pd_val_sk = sk_model.predict_proba(X_val)[:, 1]
    metrics_sk = binary_metrics(y_val, pd_val_sk, threshold=0.5)

    print(f"sklearn MLPClassifier (32, 16) ReLU + SGD/Momentum | runtime={sk_runtime:.2f}s")
    print(
        f"  Val ROC-AUC={metrics_sk['roc_auc']:.4f} | Gini={metrics_sk['gini']:.4f} | "
        f"KS={metrics_sk['ks']:.4f} | Brier={metrics_sk['brier']:.4f} | "
        f"Log-loss={metrics_sk['log_loss']:.4f}"
    )
