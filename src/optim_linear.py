# Công dụng: Tự cài đặt Logistic và các bộ tối ưu bằng NumPy.
# Hoạt động: Tính BCE/L2, gradient và cập nhật GD/SGD/mini-batch/Momentum để dự đoán PD.

"""NumPy binary Logistic regression: mean BCE + l2 * ||w||² / 2.

The intercept is never penalized. Momentum is full-batch heavy ball:
v <- beta*v + gradient; theta <- theta - learning_rate*v.
No autograd, library optimizer, clipping or validation-based updates are used.
"""

import time

import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    exp = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + exp), exp / (1 + exp))


def _xy(X, y):
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or not all(X.shape) or y.shape != (len(X),):
        raise ValueError("Expected non-empty X (n, d) and y (n,).")
    if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("X must be finite and y must contain only 0/1.")
    return np.ascontiguousarray(X), y


def _loss(X, y, w, b, l2):
    margins = (2 * y - 1) * (X @ w + b)
    return float(np.logaddexp(0, -margins).mean() + l2 * (w @ w) / 2)


def loss_gradient(X, y, w, b, l2=0.0):
    """Return objective, weight gradient and scalar intercept gradient (float64)."""
    X, y = _xy(X, y)
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (X.shape[1],) or not np.isfinite(w).all() or not np.isfinite(b):
        raise ValueError("Invalid weights or intercept.")
    if not np.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be finite and non-negative.")
    residual = sigmoid(X @ w + b) - y
    return _loss(X, y, w, b, l2), X.T @ residual / len(y) + l2 * w, float(residual.mean())


def gradient_check(X, y, w, b, l2=0.0, epsilon=1e-5):
    """Central differences for every weight and the unregularized intercept."""
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    _, gw, gb = loss_gradient(X, y, w, b, l2)
    theta = np.r_[np.asarray(w, dtype=np.float64), b]
    numerical = np.empty_like(theta)
    for j in range(len(theta)):
        plus, minus = theta.copy(), theta.copy()
        plus[j] += epsilon
        minus[j] -= epsilon
        numerical[j] = (_loss(X, y, plus[:-1], plus[-1], l2)
                        - _loss(X, y, minus[:-1], minus[-1], l2)) / (2 * epsilon)
    analytic = np.r_[gw, gb]
    relative = np.linalg.norm(analytic - numerical) / max(
        np.linalg.norm(analytic) + np.linalg.norm(numerical), 1e-15)
    return {"relative_error": float(relative),
            "max_absolute_error": float(np.max(np.abs(analytic - numerical))),
            "epsilon": epsilon, "parameters_checked": len(theta),
            "passed": bool(relative <= 1e-6)}


class LogisticRegression:
    """Binary classifier with explicit epoch/update budgets and final-iterate output.

    Validation is logged only. Stopping uses the full Train gradient (GD/Momentum)
    or a numerical-divergence guard; it never selects weights from Val.
    SGD shuffles without replacement each epoch, and mini-batch includes the tail.
    """

    def __init__(self, *, optimizer="gd", learning_rate=0.1, l2=0.001,
                 max_epochs=300, batch_size=256, momentum=0.9, seed=2033,
                 tol=1e-7, loss_limit=1e12):
        if optimizer not in {"gd", "sgd", "mini_batch", "momentum"}:
            raise ValueError("Unknown optimizer.")
        for name, value in [("learning_rate", learning_rate), ("loss_limit", loss_limit)]:
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        if not np.isfinite(l2) or l2 < 0 or not np.isfinite(tol) or tol < 0:
            raise ValueError("l2 and tol must be finite and non-negative.")
        if not np.isfinite(momentum) or not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1).")
        for value in [max_epochs, batch_size]:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError("max_epochs and batch_size must be positive integers.")
        self.optimizer, self.learning_rate, self.l2 = optimizer, learning_rate, l2
        self.max_epochs, self.batch_size, self.momentum = max_epochs, batch_size, momentum
        self.seed, self.tol, self.loss_limit = seed, tol, loss_limit

    def fit(self, X, y, *, X_val=None, y_val=None, initial_weights=None, initial_bias=0.0):
        X, y = _xy(X, y)
        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both X_val and y_val, or neither.")
        if X_val is not None:
            X_val, y_val = _xy(X_val, y_val)
            if X_val.shape[1] != X.shape[1]:
                raise ValueError("Train and Val must have the same feature dimension.")
        self.coef_ = (np.zeros(X.shape[1]) if initial_weights is None
                      else np.array(initial_weights, dtype=np.float64, copy=True))
        self.intercept_ = float(initial_bias)
        loss_gradient(X, y, self.coef_, self.intercept_, self.l2)
        self.n_features_in_ = X.shape[1]
        self.n_updates_, self.samples_seen_, self.n_iter_ = 0, 0, 0
        self.status_, self.history_ = "max_epochs", []
        rng = np.random.default_rng(self.seed)
        vw, vb = np.zeros_like(self.coef_), 0.0
        started = time.perf_counter()

        def record(epoch):
            train_bce = _loss(X, y, self.coef_, self.intercept_, 0)
            objective = train_bce + self.l2 * (self.coef_ @ self.coef_) / 2
            val_bce = (_loss(X_val, y_val, self.coef_, self.intercept_, 0)
                       if X_val is not None else None)
            residual = sigmoid(X @ self.coef_ + self.intercept_) - y
            grad_norm = float(np.linalg.norm(np.r_[X.T @ residual / len(y) + self.l2 * self.coef_,
                                                  residual.mean()]))
            if not np.isfinite([train_bce, objective, grad_norm]).all():
                return False
            if val_bce is not None and not np.isfinite(val_bce):
                return False
            self.history_.append({"epoch": epoch, "updates": self.n_updates_,
                                  "samples_seen": self.samples_seen_, "train_loss": train_bce,
                                  "val_loss": val_bce, "train_objective": float(objective),
                                  "gradient_norm": grad_norm,
                                  "elapsed_seconds": time.perf_counter() - started})
            return True

        if not record(0):
            raise ValueError("Initial objective is not finite.")
        full_batch = self.optimizer in {"gd", "momentum"}
        size = len(y) if full_batch else (1 if self.optimizer == "sgd" else self.batch_size)
        for epoch in range(1, self.max_epochs + 1):
            if full_batch and self.history_[-1]["gradient_norm"] <= self.tol:
                self.status_ = "converged"
                break
            order = None if full_batch else rng.permutation(len(y))
            previous = (self.coef_.copy(), self.intercept_, self.n_updates_, self.samples_seen_)
            with np.errstate(over="ignore", invalid="ignore"):
                for start in range(0, len(y), size):
                    if order is None:
                        xb, yb = X, y
                    else:
                        indices = order[start:start + size]
                        xb, yb = X[indices], y[indices]
                    residual = sigmoid(xb @ self.coef_ + self.intercept_) - yb
                    gw = xb.T @ residual / len(yb) + self.l2 * self.coef_
                    gb = float(residual.mean())
                    if self.optimizer == "momentum":
                        vw, vb = self.momentum * vw + gw, self.momentum * vb + gb
                        gw, gb = vw, vb
                    self.coef_ -= self.learning_rate * gw
                    self.intercept_ -= self.learning_rate * gb
                    self.n_updates_ += 1
                    self.samples_seen_ += len(yb)
                valid = record(epoch)
            if not valid:
                self.coef_, self.intercept_, self.n_updates_, self.samples_seen_ = previous
                self.status_ = "non_finite_update"
                break
            self.n_iter_ = epoch
            if self.history_[-1]["train_objective"] > self.loss_limit:
                self.status_ = "loss_limit"
                break
        if full_batch and self.history_[-1]["gradient_norm"] <= self.tol:
            self.status_ = "converged"
        self.runtime_seconds_ = time.perf_counter() - started
        return self

    def decision_function(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("Call fit before prediction.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Invalid prediction matrix or feature dimension.")
        return X @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        """PD of class 1, shape (n,), following the project contract."""
        return sigmoid(self.decision_function(X))

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
