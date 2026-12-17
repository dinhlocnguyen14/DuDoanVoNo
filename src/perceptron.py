# Công dụng: Tự cài đặt PLA/Pocket và kiểm tra khả tách.
# Hoạt động: Cập nhật khi y*g không dương, giữ nghiệm Pocket và kiểm tra chứng cứ/LP.

"""NumPy PLA and Pocket for B4; labels are -1/+1 and zero margin is an error.

Pocket keeps the first iterate with the lowest full-Train margin-error count.
The default checks at each epoch boundary (explicit, economical checkpoint
variant); pocket_check='update' checks every update. Val never selects weights.
"""

import hashlib
import time

import numpy as np
from scipy.optimize import linprog


def _xy(X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or not all(X.shape) or y.shape != (len(X),):
        raise ValueError("Expected non-empty X (n, d) and y (n,).")
    if not np.isfinite(X).all() or not np.isin(y, [-1, 1]).all():
        raise ValueError("X must be finite; PLA labels must be -1/+1 (not 0/1).")
    return np.ascontiguousarray(X), y


class Perceptron:
    """Zero-initialized PLA/Pocket with reproducible fixed or shuffled passes.

    predict returns -1/+1, with g=0 assigned +1 for deployment. Training and
    Pocket selection instead count *all* y*g <= 0 as errors, as required by B4.
    Perceptron loss mean(max(0, -y*g)) is zero at initialization even though all
    margins are wrong; convergence therefore uses the margin-error count.
    """

    def __init__(self, *, algorithm="pla", learning_rate=1.0, max_epochs=100,
                 shuffle=True, seed=2033, pocket_check="epoch", record_trace=False):
        if algorithm not in {"pla", "pocket"}:
            raise ValueError("algorithm must be 'pla' or 'pocket'.")
        if pocket_check not in {"epoch", "update"}:
            raise ValueError("pocket_check must be 'epoch' or 'update'.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")
        if isinstance(max_epochs, bool) or not isinstance(max_epochs, (int, np.integer)) or max_epochs <= 0:
            raise ValueError("max_epochs must be a positive integer.")
        if not isinstance(shuffle, (bool, np.bool_)) or not isinstance(record_trace, (bool, np.bool_)):
            raise ValueError("shuffle and record_trace must be booleans.")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        self.algorithm, self.learning_rate = algorithm, float(learning_rate)
        self.max_epochs, self.shuffle, self.seed = int(max_epochs), bool(shuffle), int(seed)
        self.pocket_check, self.record_trace = pocket_check, bool(record_trace)

    def fit(self, X, y, *, X_val=None, y_val=None):
        X, y = _xy(X, y)
        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both X_val and y_val, or neither.")
        if X_val is not None:
            X_val, y_val = _xy(X_val, y_val)
            if X_val.shape[1] != X.shape[1]:
                raise ValueError("Train and Val feature dimensions must agree.")
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.array([-1, 1])
        weights, bias = np.zeros(X.shape[1]), 0.0
        best_w, best_b, best_errors = weights.copy(), bias, len(y)
        self.best_epoch_, self.best_update_ = 0, 0
        self.n_iter_, self.n_updates_, self.samples_seen_ = 0, 0, 0
        self.status_, self.history_, self.trace_ = "max_epochs", [], []
        rng, digest = np.random.default_rng(self.seed), hashlib.sha256()
        started = time.perf_counter()

        def consider(epoch):
            nonlocal best_w, best_b, best_errors
            errors = int(np.count_nonzero(y * (X @ weights + bias) <= 0))
            if errors < best_errors:  # strict improvement: keep first tie
                best_w, best_b, best_errors = weights.copy(), float(bias), errors
                self.best_epoch_, self.best_update_ = epoch, self.n_updates_
            return errors

        def record(epoch, epoch_updates, current_errors):
            selected_w, selected_b = (best_w, best_b) if self.algorithm == "pocket" else (weights, bias)
            margin = y * (X @ selected_w + selected_b)
            val_margin = None if X_val is None else y_val * (X_val @ selected_w + selected_b)
            self.history_.append({
                "epoch": epoch, "updates": self.n_updates_, "epoch_updates": epoch_updates,
                "samples_seen": self.samples_seen_, "current_train_errors": current_errors,
                "train_errors": int(np.count_nonzero(margin <= 0)),
                "train_error_rate": float(np.mean(margin <= 0)),
                "val_errors": None if val_margin is None else int(np.count_nonzero(val_margin <= 0)),
                "train_loss": float(np.maximum(0, -margin).mean()),
                "val_loss": None if val_margin is None else float(np.maximum(0, -val_margin).mean()),
                "best_train_errors": best_errors, "best_epoch": self.best_epoch_,
                "best_update": self.best_update_, "elapsed_seconds": time.perf_counter() - started,
            })

        record(0, 0, len(y))
        for epoch in range(1, self.max_epochs + 1):
            order = rng.permutation(len(y)) if self.shuffle else np.arange(len(y))
            epoch_updates = 0
            for index in order:
                decision = float(X[index] @ weights + bias)
                margin = float(y[index] * decision)
                if not np.isfinite(margin):
                    raise FloatingPointError("Non-finite decision; rescale features or reduce learning_rate.")
                updated = margin <= 0
                if updated:
                    step = self.learning_rate * y[index]
                    with np.errstate(over="ignore", invalid="ignore"):
                        candidate_w, candidate_b = weights + step * X[index], bias + step
                    if not np.isfinite(candidate_w).all() or not np.isfinite(candidate_b):
                        raise FloatingPointError("Non-finite PLA update; no invalid model is returned.")
                    weights, bias = candidate_w, float(candidate_b)
                    self.n_updates_ += 1
                    epoch_updates += 1
                    digest.update(np.asarray([epoch, index], dtype="<i8").tobytes())
                    if self.algorithm == "pocket" and self.pocket_check == "update":
                        consider(epoch)
                self.samples_seen_ += 1
                if self.record_trace:
                    self.trace_.append({"epoch": epoch, "position": self.samples_seen_,
                                        "sample_index": int(index), "decision": decision,
                                        "signed_margin": margin, "updated": bool(updated),
                                        "weights": weights.copy(), "bias": bias})
                if self.algorithm == "pocket" and best_errors == 0:
                    break
            current_errors = consider(epoch)
            record(epoch, epoch_updates, current_errors)
            self.n_iter_ = epoch
            if current_errors == 0 or (self.algorithm == "pocket" and best_errors == 0):
                self.status_ = "converged"
                break
        self.last_coef_, self.last_intercept_ = weights.copy(), bias
        self.coef_, self.intercept_ = ((best_w.copy(), best_b) if self.algorithm == "pocket"
                                       else (weights.copy(), bias))
        self.train_errors_ = int(np.count_nonzero(y * (X @ self.coef_ + self.intercept_) <= 0))
        self.update_digest_ = digest.hexdigest()
        self.runtime_seconds_ = time.perf_counter() - started
        return self

    def decision_function(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("Call fit before prediction.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Invalid prediction matrix or feature dimension.")
        scores = X @ self.coef_ + self.intercept_
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite prediction scores.")
        return scores

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


class PLA(Perceptron):
    def __init__(self, **kwargs):
        super().__init__(algorithm="pla", **kwargs)


class Pocket(Perceptron):
    def __init__(self, **kwargs):
        super().__init__(algorithm="pocket", **kwargs)


def linear_separability(X, y, *, time_limit=30.0):
    """Check feasibility of y_i*(x_i*w+b)>=1, with all variables unbounded.

    Oppositely labeled identical rows give a two-constraint infeasibility
    certificate for the full Train problem; otherwise solve the full LP.
    Time limits/numerical failures are inconclusive, never 'not separable'.
    """
    X, y = _xy(X, y)
    if not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be positive and finite.")
    _, inverse = np.unique(X, axis=0, return_inverse=True)
    first, witness = {}, None
    for index, group in enumerate(inverse):
        if group in first and y[first[group]] != y[index]:
            witness = [int(first[group]), index]
            break
        first.setdefault(group, index)
    indices = np.arange(len(y)) if witness is None else np.asarray(witness)
    augmented = np.column_stack([X[indices], np.ones(len(indices))])
    result = linprog(np.zeros(X.shape[1] + 1), A_ub=-y[indices, None] * augmented,
                     b_ub=-np.ones(len(indices)), bounds=[(None, None)] * augmented.shape[1],
                     method="highs", options={"time_limit": float(time_limit)})
    status = "inconclusive"
    minimum_margin = None
    if result.status == 2:
        status = "not_linearly_separable"
    elif result.success:
        minimum_margin = float(np.min(y * (X @ result.x[:-1] + result.x[-1])))
        if minimum_margin >= 1 - 1e-7:
            status = "linearly_separable"
    return {"conclusion": status, "solver_status": int(result.status),
            "solver_message": str(result.message), "train_rows": len(y),
            "lp_constraints": len(indices), "opposite_label_duplicate_indices": witness,
            "minimum_margin": minimum_margin, "time_limit_seconds": float(time_limit),
            "formulation": "y_i * (x_i @ w + b) >= 1; unbounded w and b",
            "scope": "Full Train; a contradictory pair certifies infeasibility when present"}
