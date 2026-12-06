"""Train-only WoE representation for B3 (not the final monotone R1 scorecard).

Numerics use Train quantile bins; categorical codes remain separate.
WoE = log(distribution of non-default / distribution of default), with
additive smoothing in every bin. Unseen categories map to neutral WoE=0.
"""

import numpy as np
import pandas as pd


class WoEEncoder:
    def __init__(self, *, categorical_columns=(), n_bins=10, smoothing=0.5):
        if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
            raise ValueError("n_bins must be an integer >= 2.")
        if not np.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing must be positive and finite.")
        self.categorical_columns = list(categorical_columns)
        self.n_bins, self.smoothing = n_bins, smoothing

    @staticmethod
    def _frame(X):
        if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
            raise ValueError("Expected a non-empty DataFrame with unique feature names.")
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("WoE inputs must be finite.")
        return X

    def fit(self, X, y):
        X = self._frame(X)
        y = np.asarray(y)
        if y.shape != (len(X),) or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
            raise ValueError("WoE fit needs aligned binary labels with both classes.")
        if not set(self.categorical_columns).issubset(X.columns):
            raise ValueError("Unknown categorical columns.")
        self.feature_names_in_ = list(X.columns)
        self.bins_, self.values_, rows = {}, {}, []
        totals = [(y == 0).sum(), (y == 1).sum()]
        for name in self.feature_names_in_:
            values = X[name].to_numpy(dtype=float)
            categorical = name in self.categorical_columns
            if categorical:
                edges = np.unique(values)
                assignments = np.searchsorted(edges, values)
                count = len(edges)
            else:
                edges = np.unique(np.quantile(values, np.linspace(0, 1, self.n_bins + 1)[1:-1]))
                edges = edges[(edges > values.min()) & (edges < values.max())]
                assignments = np.searchsorted(edges, values, side="right")
                count = len(edges) + 1
            good = np.bincount(assignments[y == 0], minlength=count)
            bad = np.bincount(assignments[y == 1], minlength=count)
            dg = (good + self.smoothing) / (totals[0] + self.smoothing * count)
            db = (bad + self.smoothing) / (totals[1] + self.smoothing * count)
            woe = np.log(dg / db)
            self.bins_[name], self.values_[name] = edges, woe
            for j in range(count):
                interval = (str(edges[j]) if categorical else
                            f"[{edges[j-1] if j else '-inf'}, {edges[j] if j < len(edges) else 'inf'})")
                rows.append({"feature": name, "bin": j, "interval_or_category": interval,
                             "non_default": int(good[j]), "default": int(bad[j]),
                             "woe": float(woe[j]), "iv_component": float((dg[j] - db[j]) * woe[j]),
                             "fit_split": "train"})
        self.table_ = pd.DataFrame(rows)
        return self

    def transform(self, X):
        if not hasattr(self, "feature_names_in_"):
            raise ValueError("Call fit before transform.")
        X = self._frame(X)
        if list(X.columns) != self.feature_names_in_:
            raise ValueError("Feature names and order must match Train.")
        columns = []
        for name in self.feature_names_in_:
            values, edges = X[name].to_numpy(dtype=float), self.bins_[name]
            if name in self.categorical_columns:
                mapping = dict(zip(edges, self.values_[name]))
                columns.append(np.array([mapping.get(v, 0.0) for v in values]))
            else:
                columns.append(self.values_[name][np.searchsorted(edges, values, side="right")])
        return np.column_stack(columns).astype(np.float64)

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
