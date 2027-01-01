# Công dụng: Phân bin và mã hóa Weight of Evidence.
# Hoạt động: Học ranh giới và tỷ lệ tốt/xấu trên Train, tính WoE/IV cho dữ liệu mới.

"""Weight of Evidence (WoE) representations for Train-only encoding.

Module gom 2 lop phuc vu 2 khoi cong viec khac nhau:
    - WoEEncoder: ma hoa WoE cho khoi B3 (src/logistic_experiments.py, khong rang buoc don dieu R1).
    - WoEBinner: phan nhom & ma hoa WoE cho Role D / R1 Scorecard (kem bang IV va kiem tra don dieu).

Quy tac chong ro ri du lieu chung:
    - Ranh gioi nhom (bin edges) va gia tri WoE CHI hoc tren tap Train (fit).
    - Tap Val (va sau nay la Test) CHI dung bang quy doi da hoc de bien doi (transform).
    - Quy uoc dau: WoE = ln(p_good / p_bad), voi additive smoothing chong chia 0.
      Ma phan loai la chua tung gap tren Train nhan gia tri trung tinh WoE = 0.0.
"""

import numpy as np
import pandas as pd

from src.data_prep import TARGET, load_split
from src.features import add_engineered_features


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


# 10 bien duoc chon cho R1 (>= 8 bien theo yeu cau, gom 6 bien goc + 4 bien tu tao)
DEFAULT_WOE_FEATURES = [
    # Bien goc
    "PAY_0",
    "PAY_2",
    "LIMIT_BAL",
    "PAY_AMT1",
    "EDUCATION",
    "AGE",
    # Bien tu tao
    "DELINQ_COUNT_6M",
    "MAX_DELINQ_6M",
    "UTIL_RATE_1",
    "PAY_RATIO_MEAN_5M",
]

# EDUCATION la dinh danh; PAY_0 va PAY_2 chua ma -2/0 chua xac nhan y nghia thu tu toan cuc
# nen mac dinh giu rieng tung ma (dong bo 100% voi Scorecard tai src/scorecard.py).
DEFAULT_CATEGORICAL_WOE = ["EDUCATION", "PAY_0", "PAY_2"]


def _check_monotonic(values):
    """Kiem tra day gia tri WoE co don dieu tang hoac don dieu giam khong."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 2:
        return True
    diffs = np.diff(arr)
    is_increasing = bool(np.all(diffs >= 0.0))
    is_decreasing = bool(np.all(diffs <= 0.0))
    return is_increasing or is_decreasing


class WoEBinner:
    """Phan nhom (binning) va ma hoa dac trung sang gia tri WoE tren tap Train."""

    def __init__(
        self,
        features=None,
        categorical_features=None,
        n_bins=5,
        smoothing=0.5,
    ):
        self.features = list(DEFAULT_WOE_FEATURES if features is None else features)
        self.categorical_features = set(
            DEFAULT_CATEGORICAL_WOE if categorical_features is None else categorical_features
        )
        self.n_bins = n_bins
        self.smoothing = smoothing

    def _fit_numeric_edges(self, series):
        """Hoc cac moc cat phan vi tren tap Train, mo rong 2 dau ra -inf va +inf."""
        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        raw_edges = np.quantile(series.to_numpy(dtype=np.float64), quantiles)
        unique_edges = np.unique(raw_edges)

        # Dat 2 dau la -inf va +inf de Val/Test co gia tri ngoai khoang van roi vao bin hop le
        if len(unique_edges) <= 2:
            return np.array([-np.inf, np.inf], dtype=np.float64)

        inner_edges = unique_edges[1:-1]
        edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
        return edges

    def _assign_bins(self, series, col):
        """Gan ten nhom (bin) cho tung dong cua cot col dua tren quy tac da hoc."""
        rule = self.rules_[col]
        if rule["type"] == "categorical":
            return series.astype(str)

        edges = rule["edges"]
        binned = pd.cut(series.astype(np.float64), bins=edges, include_lowest=True)
        return binned.astype(str)

    def fit(self, df, y):
        """Hoc ranh gioi bin, bang WoE va IV tren tap Train."""
        y_series = pd.Series(y).astype(int).reset_index(drop=True)
        df_reset = df.reset_index(drop=True)

        self.rules_ = {}
        self.woe_maps_ = {}
        all_bin_rows = []
        summary_rows = []

        for col in self.features:
            series = df_reset[col]

            # Buoc 1: Xac dinh cach chia nhom (phan loai hay cat khoang so)
            if col in self.categorical_features or series.nunique() <= self.n_bins:
                self.rules_[col] = {"type": "categorical"}
                groups = series.astype(str)
                # Sap xep nhom theo gia tri so neu duoc (de kiem tra tinh don dieu)
                try:
                    ordered_bins = sorted(groups.unique(), key=float)
                except ValueError:
                    ordered_bins = sorted(groups.unique())
            else:
                edges = self._fit_numeric_edges(series)
                self.rules_[col] = {"type": "numeric", "edges": edges}
                binned = pd.cut(series.astype(np.float64), bins=edges, include_lowest=True)
                groups = binned.astype(str)
                ordered_bins = [str(cat) for cat in binned.cat.categories]

            # Buoc 2: Dem so khach tot (0) va vo no (1) trong tung bin
            table = pd.crosstab(groups, y_series)
            table = table.reindex(ordered_bins, fill_value=0)

            good = table[0].astype(np.float64) if 0 in table.columns else pd.Series(0.0, index=table.index)
            bad = table[1].astype(np.float64) if 1 in table.columns else pd.Series(0.0, index=table.index)
            total = good + bad

            # Buoc 3: Tinh p_good, p_bad, WoE va IV (co smoothing chong chia 0)
            good_smooth = good + self.smoothing
            bad_smooth = bad + self.smoothing

            p_good = good_smooth / good_smooth.sum()
            p_bad = bad_smooth / bad_smooth.sum()

            woe = np.log(p_good / p_bad)
            iv_parts = (p_good - p_bad) * woe
            total_iv = float(iv_parts.sum())

            # Luu anh xa bin -> gia tri WoE de dung cho transform()
            self.woe_maps_[col] = woe.to_dict()

            # Kiem tra tinh don dieu cua WoE (chi ap dung cho bien thu tu/so)
            is_mono = None if col in self.categorical_features else _check_monotonic(woe.to_numpy())

            for bin_label in ordered_bins:
                bad_rate = float(bad[bin_label] / total[bin_label]) if total[bin_label] > 0 else 0.0
                all_bin_rows.append(
                    {
                        "feature": col,
                        "bin": bin_label,
                        "total": int(total[bin_label]),
                        "good": int(good[bin_label]),
                        "bad": int(bad[bin_label]),
                        "bad_rate": bad_rate,
                        "woe": float(woe[bin_label]),
                        "iv_part": float(iv_parts[bin_label]),
                    }
                )

            summary_rows.append(
                {
                    "feature": col,
                    "n_bins": len(ordered_bins),
                    "iv": total_iv,
                    "is_monotonic": is_mono,
                }
            )

        self.bin_table_ = pd.DataFrame(all_bin_rows)
        self.iv_summary_ = pd.DataFrame(summary_rows)
        self.iv_summary_ = self.iv_summary_.sort_values(by="iv", ascending=False)
        self.iv_summary_ = self.iv_summary_.reset_index(drop=True)
        return self

    def transform(self, df):
        """Bien doi df (Train/Val/Test) sang ma tran gia tri WoE bang quy tac da hoc."""
        out_cols = {}
        for col in self.features:
            groups = self._assign_bins(df[col], col)
            woe_map = self.woe_maps_[col]
            # Neu Val/Test co ma la chua tung gap o Train -> gan WoE = 0.0 (trung tinh)
            mapped = groups.map(woe_map).fillna(0.0)
            out_cols[f"{col}_woe"] = mapped.astype(np.float64)

        return pd.DataFrame(out_cols, index=df.index)

    def fit_transform(self, df, y):
        self.fit(df, y)
        return self.transform(df)


if __name__ == "__main__":
    train_raw = load_split("train", "data/processed")
    val_raw = load_split("val", "data/processed")

    train_fe = add_engineered_features(train_raw)
    val_fe = add_engineered_features(val_raw)

    binner = WoEBinner(n_bins=5)
    X_train_woe = binner.fit_transform(train_fe, train_fe[TARGET])
    X_val_woe = binner.transform(val_fe)

    print("=== BANG TOM TAT IV & TINH DON DIEU (10 BIEN WOE TREN TRAIN) ===")
    print(binner.iv_summary_.to_string(index=False))

    print("\n=== CHI TIET BIN CUA 2 BIEN TIEU BIEU (DELINQ_COUNT_6M & LIMIT_BAL) ===")
    sample_bins = binner.bin_table_[binner.bin_table_["feature"].isin(["DELINQ_COUNT_6M", "LIMIT_BAL"])]
    print(sample_bins.to_string(index=False))

    print(f"\nKich thuoc ma tran WoE: train={X_train_woe.shape}, val={X_val_woe.shape}")
    print(f"Kiem tra NaN/Inf: train_ok={np.isfinite(X_train_woe.to_numpy()).all()}, val_ok={np.isfinite(X_val_woe.to_numpy()).all()}")
