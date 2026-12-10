"""Weight of Evidence (WoE) binning and transformation (Role D - R1 Scorecard).

Quy tac chong ro ri du lieu:
    - Ranh gioi nhom (bin edges) va gia tri WoE CHI hoc tren tap Train (fit).
    - Tap Val (va sau nay la Test) CHI dung bang quy doi da hoc de bien doi (transform).
    - Quy uoc dau: WoE = ln(p_good / p_bad)
        + WoE > 0: nhom tot hon trung binh (ty le vo no thap).
        + WoE < 0: nhom rui ro cao hon trung binh (ty le vo no cao).
"""

import numpy as np
import pandas as pd

from src.data_prep import TARGET, load_split
from src.features import add_engineered_features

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

DEFAULT_CATEGORICAL_WOE = ["EDUCATION"]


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
