# Công dụng: Đóng gói phép biến đổi đặc trưng và mô hình.
# Hoạt động: Fit mã hóa, chuẩn hóa, PCA hoặc chọn IV trên Train rồi tái sử dụng để dự đoán.

"""Serializable Train-fitted feature maps shared by comparisons and final inference."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_prep import (FEATURE_COLUMNS, NUMERIC_COLUMNS, CATEGORICAL_COLUMNS,
                           BILL_COLUMNS, PAYMENT_COLUMNS, TARGET)
from src.features import add_engineered_features, ENGINEERED_COLUMNS, NumpyPCA, select_by_iv


class LinearFeatureMap:
    def __init__(self, kind="original_baseline", exclude_sensitive=False):
        if kind not in {"original_baseline", "original_plus_7_new", "pca_bill2_pay5", "iv_selected"}:
            raise ValueError("Unknown feature representation.")
        self.kind, self.exclude_sensitive = kind, exclude_sensitive

    def _frame(self, frame):
        return add_engineered_features(frame) if self.kind in {"original_plus_7_new", "iv_selected"} else frame

    def fit(self, train):
        frame = self._frame(train)
        numeric, categorical = list(NUMERIC_COLUMNS), list(CATEGORICAL_COLUMNS)
        self.selected_columns_ = list(FEATURE_COLUMNS)
        if self.kind == "original_plus_7_new":
            numeric += list(ENGINEERED_COLUMNS)
        elif self.kind == "iv_selected":
            selected, self.iv_table_ = select_by_iv(frame, list(FEATURE_COLUMNS)+list(ENGINEERED_COLUMNS),
                                                   target_col=TARGET, min_iv=.02)
            numeric = [c for c in selected if c not in CATEGORICAL_COLUMNS]
            categorical = [c for c in selected if c in CATEGORICAL_COLUMNS]
        elif self.kind == "pca_bill2_pay5":
            numeric = ["LIMIT_BAL", "AGE"]
            self.bill_pca_ = NumpyPCA(n_components=2, standardize=True).fit(frame[BILL_COLUMNS].to_numpy(float))
            self.pay_pca_ = NumpyPCA(n_components=5, standardize=True).fit(frame[PAYMENT_COLUMNS].to_numpy(float))
        if self.exclude_sensitive:
            numeric = [c for c in numeric if c not in {"SEX", "MARRIAGE", "AGE"}]
            categorical = [c for c in categorical if c not in {"SEX", "MARRIAGE", "AGE"}]
        self.selected_columns_ = numeric + categorical
        self.preprocessor_ = ColumnTransformer([
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)
        ]).fit(frame)
        self.feature_names_ = self.preprocessor_.get_feature_names_out().tolist()
        if self.kind == "pca_bill2_pay5":
            self.feature_names_ = ["BILL_PC1", "BILL_PC2"] + [f"PAY_PC{i+1}" for i in range(5)] + self.feature_names_
        return self

    def transform(self, frame):
        frame = self._frame(frame)
        X = self.preprocessor_.transform(frame)
        if self.kind == "pca_bill2_pay5":
            X = np.column_stack([self.bill_pca_.transform(frame[BILL_COLUMNS].to_numpy(float)),
                                 self.pay_pca_.transform(frame[PAYMENT_COLUMNS].to_numpy(float)), X])
        return np.asarray(X, dtype=np.float64)


class FittedPredictor:
    """Raw-frame adapter for a frozen model. No fitting occurs during inference."""
    def __init__(self, model, transform, *, probabilities=True):
        self.model, self.transformer, self.probabilities = model, transform, probabilities

    def scores(self, frame):
        X = self.transformer.transform(frame)
        if self.probabilities:
            return self.model.predict_proba(X)
        return self.model.decision_function(X)
