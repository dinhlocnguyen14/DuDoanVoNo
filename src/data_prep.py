# Công dụng: Đọc, làm sạch và chia dữ liệu khách hàng.
# Hoạt động: Kiểm tra schema, xử lý mã, chia phân tầng và tạo bộ tiền xử lý học trên Train.

"""Canonical schema, deterministic splits and train-only preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "default"
PAY_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]
FEATURE_COLUMNS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_COLUMNS + BILL_COLUMNS + PAYMENT_COLUMNS
CATEGORICAL_COLUMNS = ["SEX", "EDUCATION", "MARRIAGE"] + PAY_COLUMNS
NUMERIC_COLUMNS = [name for name in FEATURE_COLUMNS if name not in CATEGORICAL_COLUMNS]


def read_data(path):
    frame = pd.read_excel(path, header=1, engine="xlrd")
    frame.columns = frame.columns.astype(str).str.strip()
    frame = frame.rename(columns={"default payment next month": TARGET})
    expected = ["ID"] + FEATURE_COLUMNS + [TARGET]
    if set(frame.columns) != set(expected):
        raise ValueError(f"Unexpected columns: {frame.columns.tolist()}")
    frame = frame[expected].apply(pd.to_numeric, errors="raise")
    if frame.shape != (30000, 25):
        raise ValueError(f"Expected 30000 x 25 workbook, got {frame.shape}")
    if frame.isna().any().any() or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Missing/non-finite values detected; review policy before proceeding.")
    if not frame["ID"].is_unique or set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("IDs must be unique and targets must be binary 0/1.")
    if not np.equal(frame.to_numpy(), np.floor(frame.to_numpy())).all():
        raise ValueError("Unexpected fractional values in the original integer dataset.")
    return frame.astype("int64")


def clean_features(frame):
    """Fixed semantic mapping; no statistics or labels are learned here.

    EDUCATION 0/5/6 -> 0 (undocumented), keep 4 (other) separate.
    MARRIAGE 0 stays an explicit undocumented category.
    PAY -2/0 stay distinct categories; no unsupported semantic relabeling.
    Monetary outliers, negatives and zero balances are preserved.
    """
    result = frame.copy()
    result["EDUCATION"] = result["EDUCATION"].replace({5: 0, 6: 0})
    return result


def split_data(frame, seed):
    """60/20/20, stratified twice; preserve split order for the B7 sampling rule."""
    train, remainder = train_test_split(
        frame, test_size=0.4, stratify=frame[TARGET], random_state=seed
    )
    val, test = train_test_split(
        remainder, test_size=0.5, stratify=remainder[TARGET], random_state=seed
    )
    splits = {name: part.reset_index(drop=True) for name, part in
              [("train", train), ("val", val), ("test", test)]}
    ids = [set(part["ID"]) for part in splits.values()]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Customer overlap across splits.")
    if set.union(*ids) != set(frame["ID"]):
        raise ValueError("Split did not preserve all customers.")
    return splits


def split_summary(splits):
    return pd.DataFrame([
        {"split": name, "rows": len(part), "non_default": int((part[TARGET] == 0).sum()),
         "default": int(part[TARGET].sum()), "default_rate": float(part[TARGET].mean())}
        for name, part in splits.items()
    ])


def make_preprocessor():
    """PAY is one-hot encoded until its undocumented codes are understood."""
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                      dtype=np.float64), CATEGORICAL_COLUMNS),
    ], remainder="drop", verbose_feature_names_out=True)


def load_split(name, processed_dir, *, allow_test=False):
    """Default development access excludes Test; explicit opt-in at final evaluation."""
    if name not in {"train", "val", "test"}:
        raise ValueError("Unknown split.")
    if name == "test" and not allow_test:
        raise ValueError("Test is reserved for final evaluation; pass allow_test=True explicitly.")
    return pd.read_csv(Path(processed_dir) / f"{name}.csv")


def data_dictionary():
    rows = []
    def add(name, meaning, unit, scale, codes=""):
        rows.append({"variable": name, "meaning": meaning, "unit": unit,
                     "dtype": "int64", "scale": scale, "codes_or_note": codes})
    add("ID", "Định danh khách hàng; không dùng làm đặc trưng", "", "định danh")
    add("LIMIT_BAL", "Hạn mức tín dụng", "TWD", "tỉ lệ")
    add("SEX", "Giới tính theo mã dữ liệu", "", "định danh", "1: nam; 2: nữ")
    add("EDUCATION", "Trình độ học vấn", "", "định danh",
        "1: sau đại học; 2: đại học; 3: phổ thông; 4: khác; 0/5/6: không được mô tả, gộp 0")
    add("MARRIAGE", "Tình trạng hôn nhân", "", "định danh",
        "1: kết hôn; 2: độc thân; 3: khác; 0: không được mô tả")
    add("AGE", "Tuổi", "năm", "tỉ lệ")
    for index, name in enumerate(PAY_COLUMNS):
        add(name, f"Trạng thái trả nợ tháng {9-index}/2005", "tháng chậm trả", "hỗn hợp",
            "-1: trả đúng hạn; 1..9: mức chậm trả; -2/0 chưa gán nghĩa; one-hot trong baseline")
    for index, name in enumerate(BILL_COLUMNS):
        add(name, f"Số dư sao kê tháng {9-index}/2005", "TWD", "tỉ lệ (số dư có dấu)",
            "Giữ giá trị âm và 0; không tự động cắt ngoại lai")
    for index, name in enumerate(PAYMENT_COLUMNS):
        add(name, f"Số tiền thanh toán tháng {9-index}/2005", "TWD", "tỉ lệ")
    add(TARGET, "Vỡ nợ tháng kế tiếp", "", "nhị phân", "1: vỡ nợ; 0: không vỡ nợ")
    return pd.DataFrame(rows)
