# Công dụng: Tạo, xếp hạng, giảm chiều và chọn đặc trưng.
# Hoạt động: Tính biến nghiệp vụ/Fisher/IV, PCA/LDA và chọn biến theo IV, SFS hoặc L1.

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_prep import (
    BILL_COLUMNS,
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    PAY_COLUMNS,
    PAYMENT_COLUMNS,
    TARGET,
    load_split,
)

# Biến định danh không được đưa trực tiếp dưới dạng mã nguyên vào mô hình tuyến tính (trang 15 PDF)
NOMINAL_COLUMNS = ("SEX", "EDUCATION", "MARRIAGE")

# Danh sách 7 đặc trưng mới (B6.2)
ENGINEERED_COLUMNS = [
    # Tỷ lệ dùng hạn mức tháng gần nhất (BILL_AMT1 / LIMIT_BAL)
    "UTIL_RATE_1", # (Nợ 50tr trên hạn mức 500tr là 10% — an toàn; nhưng nợ 50tr trên hạn mức 55tr là 91% — rất căng thẳng tài chính).
    
    # Tỷ lệ dùng hạn mức trung bình 6 tháng
    "UTIL_RATE_MEAN_6M", # (xem khách mới xài sát trần 1 tháng đột xuất hay tháng nào cũng sát trần).
    
    # Số tháng chậm trả trong 6 tháng
    "DELINQ_COUNT_6M", # (đếm số cột PAY_x > 0; quên trả 1 tháng khác hẳn với trễ 4–5 tháng).
    
    # Mức chậm trả nặng nhất trong 6 tháng
    "MAX_DELINQ_6M", # (từng để quá hạn 1 tháng khác hẳn quá hạn 3–4 tháng).
   
    # Số tháng trả chậm liên tiếp tính từ tháng gần nhất 
    "RECENT_CONSEC_DELINQ", # (trễ từ 5 tháng trước rồi đã trả lại bình thường khác hẳn với đang trễ liền tù tì 3 tháng gần đây nhất).
    
    # Xu hướng dư nợ 6 tháng
    "BILL_TREND_6M", # (> 0 là nợ đang phình to dần, < 0 là đang trả giảm dần).
    
    # Tỷ lệ thanh toán trung bình 5 cặp 
    "PAY_RATIO_MEAN_5M", # (PAY_AMT_k / BILL_AMT_{k+1}) (khách trả hết 100% sao kê hay chỉ trả nhỏ giọt 5–10% mỗi tháng)
]


def fisher_score(x, y):
    """Tính tiêu chí Fisher cho 1 cột số x với nhãn y (0/1).
    Chia 2 nhóm, tính trung bình mean() & độ rải var() mỗi nhóm
    
    Công thức: F = (mu_1 - mu_0)^2 / (var_1 + var_0)
    Giá trị càng lớn phân tách càng tốt.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or len(x_arr) != len(y_arr):
        raise ValueError("x và y phải là mảng 1 chiều có cùng độ dài.")
    if not np.isfinite(x_arr).all():
        raise ValueError("x chứa giá trị NaN hoặc Inf.")

    x_non_default = x_arr[y_arr == 0]
    x_default = x_arr[y_arr == 1]
    if len(x_non_default) < 2 or len(x_default) < 2:
        return 0.0

    mu_0 = x_non_default.mean()
    mu_1 = x_default.mean()
    var_0 = x_non_default.var(ddof=1)
    var_1 = x_default.var(ddof=1)

    numerator = (mu_1 - mu_0) ** 2
    denominator = var_1 + var_0

    if denominator == 0.0:
        return 0.0
    return float(numerator / denominator)


def compute_iv(x, y, is_categorical=False, n_bins=10):
    """Tính Information Value (IV) cho 1 cột x trên tập Train.
    Chia x thành các nhóm (bin) và đếm số Tốt, Xấu trong từng nhóm rồi tính tỷ trọng

    Công thức:
        WoE_b = ln(p_good_b / p_bad_b)
        IV    = tong((p_good_b - p_bad_b) * WoE_b)
    """
    s = pd.Series(x)
    s = s.reset_index(drop=True)

    y_s = pd.Series(y).astype(int)
    y_s = y_s.reset_index(drop=True)

    # Chia nhóm (bin): Biến phân loại giữ nguyên mã, biến số chia thành n_bins nhóm
    if is_categorical or s.nunique() <= n_bins:
        groups = s.astype(str)
    else:
        bins = pd.qcut(s, q=n_bins, duplicates="drop")
        groups = bins.astype(str)

    # Lập bảng đếm chéo: mỗi hàng 1 nhóm, cột 0 là khách tốt, 1 là vỡ nợ
    table = pd.crosstab(groups, y_s)

    if 0 in table.columns:
        good = table[0].astype(np.float64)
    else:
        good = pd.Series(0.0, index=table.index)

    if 1 in table.columns:
        bad = table[1].astype(np.float64)
    else:
        bad = pd.Series(0.0, index=table.index)

    # Smoothing +0.5 tránh chia cho 0 hoặc log(0)
    good_smooth = good + 0.5
    bad_smooth = bad + 0.5

    p_good = good_smooth / good_smooth.sum()
    p_bad = bad_smooth / bad_smooth.sum()

    woe = np.log(p_good / p_bad)
    iv = ((p_good - p_bad) * woe).sum()
    return float(iv)


def _count_recent_consecutive_late(df):
    """Đếm số tháng chậm trả liên tiếp tính từ tháng gần nhất (PAY_0 -> PAY_6).
    Với từng khách hàng đi từ tháng gần nhất lùi về tháng cũ nhất,
    mục đích xem trễ liên tục bao lâu trước khi gặp tháng không trễ
    """
    count = pd.Series(0.0, index=df.index)
    still_late = pd.Series(True, index=df.index)

    for col in PAY_COLUMNS:
        is_late_this_month = df[col] > 0
        still_late = still_late & is_late_this_month
        count = count + still_late.astype(np.float64)

    return count


def _bill_trend_6m(df):
    """Tính xu hướng tăng/giảm dư nợ qua 6 tháng (t4 -> t9).

    Công thức hệ số góc hồi quy tuyến tính t = [0, 1, 2, 3, 4, 5]:
        slope = tong((t - t_tb) * (bill - bill_tb)) / tong((t - t_tb)^2)
    """
    bill_cols_old_to_new = list(reversed(BILL_COLUMNS))
    bills = df[bill_cols_old_to_new].astype(np.float64)

    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    t_centered = t - t.mean()

    bill_mean = bills.mean(axis=1)
    bills_centered = bills.sub(bill_mean, axis=0)

    numerator = (bills_centered * t_centered).sum(axis=1)
    denominator = np.sum(t_centered ** 2)
    return numerator / denominator


def _pay_ratio_mean_5m(df):
    """Tính tỉ lệ thanh toán trung bình 5 cặp: PAY_AMT_k / BILL_AMT_(k+1)."""
    ratio_cols = {}
    for k in range(1, 6):
        pay_k = df[f"PAY_AMT{k}"].astype(np.float64)
        prev_bill = df[f"BILL_AMT{k + 1}"].astype(np.float64)

        # Chỉ chia cho những tháng có dư nợ dương (> 0), còn lại NaN
        valid_bill = prev_bill.where(prev_bill > 0)
        raw_ratio = pay_k / valid_bill
        ratio_cols[f"ratio_{k}"] = raw_ratio.clip(lower=0.0, upper=2.0)

    ratio_df = pd.DataFrame(ratio_cols, index=df.index)
    mean_ratio = ratio_df.mean(axis=1)
    return mean_ratio.fillna(1.0)


def add_engineered_features(df):
    """Tạo 7 đặc trưng nghiệp vụ mới độc lập trên từng khách hàng.

    Không dùng nhãn y và không học thống kê chéo giữa các hàng nên không gây
    rò rỉ dữ liệu khi áp dụng cho các tập Train, Val hay Test.
    """
    result = df.copy()
    limit_bal = result["LIMIT_BAL"].where(result["LIMIT_BAL"] > 0)

    # 1 & 2: Tỷ lệ sử dụng hạn mức (xử lý LIMIT_BAL <= 0 về 0.0 để không sinh NaN)
    bill_mean_6m = result[BILL_COLUMNS].mean(axis=1)
    result["UTIL_RATE_1"] = (result["BILL_AMT1"] / limit_bal).fillna(0.0)
    result["UTIL_RATE_MEAN_6M"] = (bill_mean_6m / limit_bal).fillna(0.0)

    # 3 & 4: Số tháng chậm trả và mục chậm trả nặng nhất
    is_late_table = result[PAY_COLUMNS] > 0
    result["DELINQ_COUNT_6M"] = is_late_table.sum(axis=1).astype(np.float64)

    max_pay = result[PAY_COLUMNS].max(axis=1)
    result["MAX_DELINQ_6M"] = max_pay.clip(lower=0).astype(np.float64)

    # 5, 6, 7: Chuỗi chậm trả liên tiếp, xu hướng dư nợ, tỷ lệ thanh toán
    result["RECENT_CONSEC_DELINQ"] = _count_recent_consecutive_late(result)
    result["BILL_TREND_6M"] = _bill_trend_6m(result)
    result["PAY_RATIO_MEAN_5M"] = _pay_ratio_mean_5m(result)

    return result


def rank_features(df, columns, target_col=TARGET):
    """Gọi và xếp hạng các đặc trưng qua hàm fisher, IV.
    Gom thành bảng rồi sắp xếp giảm dần theo IV
    """
    y = df[target_col].to_numpy()
    rows = []

    for col in columns:
        is_cat = col in CATEGORICAL_COLUMNS
        row = {
            "feature": col,
            "is_new": col in ENGINEERED_COLUMNS,
            "fisher": fisher_score(df[col], y),
            "iv": compute_iv(df[col], y, is_categorical=is_cat),
        }
        rows.append(row)

    ranking = pd.DataFrame(rows)
    ranking = ranking.sort_values(by="iv", ascending=False)
    ranking = ranking.reset_index(drop=True)
    return ranking


class NumpyPCA:
    """Tu cai dat PCA bang NumPy qua tri rieng cua ma tran hiep phuong sai (B6.3).

    Quy trinh:
        1. Chuan hoa z-score tren tap Train (neu standardize=True).
        2. Tinh ma tran hiep phuong sai C = (X_std^T @ X_std) / (n - 1).
        3. Tim tri rieng va vec to rieng bang np.linalg.eigh(C), sap giam dan.
        4. Chieu du lieu len k vec to rieng dau tien: Z = X_std @ V_k.
    """

    def __init__(self, n_components=None, standardize=True):
        self.n_components = n_components
        self.standardize = standardize

    def _preprocess(self, X):
        """Chuan hoa X bang mean_ va std_ da hoc tren tap Train."""
        X_arr = np.asarray(X, dtype=np.float64)
        X_centered = X_arr - self.mean_
        if self.standardize:
            return X_centered / self.std_
        return X_centered

    def fit(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X_arr.shape

        # Buoc 1: Hoc mean va std chi tren tap Train
        self.mean_ = X_arr.mean(axis=0)
        if self.standardize:
            std = X_arr.std(axis=0, ddof=0)
            self.std_ = np.where(std > 0.0, std, 1.0)
        else:
            self.std_ = np.ones(n_features, dtype=np.float64)

        X_proc = self._preprocess(X_arr)

        # Buoc 2: Ma tran hiep phuong sai (chia n - 1)
        cov_matrix = (X_proc.T @ X_proc) / (n_samples - 1)

        # Buoc 3: Tri rieng & vec to rieng (ma tran doi xung -> dung eigh)
        eigvals, eigvecs = np.linalg.eigh(cov_matrix)

        # Sap xep giam dan theo tri rieng
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        # Chuan hoa dau: thanh phan co tri tuyet doi lon nhat mang dau duong (khop B7.3)
        for j in range(n_features):
            col = eigvecs[:, j]
            max_idx = np.argmax(np.abs(col))
            if col[max_idx] < 0.0:
                eigvecs[:, j] = -col

        # Buoc 4: Giu k thanh phan chinh
        k = n_features if self.n_components is None else self.n_components
        total_var = np.sum(eigvals)

        self.all_eigenvalues_ = eigvals
        self.eigenvalues_ = eigvals[:k]
        self.explained_variance_ratio_ = self.eigenvalues_ / total_var
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)
        # Moi hang cua components_ la 1 vec to rieng (shape: k x d)
        self.components_ = eigvecs[:, :k].T
        return self

    def transform(self, X):
        X_proc = self._preprocess(X)
        return X_proc @ self.components_.T

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, Z):
        """Tai tao lai du lieu trong khong gian da chuan hoa tu toa do chieu Z."""
        Z_arr = np.asarray(Z, dtype=np.float64)
        return Z_arr @ self.components_

    def reconstruction_error(self, X):
        """Tinh sai so tai tao trung binh binh phuong (MSE) tren khong gian chuan hoa."""
        X_proc = self._preprocess(X)
        Z = X_proc @ self.components_.T
        X_reconstructed = self.inverse_transform(Z)
        return float(np.mean((X_proc - X_reconstructed) ** 2))


class NumpyLDA:
    """Tu cai dat Fisher LDA 2 lop bang NumPy (B6.3).

    Tim huong chieu don vi w sao cho ty so Fisher cua 2 lop dat cuc dai:
        S_W = (X_0 - m_0)^T (X_0 - m_0) + (X_1 - m_1)^T (X_1 - m_1)
        w   ~ S_W^(-1) (m_1 - m_0), chuan hoa ||w||_2 = 1
    """

    def __init__(self, reg=0.0):
        self.reg = reg

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        n_features = X_arr.shape[1]

        # Buoc 1: Tach 2 lop va tinh trung binh tung lop
        X0 = X_arr[y_arr == 0]
        X1 = X_arr[y_arr == 1]
        self.mean_0_ = X0.mean(axis=0)
        self.mean_1_ = X1.mean(axis=0)

        # Buoc 2: Ma tran phan tan trong lop S_W
        diff_0 = X0 - self.mean_0_
        diff_1 = X1 - self.mean_1_
        S_W = (diff_0.T @ diff_0) + (diff_1.T @ diff_1)

        if self.reg > 0.0:
            S_W = S_W + self.reg * np.eye(n_features, dtype=np.float64)

        # Buoc 3: Giai he S_W * w = (m_1 - m_0); neu suy bien (hoac gan suy bien so hoc) thi cong 1e-3 * I (khop B7.3)
        mean_diff = self.mean_1_ - self.mean_0_
        cond = float(np.linalg.cond(S_W))
        S_W_solve = (
            S_W + 1e-3 * np.eye(n_features, dtype=np.float64)
            if (not np.isfinite(cond) or cond > 1e12)
            else S_W
        )
        try:
            w = np.linalg.solve(S_W_solve, mean_diff)
        except np.linalg.LinAlgError:
            S_W_reg = S_W + 1e-3 * np.eye(n_features, dtype=np.float64)
            w = np.linalg.solve(S_W_reg, mean_diff)

        # Buoc 4: Chuan hoa do dai 1 va chon dau de lop 1 nam phia duong hon lop 0
        norm = np.linalg.norm(w)
        if norm > 0.0:
            w = w / norm
        if float(self.mean_1_ @ w) < float(self.mean_0_ @ w):
            w = -w

        self.w_ = w
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        projected = X_arr @ self.w_
        return projected.reshape(-1, 1)

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)


def select_by_iv(df_train, columns, target_col=TARGET, min_iv=0.02, top_k=None):
    """Chọn đặc trưng theo phương pháp Filter dùng Information Value (B6.4).

    Chỉ tính IV trên tập Train để tránh rò rỉ dữ liệu:
        - Giữ lại các đặc trưng có IV >= min_iv (mặc định 0.02: ngưỡng có sức dự báo yếu trở lên).
        - Nếu top_k được truyền vào, chỉ lấy tối đa top_k đặc trưng có IV cao nhất.

    Trả về:
        selected_columns: danh sách tên đặc trưng được chọn.
        ranking_df: bảng xếp hạng toàn bộ đặc trưng theo IV giảm dần.
    """
    # Bước 1: Tính IV và Fisher cho tất cả đặc trưng trên tập Train
    ranking_df = rank_features(df_train, columns, target_col=target_col)

    # Bước 2: Lọc những đặc trưng đạt ngưỡng IV tối thiểu
    is_above_threshold = ranking_df["iv"] >= min_iv
    filtered_df = ranking_df[is_above_threshold]

    # Bước 3: Giới hạn số lượng đặc trưng nếu có yêu cầu top_k
    if top_k is not None:
        filtered_df = filtered_df.head(top_k)

    # Bước 4: Lấy danh sách tên cột được chọn
    selected_columns = filtered_df["feature"].tolist()
    return selected_columns, ranking_df


def _encode_nominal_woe(train_df, y_train, other_df=None, nominal_columns=NOMINAL_COLUMNS, smoothing=0.5):
    """Mã hóa WoE chỉ học trên phần Train cho các biến định danh (SEX, EDUCATION, MARRIAGE).

    Đảm bảo không đưa trực tiếp mã số nguyên của biến định danh vào mô hình tuyến tính
    (quy định trang 15 PDF), đồng thời giữ nguyên tương ứng 1-1 giữa mỗi biến gốc và 1 cột đặc trưng.
    Mã lạ chưa từng gặp ở phần Train nhận giá trị trung tính WoE = 0.0.
    """
    tr_out = train_df.copy()
    va_out = other_df.copy() if other_df is not None else None
    y_arr = np.asarray(y_train, dtype=np.int64)
    total_good = float(np.sum(y_arr == 0))
    total_bad = float(np.sum(y_arr == 1))

    for col in nominal_columns:
        if col not in tr_out.columns:
            continue
        vals = tr_out[col].to_numpy()
        cats = np.unique(vals)
        n_cats = max(len(cats), 1)
        mapping = {}
        for cat in cats:
            mask = vals == cat
            good = float(np.sum(mask & (y_arr == 0)))
            bad = float(np.sum(mask & (y_arr == 1)))
            pg = (good + smoothing) / (total_good + smoothing * n_cats)
            pb = (bad + smoothing) / (total_bad + smoothing * n_cats)
            mapping[cat] = float(np.log(pg / pb))
        tr_out[col] = tr_out[col].map(mapping).fillna(0.0).astype(np.float64)
        if va_out is not None and col in va_out.columns:
            va_out[col] = va_out[col].map(mapping).fillna(0.0).astype(np.float64)

    if va_out is not None:
        return tr_out, va_out
    return tr_out


def _evaluate_subset_cv(X_folds, y_folds, col_indices, seed):
    """Đánh giá ROC-AUC trung bình qua StratifiedKFold cho một tập con đặc trưng.

    Mỗi fold đã được chuẩn hóa z-score riêng bằng thống kê của phần train-fold
    nên không xảy ra rò rỉ dữ liệu sang validation-fold.
    """
    fold_scores = []

    for X_tr_scaled, X_va_scaled in X_folds:
        # Chỉ lấy các cột thuộc tập con đang xét
        X_tr_sub = X_tr_scaled[:, col_indices]
        X_va_sub = X_va_scaled[:, col_indices]

        # Lấy nhãn tương ứng của fold hiện tại
        fold_idx = len(fold_scores)
        y_tr, y_va = y_folds[fold_idx]

        # Huấn luyện Logistic Regression trên train-fold
        model = LogisticRegression(
            solver="lbfgs",
            max_iter=500,
            random_state=seed,
        )
        model.fit(X_tr_sub, y_tr)

        # Dự báo xác suất lớp 1 trên validation-fold và tính ROC-AUC
        y_prob = model.predict_proba(X_va_sub)[:, 1]
        auc = roc_auc_score(y_va, y_prob)
        fold_scores.append(float(auc))

    mean_auc = float(np.mean(fold_scores))
    return mean_auc


def select_by_sfs(
    df_train,
    columns,
    target_col=TARGET,
    max_features=8,
    cv_splits=3,
    seed=2033,
    min_gain=1e-4,
    nominal_columns=NOMINAL_COLUMNS,
):
    """Chọn đặc trưng theo phương pháp Wrapper: Sequential Forward Selection (B6.4).

    Quy trình tham lam tiến (greedy forward) chỉ chạy bên trong tập Train:
        1. Chia tập Train thành cv_splits fold phân tầng (StratifiedKFold).
        2. Trong từng fold, mã hóa WoE cho các biến định danh (SEX, EDUCATION, MARRIAGE)
           và chuẩn hóa StandardScaler chỉ fit trên train-fold rồi biến đổi val-fold.
        3. Ở mỗi bước, thử thêm từng đặc trưng ứng viên vào tập đã chọn và chọn đặc trưng
           mang lại ROC-AUC trung bình cao nhất.
        4. Dừng sớm nếu mức tăng ROC-AUC nhỏ hơn min_gain hoặc đã đủ max_features.

    Trả về:
        selected_columns: danh sách đặc trưng được chọn theo thứ tự thêm vào.
        history_df: bảng lịch sử gồm các cột [step, added_feature, cv_roc_auc, gain].
    """
    # Bước 1: Chuẩn bị khung đặc trưng và nhãn y từ tập Train
    candidate_columns = list(columns)
    df_sub = df_train[candidate_columns].reset_index(drop=True)
    y_all = df_train[target_col].to_numpy(dtype=np.int64)

    # Bước 2: Chia StratifiedKFold; mã hóa WoE biến định danh & fit StandardScaler RIÊNG trong từng train-fold
    splitter = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    X_folds = []
    y_folds = []

    for train_idx, val_idx in splitter.split(df_sub, y_all):
        y_tr = y_all[train_idx]
        y_va = y_all[val_idx]
        tr_enc, va_enc = _encode_nominal_woe(
            df_sub.iloc[train_idx],
            y_tr,
            other_df=df_sub.iloc[val_idx],
            nominal_columns=nominal_columns,
        )
        X_tr_raw = tr_enc.to_numpy(dtype=np.float64)
        X_va_raw = va_enc.to_numpy(dtype=np.float64)

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_raw)
        X_va_scaled = scaler.transform(X_va_raw)

        X_folds.append((X_tr_scaled, X_va_scaled))
        y_folds.append((y_tr, y_va))

    # Bước 3: Lựa chọn tham lam từng đặc trưng một
    col_to_index = {}
    for idx, col_name in enumerate(candidate_columns):
        col_to_index[col_name] = idx

    selected_columns = []
    selected_indices = []
    remaining_columns = list(candidate_columns)
    history_rows = []

    # Ngưỡng ROC-AUC ban đầu tương ứng đoán ngẫu nhiên (0.5)
    current_best_auc = 0.5
    max_steps = min(max_features, len(candidate_columns))

    for step in range(1, max_steps + 1):
        best_feature = None
        best_score = -1.0

        for col_name in remaining_columns:
            trial_indices = selected_indices + [col_to_index[col_name]]
            score = _evaluate_subset_cv(X_folds, y_folds, trial_indices, seed)

            if score > best_score:
                best_score = score
                best_feature = col_name

        gain = best_score - current_best_auc

        # Dừng sớm nếu không còn cải thiện đáng kể
        if gain < min_gain:
            break

        selected_columns.append(best_feature)
        selected_indices.append(col_to_index[best_feature])
        remaining_columns.remove(best_feature)
        current_best_auc = best_score

        history_rows.append(
            {
                "step": step,
                "added_feature": best_feature,
                "cv_roc_auc": round(best_score, 6),
                "gain": round(gain, 6),
            }
        )

    history_df = pd.DataFrame(
        history_rows,
        columns=["step", "added_feature", "cv_roc_auc", "gain"],
    )
    return selected_columns, history_df


def select_by_l1(
    df_train,
    columns,
    target_col=TARGET,
    C=0.05,
    seed=2033,
    tol=1e-4,
    nominal_columns=NOMINAL_COLUMNS,
):
    """Chọn đặc trưng theo phương pháp Embedded: Logistic Regression phạt L1 (B6.4).

    Mã hóa WoE cho các biến định danh (SEX, EDUCATION, MARRIAGE), chuẩn hóa z-score
    và huấn luyện mô hình L1 hoàn toàn trên tập Train:
        - Mã hóa WoE trên Train cho biến định danh để không đưa mã số nguyên trực tiếp vào mô hình tuyến tính.
        - Chuẩn hóa bằng StandardScaler để các hệ số cùng thang đo trước khi phạt L1.
        - Dùng l1_ratio=1 với solver='liblinear' (chuẩn của scikit-learn 1.8 cho phạt L1).
        - Phạt L1 kéo hệ số các đặc trưng ít quan trọng về đúng 0; chỉ giữ cột có |coef| > tol.

    Trả về:
        selected_columns: danh sách đặc trưng được giữ lại (theo |coef| giảm dần).
        coef_df: bảng hệ số toàn bộ đặc trưng sắp xếp theo |coef| giảm dần.
    """
    # Bước 1: Mã hóa WoE biến định danh trên Train và lấy ma trận X, nhãn y
    feature_list = list(columns)
    y_train = df_train[target_col].to_numpy(dtype=np.int64)
    tr_enc = _encode_nominal_woe(df_train[feature_list], y_train, nominal_columns=nominal_columns)
    X_train = tr_enc.to_numpy(dtype=np.float64)

    # Bước 2: Đóng gói Pipeline gồm StandardScaler + LogisticRegression phạt L1
    l1_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    l1_ratio=1,
                    solver="liblinear",
                    C=C,
                    random_state=seed,
                    max_iter=1000,
                ),
            ),
        ]
    )
    l1_pipeline.fit(X_train, y_train)

    # Bước 3: Trích xuất hệ số hồi quy và lập bảng kết quả
    clf = l1_pipeline.named_steps["clf"]
    coefs = clf.coef_[0]

    rows = []
    for col_name, coef_val in zip(feature_list, coefs):
        abs_val = float(abs(coef_val))
        rows.append(
            {
                "feature": col_name,
                "coef": float(coef_val),
                "abs_coef": abs_val,
                "selected": abs_val > tol,
            }
        )

    coef_df = pd.DataFrame(rows)
    coef_df = coef_df.sort_values(by="abs_coef", ascending=False)
    coef_df = coef_df.reset_index(drop=True)

    # Bước 4: Lấy danh sách đặc trưng có |coef| > tol
    selected_mask = coef_df["abs_coef"] > tol
    selected_columns = coef_df[selected_mask]["feature"].tolist()
    return selected_columns, coef_df


if __name__ == "__main__":
    from sklearn.decomposition import PCA as SklearnPCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SklearnLDA

    train_df = load_split("train", "data/processed")
    train_fe = add_engineered_features(train_df)

    all_cols = FEATURE_COLUMNS + ENGINEERED_COLUMNS
    table = rank_features(train_fe, all_cols)

    print("=== TOP 10 DAC TRUNG MANH NHAT TREN TAP TRAIN (THEO IV) ===")
    print(table.head(10).to_string(index=False))

    # Kiem chung PCA tren 6 cot BILL_AMT va 6 cot PAY_AMT (B6.3)
    for group_name, cols in [("BILL_AMT1..6", BILL_COLUMNS), ("PAY_AMT1..6", PAYMENT_COLUMNS)]:
        X_group = train_df[cols].to_numpy(dtype=np.float64)
        my_pca = NumpyPCA(standardize=True).fit(X_group)

        X_scaled = StandardScaler().fit_transform(X_group)
        sk_pca = SklearnPCA().fit(X_scaled)

        max_eig_diff = float(np.max(np.abs(my_pca.eigenvalues_ - sk_pca.explained_variance_)))
        print(f"\n=== PCA TREN {group_name} ===")
        print(f"Sai so tri rieng lon nhat so voi sklearn: {max_eig_diff:.2e} (yeu cau <= 1e-6)")
        print("Ty le phuong sai giai thich:", np.round(my_pca.explained_variance_ratio_, 4))
        print("Ty le phuong sai tich luy  :", np.round(my_pca.cumulative_variance_ratio_, 4))
        print("Loadings PC1:", np.round(my_pca.components_[0], 4))

    # Kiem chung LDA 2 lop tren 6 cot BILL_AMT + 6 cot PAY_AMT
    X_lda = train_df[BILL_COLUMNS + PAYMENT_COLUMNS].to_numpy(dtype=np.float64)
    y_train = train_df[TARGET].to_numpy()
    my_lda = NumpyLDA().fit(X_lda, y_train)
    z_my = my_lda.transform(X_lda).ravel()

    sk_lda = SklearnLDA().fit(X_lda, y_train)
    z_sk = sk_lda.transform(X_lda).ravel()
    corr = float(np.abs(np.corrcoef(z_my, z_sk)[0, 1]))
    print(f"\n=== LDA 2 LOP TREN BILL_AMT + PAY_AMT ===")
    print(f"He so tuong quan |corr| voi sklearn LDA: {corr:.10f}")
    print(f"Fisher score cua truc chieu LDA: {fisher_score(z_my, y_train):.6f}")

    # Kiem chung 3 phuong phap chon dac trung tren tap Train (B6.4)
    print("\n=== B6.4: CHON DAC TRUNG TREN TAP TRAIN (30 DAC TRUNG) ===")

    t0 = time.perf_counter()
    iv_selected, iv_table = select_by_iv(train_fe, all_cols, min_iv=0.02)
    t_iv = time.perf_counter() - t0
    print(f"\n[1] Filter - IV (min_iv=0.02): chon {len(iv_selected)}/{len(all_cols)} cot ({t_iv:.2f}s)")
    print("    Selected:", iv_selected)

    t0 = time.perf_counter()
    sfs_selected, sfs_history = select_by_sfs(
        train_fe,
        all_cols,
        max_features=8,
        cv_splits=3,
        seed=2033,
        min_gain=1e-4,
    )
    t_sfs = time.perf_counter() - t0
    print(f"\n[2] Wrapper - SFS (max_features=8, 3-fold CV): chon {len(sfs_selected)} cot ({t_sfs:.2f}s)")
    print("    Selected:", sfs_selected)
    print(sfs_history.to_string(index=False))

    t0 = time.perf_counter()
    l1_selected, l1_coef_df = select_by_l1(train_fe, all_cols, C=0.05, seed=2033, tol=1e-4)
    t_l1 = time.perf_counter() - t0
    print(f"\n[3] Embedded - L1 LogisticRegression (C=0.05): chon {len(l1_selected)}/{len(all_cols)} cot ({t_l1:.2f}s)")
    print("    Selected:", l1_selected)
    print("    Top 10 |coef|:")
    print(l1_coef_df.head(10).to_string(index=False))
