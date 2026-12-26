# Công dụng: Tạo thống kê và hình khám phá dữ liệu.
# Hoạt động: Phân tích Train rồi xuất bảng, biểu đồ, nhận xét và thông tin truy vết.

"""Train-only EDA with quantitative observations and artifact provenance."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_prep import BILL_COLUMNS, NUMERIC_COLUMNS, PAY_COLUMNS, PAYMENT_COLUMNS, TARGET


def generate_eda(train_raw, output_dir):
    output_dir = Path(output_dir)
    figures, tables = output_dir / "figures", output_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    records = []
    observations = []
    plt.rcParams.update({"figure.dpi": 120, "font.size": 10})

    def table(frame, name):
        frame.to_csv(tables / name, index=False, encoding="utf-8-sig")
        records.append({"artifact": f"tables/{name}", "requirement": "B1.3",
                        "producer": "src/eda.py:generate_eda", "split": "train"})

    def figure(fig, name, note):
        fig.tight_layout()
        fig.savefig(figures / name)
        plt.close(fig)
        records.append({"artifact": f"figures/{name}", "requirement": "B1.3",
                        "producer": "src/eda.py:generate_eda", "split": "train"})
        observations.append({"figure": name, "split": "train", "observation": note})

    table(train_raw.describe().T.rename_axis("variable").reset_index(), "train_descriptive.csv")
    quality = []
    for column in train_raw.columns:
        values = train_raw[column]
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        quality.append({"variable": column, "missing": int(values.isna().sum()),
                        "unique": int(values.nunique()), "min": values.min(), "max": values.max(),
                        "negative_count": int((values < 0).sum()), "zero_count": int((values == 0).sum()),
                        "iqr_outlier_count": int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
                        if column in NUMERIC_COLUMNS else None})
    table(pd.DataFrame(quality), "train_quality.csv")

    counts = train_raw[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Non-default (0)", "Default (1)"], counts.to_numpy(), color=["#3c78a8", "#c45a45"])
    ax.set(xlabel="Next-month outcome", ylabel="Customers", title="Training label distribution")
    for i, count in enumerate(counts):
        ax.text(i, count, f"{count:,} ({count/len(train_raw):.2%})", ha="center", va="bottom")
    ax.set_ylim(0, counts.max() * 1.15)
    figure(fig, "fig_1_1_train_labels.png",
           f"Train có {len(train_raw):,} khách hàng; vỡ nợ {counts[1]:,} ({counts[1]/len(train_raw):.2%}); "
           f"đoán toàn bộ không vỡ nợ đạt accuracy {counts[0]/len(train_raw):.2%}, nên không dùng accuracy làm chỉ số chính.")

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(train_raw.LIMIT_BAL.min(), train_raw.LIMIT_BAL.max(), 35)
    medians = []
    for label in [0, 1]:
        values = train_raw.loc[train_raw[TARGET] == label, "LIMIT_BAL"]
        ax.hist(values, bins=bins, density=True, alpha=0.5, label=f"default={label}")
        medians.append(values.median())
    ax.set(xlabel="Credit limit (TWD)", ylabel="Density (1/TWD)", title="Credit limit by outcome — Train")
    ax.legend()
    figure(fig, "fig_1_2_train_limit.png",
           f"Trung vị LIMIT_BAL: không vỡ nợ {medians[0]:,.0f} TWD; vỡ nợ {medians[1]:,.0f} TWD. "
           "Phân bố được chuẩn hóa mật độ để so sánh hai lớp khác kích thước; không suy diễn nhân quả.")

    rates = train_raw.groupby("PAY_0")[TARGET].agg(["count", "mean"]).reset_index()
    table(rates, "train_pay0_default_rates.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(rates.PAY_0.astype(str), rates["mean"])
    ax.set(xlabel="PAY_0 code (undocumented -2/0 retained)", ylabel="Default rate",
           title="September repayment status — Train", ylim=(0, 1.12))
    for i, row in rates.iterrows():
        ax.text(i, row["mean"] + 0.02, f"n={int(row['count'])}", ha="center", fontsize=8)
    ontime = rates.loc[rates.PAY_0 == -1].iloc[0]
    late = rates.loc[rates.PAY_0 == 2].iloc[0]
    figure(fig, "fig_1_3_train_pay0.png",
           f"PAY_0=-1: tỷ lệ vỡ nợ {ontime['mean']:.2%} (n={int(ontime['count'])}); "
           f"PAY_0=2: {late['mean']:.2%} (n={int(late['count'])}). Các mã ít mẫu cần được diễn giải thận trọng.")

    corr = train_raw[NUMERIC_COLUMNS].corr()
    table(corr.rename_axis("variable").reset_index(), "train_numeric_correlation.csv")
    fig, ax = plt.subplots(figsize=(11, 9))
    heat = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.set_title("Pearson correlation of numeric variables — Train")
    fig.colorbar(heat, ax=ax, label="Pearson r")
    figure(fig, "fig_1_4_train_correlation.png",
           f"Tương quan Pearson BILL_AMT1–BILL_AMT2 = {corr.loc['BILL_AMT1','BILL_AMT2']:.4f}; "
           "cần kiểm tra dư thừa bằng PCA/chọn đặc trưng ở B6; không đưa ID hay mã định danh vào tương quan này.")

    anomalies = []
    for column, undocumented in [("EDUCATION", [0, 5, 6]), ("MARRIAGE", [0])] + [(c, [-2, 0]) for c in PAY_COLUMNS]:
        for code in undocumented:
            n = int((train_raw[column] == code).sum())
            anomalies.append({"variable": column, "code": code, "count": n, "fraction": n / len(train_raw)})
    table(pd.DataFrame(anomalies), "train_undocumented_codes.csv")
    pay_check = []
    for status, bill, payment in zip(PAY_COLUMNS, BILL_COLUMNS, PAYMENT_COLUMNS):
        for code, group in train_raw.groupby(status):
            pay_check.append({"variable": status, "code": code, "n": len(group),
                              "bill_median": group[bill].median(), "payment_median": group[payment].median(),
                              "bill_zero_rate": float((group[bill] == 0).mean()),
                              "payment_zero_rate": float((group[payment] == 0).mean()),
                              "bill_negative_rate": float((group[bill] < 0).mean())})
    table(pd.DataFrame(pay_check), "train_pay_code_crosscheck.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, column in zip(axes, ["EDUCATION", "MARRIAGE"]):
        freq = train_raw[column].value_counts().sort_index()
        ax.bar(freq.index.astype(str), freq.values)
        ax.set(xlabel=f"Original {column} code", ylabel="Customers", title=f"{column} — Train")
    education_bad = int(train_raw.EDUCATION.isin([0, 5, 6]).sum())
    marriage_bad = int((train_raw.MARRIAGE == 0).sum())
    figure(fig, "fig_1_5_train_codes.png",
           f"EDUCATION mã 0/5/6 có {education_bad} mẫu ({education_bad/len(train_raw):.2%}); "
           f"MARRIAGE=0 có {marriage_bad} mẫu. Gộp mã học vấn không được mô tả thành nhóm riêng; giữ MARRIAGE=0 riêng.")
    table(pd.DataFrame(observations), "eda_observations.csv")
    return records
