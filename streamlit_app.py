# Công dụng: Hiển thị giao diện khám phá dữ liệu và mô hình vỡ nợ.
# Hoạt động: Đọc kết quả đã kiểm tra, hiển thị bảng/biểu đồ và xuất báo cáo bằng Streamlit.

"""Credit risk research dashboard. Run with streamlit run streamlit_app.py."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

import src.dashboard as _dashboard
from src.dashboard import (
    ROOT,
    comparison_png,
    csv_bytes,
    excel_bytes,
    read_json,
    report_tables,
)
from src.evaluate import binary_metrics, select_threshold_on_val

# ---------------------------------------------------------------------------
# Page Config & Executive Light Theme CSS (Projector-ready, WCAG AA contrast)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Lab · Nhóm 07",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#0F172A"
SLATE = "#475569"
TEAL = "#0D9488"
TEAL_DARK = "#0F766E"
AMBER = "#D97706"
BORDER = "#E2E8F0"
PAGE_BG = "#F8FAFC"

st.markdown(
    """
<style>
:root {
  --bg: #F8FAFC;
  --surface: #FFFFFF;
  --navy: #0F172A;
  --slate: #475569;
  --teal: #0D9488;
  --amber: #D97706;
  --border: #E2E8F0;
}

.stApp {
  background-color: var(--bg);
  color: var(--navy);
}

.block-container {
  max-width: 1400px;
  padding-top: 1.75rem;
  padding-bottom: 3rem;
}

h1, h2, h3 {
  color: var(--navy);
  letter-spacing: -0.025em;
}

/* KPI Metric Cards */
[data-testid="stMetric"] {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  transition: border-color 150ms ease, box-shadow 150ms ease;
}

[data-testid="stMetric"]:hover {
  border-color: #CBD5E1;
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
}

[data-testid="stMetricLabel"] {
  color: var(--slate);
  font-size: 0.8rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

[data-testid="stMetricValue"] {
  color: var(--navy);
  font-variant-numeric: tabular-nums;
  font-weight: 700;
  font-size: 1.6rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--surface);
  border-right: 1px solid var(--border);
}

/* Focus rings for accessibility */
button:focus-visible, input:focus-visible, select:focus-visible, [role="tab"]:focus-visible {
  outline: 2px solid var(--teal) !important;
  outline-offset: 2px !important;
}

/* Custom Executive Components */
.brand-box {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 4px 0 8px;
}

.brand-name {
  font-size: 0.98rem;
  font-weight: 800;
  color: var(--navy);
  letter-spacing: 0.03em;
  line-height: 1.15;
}

.brand-sub {
  font-size: 0.74rem;
  color: var(--slate);
  font-weight: 500;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 10px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 600;
  border: 1px solid var(--border);
  background: #F1F5F9;
  color: var(--navy);
  margin: 2px 4px 2px 0;
  font-variant-numeric: tabular-nums;
}

.status-pill.teal {
  background: #F0FDFA;
  border-color: #99F6E4;
  color: #0F766E;
}

.status-pill.amber {
  background: #FFFBEB;
  border-color: #FDE68A;
  color: #B45309;
}

.status-pill.navy {
  background: #0F172A;
  border-color: #0F172A;
  color: #FFFFFF;
}

.eyebrow {
  color: var(--teal);
  font-weight: 700;
  letter-spacing: 0.11em;
  font-size: 0.76rem;
  text-transform: uppercase;
  margin-bottom: 2px;
}

.hero-banner {
  background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
  color: #FFFFFF;
  padding: 24px 28px;
  border-radius: 14px;
  border-left: 4px solid var(--teal);
  margin-bottom: 20px;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.10);
}

.hero-banner h2 {
  color: #FFFFFF;
  margin: 0 0 6px;
  font-size: 1.45rem;
  padding: 0;
}

.hero-banner p {
  color: #CBD5E1;
  font-size: 0.94rem;
  margin: 0 0 14px;
  max-width: 780px;
}

.hero-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.hero-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 600;
  background: rgba(255, 255, 255, 0.10);
  border: 1px solid rgba(255, 255, 255, 0.18);
  color: #F8FAFC;
  font-variant-numeric: tabular-nums;
}

.hero-pill.accent {
  background: rgba(13, 148, 136, 0.25);
  border-color: rgba(45, 212, 191, 0.45);
  color: #CCFBF1;
}

.exec-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
  margin-bottom: 12px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.exec-card.teal-accent { border-left: 3.5px solid var(--teal); }
.exec-card.amber-accent { border-left: 3.5px solid var(--amber); }
.exec-card.navy-accent { border-left: 3.5px solid var(--navy); }

.exec-card-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
  font-size: 0.9rem;
  color: var(--navy);
  margin-bottom: 6px;
}

.exec-card-body {
  font-size: 0.87rem;
  color: var(--slate);
  line-height: 1.55;
  margin: 0;
}

.finding-item {
  background: #F8FAFC;
  border: 1px solid var(--border);
  border-left: 3px solid var(--teal);
  border-radius: 8px;
  padding: 10px 12px;
  margin-bottom: 8px;
  font-size: 0.87rem;
  color: var(--navy);
  line-height: 1.5;
}

.export-bar {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
  margin-top: 12px;
}

.footer-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 0.78rem;
  color: var(--slate);
  padding-top: 8px;
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# SVG Icons (inline, accessible, zero emojis)
# ---------------------------------------------------------------------------
SVG_LOGO = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
    '<rect width="32" height="32" rx="8" fill="#0F172A"/>'
    '<path d="M8 21L13.5 14.5L18 18L24 10" stroke="#2DD4BF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="24" cy="10" r="2.2" fill="#2DD4BF"/>'
    "</svg>"
)
SVG_SHIELD = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
)
SVG_SCALE = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#D97706" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 3v18"/><path d="M5 7h14"/><path d="M5 7l-2 6h4l-2-6z"/><path d="M19 7l-2 6h4l-2-6z"/></svg>'
)
SVG_LAYERS = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#0F172A" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/>'
    '<polyline points="2 12 12 17 22 12"/></svg>'
)
SVG_INSIGHT = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
    '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
)

# ---------------------------------------------------------------------------
# Constants (Exact test_dashboard.py contract preserved)
# ---------------------------------------------------------------------------
PAGES = [
    "Tổng quan dữ liệu",
    "Khám phá dữ liệu",
    "Kết quả mô hình",
    "So sánh & xuất báo cáo",
    "MLP & Phân tích B5 / B6.5",
]

LABELS = {
    "roc_auc": "ROC-AUC",
    "gini": "Gini",
    "ks": "KS",
    "brier": "Brier",
    "log_loss": "Log-loss",
    "cost_total": "Tổng chi phí",
    "cost_per_customer": "Chi phí / khách hàng",
}

HIGHER_IS_BETTER = {"roc_auc", "gini", "ks"}


# ---------------------------------------------------------------------------
# Helpers & Session-Scoped Caches (fast reruns + AppTest patch compatibility)
# ---------------------------------------------------------------------------
def clear_ui_caches():
    for cache_key in ("_experiments_cache", "_tables_cache", "_json_cache", "_threshold_curve_cache"):
        st.session_state.pop(cache_key, None)


def get_experiments():
    if "_experiments_cache" not in st.session_state:
        st.session_state["_experiments_cache"] = _dashboard.load_experiments()
    return st.session_state["_experiments_cache"]


def cached_json(path):
    cache = st.session_state.setdefault("_json_cache", {})
    key = str(path)
    if key not in cache:
        cache[key] = read_json(path)
    return cache[key]


def table_file(name, required=True):
    cache = st.session_state.setdefault("_tables_cache", {})
    if name in cache:
        return cache[name].copy()
    path = ROOT / "results/tables" / name
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError) as exc:
        if required:
            st.warning(f"Chưa đọc được {name}: {exc}")
            st.code(r".\.venv\Scripts\python.exe run_all.py --seed 2033")
        return None
    cache[name] = frame
    return frame.copy()


def get_threshold_analysis(exp_key, y_arr, pd_arr):
    cache = st.session_state.setdefault("_threshold_curve_cache", {})
    if exp_key not in cache:
        best, curve = select_threshold_on_val(y_arr, pd_arr)
        cache[exp_key] = (best, curve.sort_values("threshold").reset_index(drop=True))
    return cache[exp_key]


def chart(fig, *, alt, height=None):
    layout_kwargs = dict(
        template="plotly_white",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=13, color=NAVY),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=18, r=28, t=42, b=28),
        hoverlabel=dict(bgcolor=NAVY, font_color="#FFFFFF"),
    )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, alt=alt)


def metrics_row(metrics, keys):
    for col, key in zip(st.columns(len(keys)), keys):
        value = metrics.get(key)
        text = (
            "Không áp dụng"
            if value is None or pd.isna(value)
            else (f"{value:,.0f}" if key == "cost_total" else f"{value:.4f}")
        )
        col.metric(LABELS.get(key, key), text)


def exp_label(key):
    friendly = {
        "baseline_constant_val": "Baseline · Xác suất hằng",
        "b5_mlp_best_numpy": "B5 · NumpyMLP Tốt nhất (32,)",
        "b5_mlp_sklearn_ref": "B5 · sklearn MLPClassifier (32,)",
        "CREDIT_logistic_original": "B6.5 · Logistic (i) Biến gốc",
        "CREDIT_logistic_engineered": "B6.5 · Logistic (ii) Gốc + 7 biến mới",
        "CREDIT_logistic_pca": "B6.5 · Logistic (iii) PCA",
        "CREDIT_logistic_iv": "B6.5 · Logistic (iv) Chọn lọc IV",
        "CREDIT_scorecard": "R1 · Thẻ điểm tín dụng WoE (Scorecard)",
    }
    return friendly.get(key, key)


def summarize_experiment_families(experiments_map):
    groups = []
    keys = list(experiments_map)
    if "baseline_constant_val" in experiments_map:
        groups.append("Baseline")
    b3_count = sum(k.startswith("B3_") for k in keys)
    if b3_count:
        groups.append(f"B3 Logistic ({b3_count})")
    b4_count = sum(k.startswith("B4_") for k in keys)
    if b4_count:
        groups.append(f"B4 PLA/Pocket ({b4_count})")
    b5_count = sum(k.startswith("b5_") for k in keys)
    if b5_count:
        groups.append(f"B5 MLP ({b5_count})")
    credit_count = sum(k.startswith("CREDIT_") for k in keys)
    if credit_count:
        groups.append(f"B6.5 & R1 Scorecard ({credit_count})")
    return ", ".join(groups) if groups else "chưa có thí nghiệm"


# Load experiments once per session for sidebar live badge & model pages (never reads test.csv)
experiments, experiment_errors = get_experiments()

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div class="brand-box">
          {SVG_LOGO}
          <div>
            <div class="brand-name">CREDIT LAB · NHÓM 07</div>
            <div class="brand-sub">Fintech Credit Risk Analytics</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    page = st.radio("Không gian nghiên cứu", PAGES, key="page")
    st.divider()
    st.markdown(
        f"""
        <div style="margin-bottom: 10px;">
          <span class="status-pill teal">{len(experiments)} thí nghiệm hợp lệ</span>
          <span class="status-pill amber">Train / Val Only · Test Locked</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Nhóm 07 · Seed cố định 2033 · Giao diện: Nguyễn Đình Lộc")
    if st.button("Đọc lại kết quả", width="stretch"):
        clear_ui_caches()
        st.rerun()

# ---------------------------------------------------------------------------
# Page Header
# ---------------------------------------------------------------------------
st.markdown('<div class="eyebrow">DỰ BÁO VỠ NỢ &amp; CHẤM ĐIỂM TÍN DỤNG · ĐỀ 2</div>', unsafe_allow_html=True)
st.title(page)
st.caption("UCI Default of Credit Card Clients (30.000 khách hàng) · Nhóm 07 · Seed 2033")


# ---------------------------------------------------------------------------
# Page 1: Tổng quan dữ liệu
# ---------------------------------------------------------------------------
def overview():
    st.markdown(
        """
        <div class="hero-banner">
          <h2>Từ dữ liệu thẻ tín dụng đến quyết định can thiệp rủi ro</h2>
          <p>Khám phá hành vi trả nợ, kiểm chứng mô hình học máy thuần NumPy và tối ưu chi phí quyết định trên cùng bộ chia phân tầng đã khóa.</p>
          <div class="hero-pills">
            <span class="hero-pill accent">SEED = 2033</span>
            <span class="hero-pill">60 / 20 / 20 Stratified</span>
            <span class="hero-pill">Test Locked (1 lần đánh giá cuối)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary = table_file("split_summary.csv")
    if summary is None:
        return

    train = summary.loc[summary.split == "train"].iloc[0]
    cols = st.columns(4)
    kpi_items = [
        ("Tổng khách hàng", f"{summary.rows.sum():,}"),
        ("Tỷ lệ vỡ nợ · Train", f"{train.default_rate:.2%}"),
        ("Biến giải thích gốc", "23 (+7 mới)"),
        ("Seed cố định", "2033"),
    ]
    for col, (label, value) in zip(cols, kpi_items):
        col.metric(label, value)

    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.subheader("Phân bổ mẫu theo bộ chia dữ liệu")
        melted = summary.melt(
            id_vars="split",
            value_vars=["non_default", "default"],
            var_name="Nhãn",
            value_name="Số khách hàng",
        )
        melted["Nhãn"] = melted["Nhãn"].map({"non_default": "Không vỡ nợ (0)", "default": "Vỡ nợ (1)"})
        melted["split"] = melted["split"].str.upper()
        fig = px.bar(
            melted,
            x="split",
            y="Số khách hàng",
            color="Nhãn",
            barmode="stack",
            text_auto=",",
            color_discrete_sequence=[NAVY, TEAL],
            labels={"split": "Tập dữ liệu"},
        )
        fig.update_traces(textposition="inside", textfont_color="#FFFFFF")
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        chart(
            fig,
            height=340,
            alt="Phân bổ 30.000 khách hàng theo ba tập Train, Val, Test phân tầng 60/20/20 với tỷ lệ vỡ nợ khoảng 22,12%",
        )

    with right:
        family_summary = summarize_experiment_families(experiments)
        st.subheader("Nguyên tắc & Trạng thái")
        st.markdown(
            f"""
            <div class="exec-card teal-accent">
              <div class="exec-card-title">{SVG_SHIELD}<span>Chống rò rỉ dữ liệu (Anti-leakage)</span></div>
              <p class="exec-card-body">Mọi phép chuẩn hóa, WoE, PCA/LDA và chọn đặc trưng chỉ <strong>fit trên Train</strong>. Tập Val chọn siêu tham số &amp; ngưỡng; <code>test.csv</code> không được đọc trong ứng dụng.</p>
            </div>
            <div class="exec-card amber-accent">
              <div class="exec-card-title">{SVG_SCALE}<span>Hàm chi phí quyết định (R3)</span></div>
              <p class="exec-card-body"><strong>Chi phí = 5 &times; FN + 1 &times; FP</strong>. Bỏ sót một khách vỡ nợ tốn gấp 5 lần gắn cờ nhầm khách tốt (ngưỡng lý thuyết &tau;* = 1/6 &approx; 0,1667).</p>
            </div>
            <div class="exec-card navy-accent">
              <div class="exec-card-title">{SVG_LAYERS}<span>Trạng thái Pipeline hiện tại</span></div>
              <p class="exec-card-body">Đã nạp <strong>{len(experiments)}</strong> thí nghiệm hợp lệ trên Val ({family_summary}). Dữ liệu EDA và các bảng kiểm chứng thực nghiệm đã sẵn sàng.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Bảng tóm tắt bộ chia 60 / 20 / 20")
    st.dataframe(
        summary,
        hide_index=True,
        width="stretch",
        alt="Bảng thống kê số mẫu và tỷ lệ vỡ nợ trên từng tập dữ liệu Train, Val và Test",
    )
    st.caption("Thống kê Test ở bảng trên chỉ trích từ split_summary.csv để kiểm tra phân tầng; ứng dụng không đọc test.csv.")

    with st.expander("Nguồn dữ liệu & Dấu vết tái lập (Metadata)"):
        meta_files = ["source_metadata.json", "run_metadata.json"]
        if (ROOT / "results/credit_risk_freeze.json").exists():
            meta_files.append("credit_risk_freeze.json")
        meta_cols = st.columns(len(meta_files))
        for col, name in zip(meta_cols, meta_files):
            path = ROOT / "results" / name
            with col:
                if path.exists():
                    st.markdown(f"**`results/{name}`**")
                    st.json(cached_json(path), expanded=False)
                else:
                    st.warning(f"Thiếu results/{name}")


# ---------------------------------------------------------------------------
# Page 2: Khám phá dữ liệu (2-column side-by-side figure + findings)
# ---------------------------------------------------------------------------
def eda():
    choices = {
        "Phân bố nhãn": "fig_1_1_train_labels.png",
        "Hạn mức tín dụng": "fig_1_2_train_limit.png",
        "Trạng thái thanh toán": "fig_1_3_train_pay0.png",
        "Tương quan biến số": "fig_1_4_train_correlation.png",
        "Mã phân loại": "fig_1_5_train_codes.png",
    }
    eda_alts = {
        "Phân bố nhãn": "Tập Train có 22,12% khách hàng vỡ nợ và 77,88% không vỡ nợ trên tổng 18.000 mẫu",
        "Hạn mức tín dụng": "Phân bố mật độ hạn mức tín dụng theo trạng thái vỡ nợ trên tập Train, nhóm vỡ nợ tập trung ở hạn mức thấp hơn",
        "Trạng thái thanh toán": "Tỷ lệ vỡ nợ theo mã trạng thái thanh toán PAY_0 tháng 9/2005 trên tập Train, tăng mạnh khi PAY_0 từ 2 trở lên",
        "Tương quan biến số": "Ma trận tương quan Pearson giữa các biến số trên tập Train, nhóm dư nợ BILL_AMT1 đến BILL_AMT6 tương quan dương rất mạnh",
        "Mã phân loại": "Tần suất các mã học vấn EDUCATION và hôn nhân MARRIAGE trên tập Train, bao gồm các mã chưa mô tả 0, 5, 6",
    }
    # app.selectbox[0] MUST include "Tương quan biến số"
    selected = st.selectbox("Nội dung khám phá (chỉ trên tập Train · 18.000 mẫu)", list(choices))
    filename = choices[selected]
    path = ROOT / "results/figures" / filename

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        if path.exists():
            st.image(str(path), width="stretch", alt=eda_alts[selected])
            st.download_button(
                "Tải hình EDA · PNG",
                lambda p=path: p.read_bytes(),
                filename,
                "image/png",
                on_click="ignore",
            )
        else:
            st.warning(f"Chưa có {filename}. Chạy run_all.py để tạo hình.")

    with right:
        st.markdown(
            f"""
            <div class="exec-card teal-accent">
              <div class="exec-card-title">{SVG_INSIGHT}<span>Nhận xét định lượng · {selected}</span></div>
              <p class="exec-card-body">Ghi nhận trực tiếp từ tập Train trước khi huấn luyện mô hình.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        observations = table_file("eda_observations.csv")
        if observations is not None:
            notes = list(observations.loc[observations.figure == filename, "observation"])
            if notes:
                for note in notes:
                    st.markdown(f'<div class="finding-item">{note}</div>', unsafe_allow_html=True)
            else:
                st.caption("Chưa có nhận xét định lượng cho biểu đồ này.")

    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
    tabs = st.tabs(["Từ điển dữ liệu", "Chất lượng dữ liệu", "Thống kê mô tả"])
    eda_table_specs = [
        ("data_dictionary.csv", "Từ điển ý nghĩa, đơn vị và quy ước mã của 25 cột dữ liệu gốc"),
        ("train_quality.csv", "Bảng kiểm tra giá trị thiếu, giá trị âm, giá trị 0 và ngoại lai IQR trên tập Train"),
        ("train_descriptive.csv", "Bảng thống kê mô tả trung bình, độ lệch chuẩn và các phân vị trên tập Train"),
    ]
    for tab, (name, table_alt) in zip(tabs, eda_table_specs):
        with tab:
            frame = table_file(name)
            if frame is not None:
                st.dataframe(frame, hide_index=True, width="stretch", alt=table_alt)
                st.download_button(
                    "Tải bảng · CSV",
                    lambda f=frame: csv_bytes(f),
                    name,
                    "text/csv",
                    key=name,
                    on_click="ignore",
                )


# ---------------------------------------------------------------------------
# Page 3: Kết quả mô hình (Compact Control Card + KPI + 4-Tab Workspace)
# ---------------------------------------------------------------------------
def results(experiments_map):
    ctrl_left, ctrl_right = st.columns([1.6, 1], gap="large")
    with ctrl_left:
        # st.selectbox(..., key="experiment") contract
        key = st.selectbox("Thí nghiệm trên tập Val", list(experiments_map), format_func=exp_label, key="experiment")
    exp = experiments_map[key]
    p, score = exp.predictions, exp.score_column
    threshold = exp.metrics["threshold"]

    with ctrl_right:
        st.markdown("<div style='height: 26px'></div>", unsafe_allow_html=True)
        # app.checkbox[0] MUST be "Thử ngưỡng trên Val"
        trial = st.checkbox("Thử ngưỡng trên Val", value=False)

    if key == "baseline_constant_val":
        st.info(
            "Baseline xác suất hằng: PD bằng tỷ lệ vỡ nợ trên Train (22,12%). "
            "AUC = 0,5000 là mốc tham chiếu tối thiểu."
        )

    if trial:
        if score == "pd":
            best, _ = get_threshold_analysis(key, p.y.to_numpy(), p.pd.to_numpy())
            st.caption(f"Gợi ý ngưỡng chi phí thấp nhất trên Val: {best:.6f} (chỉ dùng tham khảo trong phát triển).")
            # app.number_input[0] MUST be "Ngưỡng thử trên Val"
            threshold = st.number_input(
                "Ngưỡng thử trên Val",
                min_value=0.0,
                max_value=max(1.0, float(threshold)),
                value=float(threshold),
                step=0.01,
                format="%.6f",
                key=f"threshold_{key}",
            )
        else:
            # app.number_input[0] MUST be "Ngưỡng thử trên Val"
            threshold = st.number_input(
                "Ngưỡng thử trên Val",
                value=float(threshold),
                step=0.1,
                format="%.6f",
                key=f"threshold_{key}",
            )
        st.caption("Các chỉ số bên dưới được tính lại trên toàn bộ 6.000 mẫu Val; tệp nguồn không thay đổi.")

    if not np.isfinite(threshold):
        st.error("Ngưỡng phải là số hữu hạn.")
        return

    metrics = binary_metrics(p.y.to_numpy(), p[score].to_numpy(), threshold=threshold, probabilities=score == "pd")
    mode_tag = "Ngưỡng thử" if trial else "Ngưỡng chính thức"
    st.markdown(
        f'<div style="margin: 4px 0 12px;">'
        f'<span class="status-pill navy">{exp_label(key)}</span>'
        f'<span class="status-pill">Val · {len(p):,} khách hàng</span>'
        f'<span class="status-pill teal">{mode_tag} = {threshold:g}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Exact metric indices required by test_dashboard.py:
    # app.metric[0] == roc_auc, app.metric[3] == cost_total
    metrics_row(metrics, ["roc_auc", "gini", "ks", "cost_total"])
    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
    metrics_row(metrics, ["log_loss", "brier", "cost_per_customer"])

    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
    tab_disc, tab_cost, tab_curve, tab_cfg = st.tabs(
        ["Phân biệt & Nhầm lẫn", "Chi phí theo ngưỡng", "Đường học", "Cấu hình kỹ thuật"]
    )

    with tab_disc:
        left, right = st.columns(2, gap="large")
        with left:
            fpr, tpr, _ = roc_curve(p.y, p[score])
            fig = go.Figure(
                go.Scatter(x=fpr, y=tpr, name=f"ROC (AUC = {metrics['roc_auc']:.4f})", line=dict(color=TEAL, width=3))
            )
            fig.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], name="Ngẫu nhiên", line=dict(color="#94A3B8", dash="dash", width=1.8))
            )
            fig.update_layout(
                title="Đường cong ROC · Val",
                xaxis_title="Tỷ lệ dương tính giả (FPR)",
                yaxis_title="Tỷ lệ dương tính thật (TPR)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            chart(
                fig,
                height=360,
                alt=f"Đường cong ROC trên tập Val của {exp_label(key)} với ROC-AUC đạt {metrics['roc_auc']:.4f}",
            )
        with right:
            cm_fig = px.imshow(
                [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
                x=["Dự đoán: Không vỡ nợ", "Dự đoán: Vỡ nợ"],
                y=["Thực tế: Không vỡ nợ", "Thực tế: Vỡ nợ"],
                text_auto=",",
                color_continuous_scale=[[0, "#F1F5F9"], [0.5, "#99F6E4"], [1, "#0F172A"]],
                labels={"x": "Dự đoán", "y": "Thực tế", "color": "Số khách"},
                title="Ma trận nhầm lẫn tại ngưỡng đang chọn",
            )
            cm_fig.update_coloraxes(showscale=False)
            chart(
                cm_fig,
                height=360,
                alt=f"Ma trận nhầm lẫn tại ngưỡng {threshold:g}: TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}, TN={metrics['tn']}",
            )

    with tab_cost:
        if score == "pd":
            _, curve = get_threshold_analysis(key, p.y.to_numpy(), p.pd.to_numpy())
            cost_fig = px.line(
                curve,
                x="threshold",
                y="cost_total",
                markers=True,
                color_discrete_sequence=[NAVY],
                labels={"threshold": "Ngưỡng PD", "cost_total": "Tổng chi phí (5 × FN + FP)"},
                title="Đường chi phí quyết định theo ngưỡng · Val",
            )
            vline_pos = "top left" if float(threshold) > 0.75 else "top right"
            cost_fig.add_vline(
                x=float(threshold),
                line_dash="dash",
                line_color=TEAL,
                line_width=2,
                annotation_text=f"Ngưỡng hiện tại = {threshold:g}",
                annotation_position=vline_pos,
            )
            chart(
                cost_fig,
                height=360,
                alt=f"Đường tổng chi phí quyết định 5×FN + FP theo ngưỡng PD trên tập Val, chi phí tại ngưỡng {threshold:g} là {metrics['cost_total']:,.0f}",
            )
        else:
            st.info("PLA/Pocket trả điểm quyết định (không phải xác suất PD); đường chi phí theo ngưỡng xác suất không áp dụng.")

    with tab_curve:
        if exp.learning_curve is None:
            st.info("Thí nghiệm này không có đường học theo epoch (ví dụ: Baseline hoặc sklearn ref).")
        elif score != "pd" and {"train_errors", "val_errors"}.issubset(exp.learning_curve.columns):
            err_left, loss_right = st.columns(2, gap="large")
            curve_df = exp.learning_curve.copy()
            if "train_error_rate" in curve_df.columns:
                curve_df["Tỷ lệ lỗi Train"] = curve_df["train_error_rate"]
            else:
                curve_df["Tỷ lệ lỗi Train"] = curve_df["train_errors"] / 18000.0
            curve_df["Tỷ lệ lỗi Val"] = curve_df["val_errors"] / float(len(p))
            with err_left:
                err_fig = px.line(
                    curve_df,
                    x="epoch",
                    y=["Tỷ lệ lỗi Train", "Tỷ lệ lỗi Val"],
                    color_discrete_sequence=[NAVY, TEAL],
                    labels={"value": "Tỷ lệ lỗi lề (y · g ≤ 0)", "variable": "Tập dữ liệu", "epoch": "Epoch"},
                    title="Tỷ lệ lỗi lề (y · g ≤ 0) theo Epoch",
                )
                chart(
                    err_fig,
                    height=350,
                    alt=f"Đường tỷ lệ lỗi lề y·g ≤ 0 trên Train và Val theo epoch của {exp_label(key)}",
                )
            with loss_right:
                lc_fig = px.line(
                    curve_df,
                    x="epoch",
                    y=["train_loss", "val_loss"],
                    color_discrete_sequence=[NAVY, TEAL],
                    labels={"value": "Perceptron Loss max(0, -y · g)", "variable": "Tập dữ liệu", "epoch": "Epoch"},
                    title="Hàm mất mát Perceptron theo Epoch",
                )
                chart(
                    lc_fig,
                    height=350,
                    alt=f"Đường hàm mất mát Perceptron max(0, -y·g) trên Train và Val theo epoch của {exp_label(key)}",
                )
            st.caption(
                "Lưu ý B4: Tại epoch 0 (w = 0, b = 0), mọi điểm có g(x) = 0 nên Perceptron loss max(0, -y·g) = 0 "
                "dù tỷ lệ lỗi lề (y·g ≤ 0) là 100%. Do đó PLA/Pocket kiểm tra hội tụ dựa trên số lỗi lề."
            )
        else:
            loss_label = "Binary Cross-Entropy Loss" if score == "pd" else "Perceptron Loss max(0, -y · g)"
            lc_fig = px.line(
                exp.learning_curve,
                x="epoch",
                y=["train_loss", "val_loss"],
                color_discrete_sequence=[NAVY, TEAL],
                labels={"value": loss_label, "variable": "Tập dữ liệu", "epoch": "Epoch"},
                title="Đường học Train vs Val",
            )
            chart(
                lc_fig,
                height=360,
                alt=f"Đường học {loss_label} trên Train và Val theo epoch của {exp_label(key)}",
            )

    with tab_cfg:
        st.json(exp.metadata, expanded=True)

    st.subheader("Tra cứu dự đoán theo khách hàng (Tập Val)")
    # app.text_input[0] MUST be "Tìm theo ID khách hàng"
    lookup = st.text_input("Tìm theo ID khách hàng", placeholder="Nhập mã ID chính xác trong tập Val (ví dụ: 14892)")
    display = p.copy()
    display["threshold"] = threshold
    display["predicted"] = (display[score] >= threshold).astype(int)
    if lookup.strip():
        display = display.loc[display.ID.astype(str) == lookup.strip()]
    st.caption(f"Hiển thị {len(display):,} dòng. Bộ lọc ID không làm thay đổi các chỉ số toàn bộ Val phía trên.")
    # app.dataframe[0] MUST be the filtered predictions dataframe
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        alt=f"Bảng dự đoán trên tập Val của {exp_label(key)} với {len(display)} dòng hiển thị",
    )


# ---------------------------------------------------------------------------
# Page 4: So sánh & xuất báo cáo
# ---------------------------------------------------------------------------
def comparison(experiments_map):
    # app.multiselect[0] MUST have key="comparison_experiments"
    keys = st.multiselect(
        "Chọn thí nghiệm để so sánh và xuất báo cáo",
        list(experiments_map),
        default=list(experiments_map),
        format_func=exp_label,
        key="comparison_experiments",
    )
    if not keys:
        st.info("Chọn ít nhất một thí nghiệm để hiển thị bảng so sánh.")
        return

    selected = [experiments_map[k] for k in keys]
    summary = table_file("split_summary.csv")
    tables = report_tables(selected, summary if summary is not None else pd.DataFrame())
    frame = tables["Metrics"]

    st.subheader("Bảng xếp hạng mô hình (Val · Ngưỡng chính thức)")
    st.caption("Toàn bộ 6.000 mẫu Val · Cùng bộ chia SEED = 2033 đã khóa.")
    # app.dataframe[0] MUST be tables["Metrics"] with row 0 = baseline (cost_total=6635)
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        alt=f"Bảng xếp hạng chỉ số của {len(frame)} thí nghiệm trên tập Val tại ngưỡng chính thức",
    )

    metric = st.selectbox("Chọn chỉ số trực quan hóa", list(LABELS), format_func=lambda k: LABELS[k])
    chart_data = frame.dropna(subset=[metric]).copy()
    if chart_data.empty:
        st.info("Chỉ số này không áp dụng cho các mô hình đã chọn.")
    else:
        ascending = metric in HIGHER_IS_BETTER
        chart_data = chart_data.sort_values(metric, ascending=ascending)
        chart_data["label"] = chart_data["experiment_id"].map(exp_label)
        bar_fig = px.bar(
            chart_data,
            x=metric,
            y="label",
            orientation="h",
            text_auto=".0f" if metric == "cost_total" else ".4f",
            labels={metric: LABELS[metric], "label": "Thí nghiệm"},
            color_discrete_sequence=[TEAL if metric in HIGHER_IS_BETTER else NAVY],
            title=f"So sánh {LABELS[metric]} giữa các thí nghiệm",
        )
        bar_fig.update_traces(textposition="outside", cliponaxis=False)
        max_metric_val = float(chart_data[metric].max())
        min_metric_val = float(chart_data[metric].min())
        if max_metric_val > 0:
            x_low = min(0.0, min_metric_val * 1.12)
            bar_fig.update_xaxes(range=[x_low, max_metric_val * 1.14])
        chart(
            bar_fig,
            height=max(260, 32 * len(chart_data) + 90),
            alt=f"Biểu đồ cột ngang so sánh {LABELS[metric]} giữa {len(chart_data)} thí nghiệm trên tập Val",
        )
    st.caption("ROC-AUC / Gini / KS: càng cao càng tốt · Log-loss / Brier / Tổng chi phí: càng thấp càng tốt.")

    st.markdown('<div class="export-bar">', unsafe_allow_html=True)
    st.subheader("Xuất gói báo cáo (Lazy Export)")
    st.caption("Tệp xuất gồm các thí nghiệm đang chọn, toàn bộ dự đoán Val và ngưỡng chính thức (không chứa ngưỡng thử).")
    a, b, c, d = st.columns(4)
    a.download_button(
        "Chỉ số · CSV",
        lambda: csv_bytes(frame),
        "val_metrics.csv",
        "text/csv",
        width="stretch",
        on_click="ignore",
    )
    b.download_button(
        "Dự đoán · CSV",
        lambda: csv_bytes(tables["Predictions"]),
        "val_predictions.csv",
        "text/csv",
        width="stretch",
        on_click="ignore",
    )
    c.download_button(
        "Báo cáo · Excel",
        lambda: excel_bytes(tables),
        "credit_lab_val.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
        on_click="ignore",
    )
    if not chart_data.empty:
        d.download_button(
            "Biểu đồ · PNG",
            lambda: comparison_png(chart_data, metric),
            f"val_{metric}.png",
            "image/png",
            width="stretch",
            on_click="ignore",
        )
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 5: MLP & Phân tích B5 / B6.5 (Role C + D)
# ---------------------------------------------------------------------------
def mlp_b5_b65():
    st.markdown(
        """
        <div class="exec-card teal-accent">
          <div class="exec-card-title">Tổng hợp thực nghiệm Khối B5, B6.5 &amp; R2</div>
          <p class="exec-card-body">Hiển thị trực tiếp kết quả sinh ra từ <code>run_mlp.py --seed 2033</code> và <code>run_credit_risk.py --seed 2033</code> trên tập Val đã khóa.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t_grad, t_matrix, t_b65, t_r2 = st.tabs(
        ["1. Gradient Check (B5.2)", "2. Ma trận MLP (B5.3–B5.5)", "3. 4 Bộ đặc trưng (B6.5)", "4. Chất lượng PD (R2)"]
    )

    with t_grad:
        grad_df = table_file("b5_gradient_check.csv", required=False)
        if grad_df is None:
            st.info("Chưa có results/tables/b5_gradient_check.csv. Chạy `python run_mlp.py --seed 2033` để sinh dữ liệu.")
        else:
            max_err = float(grad_df["rel_error"].max())
            all_pass = bool(grad_df["passed"].all())
            c1, c2, c3 = st.columns(3)
            c1.metric("Kiến trúc kiểm tra", f"{grad_df['config'].nunique()} mạng")
            c2.metric("Sai số tương đối lớn nhất", f"{max_err:.2e}")
            c3.metric("Ngưỡng B5.2 (≤ 1e-6)", "ĐẠT 100%" if all_pass else "CẦN KIỂM TRA")
            st.dataframe(
                grad_df,
                hide_index=True,
                width="stretch",
                alt="Bảng sai số đạo hàm giải tích so với sai phân hữu hạn trung tâm qua các ma trận trọng số và bias của MLP",
            )

    with t_matrix:
        mat_df = table_file("b5_val_experiments.csv", required=False)
        if mat_df is None:
            st.info("Chưa có results/tables/b5_val_experiments.csv. Chạy `python run_mlp.py --seed 2033` để sinh dữ liệu.")
        else:
            best_row = mat_df.loc[mat_df["roc_auc"].idxmax()]
            c1, c2, c3 = st.columns(3)
            c1.metric("Cấu hình tốt nhất", str(best_row["experiment_id"]))
            c2.metric("Val ROC-AUC cao nhất", f"{best_row['roc_auc']:.4f}")
            c3.metric("Val Log-loss tốt nhất", f"{mat_df['log_loss'].min():.4f}")

            plot_df = mat_df.sort_values("roc_auc", ascending=True)
            fig = px.bar(
                plot_df,
                x="roc_auc",
                y="experiment_id",
                color="group",
                orientation="h",
                text_auto=".4f",
                color_discrete_sequence=[TEAL, NAVY, AMBER, "#0284C7", "#6366F1", "#64748B"],
                labels={"roc_auc": "Val ROC-AUC", "experiment_id": "Thí nghiệm B5", "group": "Nhóm thí nghiệm"},
                title="So sánh Val ROC-AUC qua 12 cấu hình MLP (lưu ý init_zeros = 0,5000 do lỗi đối xứng)",
            )
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_xaxes(range=[0.0, float(plot_df["roc_auc"].max()) * 1.14])
            chart(
                fig,
                height=440,
                alt=f"So sánh ROC-AUC trên tập Val qua 12 cấu hình MLP, cao nhất là {best_row['experiment_id']} đạt {best_row['roc_auc']:.4f} và thấp nhất là init_zeros đạt 0,5000",
            )

            st.dataframe(
                mat_df,
                hide_index=True,
                width="stretch",
                alt="Bảng kết quả chi tiết trên tập Val của 12 cấu hình MLP về kiến trúc, hàm kích hoạt, khởi tạo, tối ưu và đối chứng scikit-learn",
            )

            img_left, img_right = st.columns(2, gap="large")
            b5_img_specs = [
                (
                    img_left,
                    "b5_learning_curves.png",
                    "Đường học Train vs Val (Best MLP & Early Stopping)",
                    "Đường cong Binary Cross-Entropy trên Train và Val cho thấy L2 kết hợp Early Stopping ngăn quá khớp hiệu quả so với mạng không chính quy hóa",
                ),
                (
                    img_right,
                    "b5_init_optimizer.png",
                    "So sánh Khởi tạo (Zeros/Xavier/He) & Tối ưu (SGD/Momentum)",
                    "Khởi tạo Zeros bị kẹt không giảm được loss do lỗi đối xứng, trong khi He và Momentum 0.9 hội tụ nhanh nhất trên mạng ReLU",
                ),
            ]
            for col, fname, caption, img_alt in b5_img_specs:
                p_img = ROOT / "results/figures" / fname
                with col:
                    if p_img.exists():
                        st.image(str(p_img), caption=caption, width="stretch", alt=img_alt)

    with t_b65:
        b65_df = table_file("b65_mlp_feature_sets.csv", required=False)
        if b65_df is None:
            st.info("Chưa có results/tables/b65_mlp_feature_sets.csv. Chạy `python run_mlp.py --seed 2033` để sinh dữ liệu.")
        else:
            err_plus = b65_df["auc_ci_high"] - b65_df["roc_auc"]
            err_minus = b65_df["roc_auc"] - b65_df["auc_ci_low"]
            ci_fig = go.Figure(
                go.Scatter(
                    x=b65_df["description"],
                    y=b65_df["roc_auc"],
                    mode="markers+lines+text",
                    text=[f"{v:.4f}" for v in b65_df["roc_auc"]],
                    textposition="top center",
                    marker=dict(size=10, color=TEAL),
                    line=dict(color=NAVY, width=2.5),
                    error_y=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus, color=AMBER, thickness=2),
                )
            )
            ci_fig.update_layout(
                title="B6.5 · Val ROC-AUC của MLP trên 4 bộ đặc trưng (95% Bootstrap CI, n = 1.000)",
                xaxis_title="Bộ đặc trưng",
                yaxis_title="Val ROC-AUC",
            )
            chart(
                ci_fig,
                height=370,
                alt="So sánh ROC-AUC và khoảng tin cậy Bootstrap 95% của MLP trên 4 bộ đặc trưng: gốc, thêm 7 biến mới, PCA và chọn lọc IV",
            )
            st.dataframe(
                b65_df,
                hide_index=True,
                width="stretch",
                alt="Bảng so sánh chỉ số ROC-AUC, khoảng tin cậy 95%, Gini, KS, Log-loss và Brier của MLP trên 4 bộ đặc trưng B6.5",
            )
            st.caption(
                "Nhận xét B6.5: Bộ (ii) 94 cột giảm nhẹ AUC (0,7836) do dư thừa/đa cộng tuyến; "
                "sau khi nén PCA (iii: 0,7869) hoặc chọn lọc IV (iv: 0,7890), khả năng tổng quát hóa trên Val cải thiện."
            )

    with t_r2:
        r2_df = table_file("r2_pd_val.csv", required=False)
        if r2_df is not None and not r2_df.empty:
            best_r2_row = r2_df.loc[r2_df["r2"].idxmax()]
            c1, c2, c3 = st.columns(3)
            c1.metric(
                f"R² cao nhất ({best_r2_row['model']})",
                f"{best_r2_row['r2']:.4f}",
            )
            c2.metric(
                f"Hệ số OLS ({best_r2_row['model']})",
                f"A = {best_r2_row['intercept_A']:.4f} · B = {best_r2_row['slope_B']:.4f}",
            )
            c3.metric(
                "Brier Score thấp nhất",
                f"{r2_df['brier'].min():.4f}",
            )
            st.dataframe(
                r2_df,
                hide_index=True,
                width="stretch",
                alt="Bảng kết quả hồi quy Sorting Smoothing R2, hệ số chặn A, hệ số góc B và Brier score của Logistic, Scorecard và MLP trên tập Val",
            )
            st.download_button(
                "Tải bảng R2 · CSV",
                lambda f=r2_df: csv_bytes(f),
                "r2_pd_val.csv",
                "text/csv",
                key="download_r2_pd_val_csv",
                on_click="ignore",
            )

        r2_candidates = [
            (
                ROOT / "results/figures/r2_pd_val.png",
                "r2_pd_val.png",
                "R2 · Sorting Smoothing Method (cửa sổ 101 mẫu, n = 50) & Reliability Diagram (10 bin) trên tập Val",
                "Đồ thị phân tán Sorting Smoothing và biểu đồ độ tin cậy 10 bin so sánh chất lượng hiệu chỉnh xác suất PD của Logistic, Scorecard và MLP trên tập Val",
            ),
            (
                ROOT / "results/figures/r2_pd_val_check.png",
                "r2_pd_val_check.png",
                "R2 · Sorting Smoothing Method (cửa sổ 101 mẫu, n = 50) & Reliability Diagram trên Val",
                "Đồ thị phân tán Sorting Smoothing và biểu đồ độ tin cậy kiểm tra hiệu chỉnh xác suất PD của NumpyMLP trên tập Val",
            ),
        ]
        found_r2_img = next((item for item in r2_candidates if item[0].exists()), None)
        if found_r2_img is not None:
            r2_img_path, r2_img_name, r2_caption, r2_alt = found_r2_img
            st.image(
                str(r2_img_path),
                caption=r2_caption,
                width="stretch",
                alt=r2_alt,
            )
            st.download_button(
                "Tải hình R2 · PNG",
                lambda p=r2_img_path: p.read_bytes(),
                r2_img_name,
                "image/png",
                on_click="ignore",
            )
        else:
            st.info(
                "Chưa có biểu đồ chẩn đoán R2 (`results/figures/r2_pd_val.png`). "
                "Chạy `python run_credit_risk.py --seed 2033` (hoặc `python -m src.pd_analysis`) để tạo biểu đồ."
            )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if page == PAGES[0]:
    overview()
elif page == PAGES[1]:
    eda()
elif page == PAGES[4]:
    mlp_b5_b65()
else:
    if experiment_errors:
        with st.expander("Đầu ra cần kiểm tra", expanded=not experiments):
            for error in experiment_errors:
                st.warning(error)
            st.code(r".\.venv\Scripts\python.exe run_all.py --seed 2033")
    if not experiments:
        st.info("Chưa có thí nghiệm hợp lệ. Bạn vẫn có thể xem Tổng quan và Khám phá dữ liệu.")
    elif page == PAGES[2]:
        results(experiments)
    else:
        comparison(experiments)

st.divider()
st.markdown(
    '<div class="footer-bar">'
    "<span><strong>Credit Lab · Nhóm 07</strong> · Giao diện: Nguyễn Đình Lộc · Seed 2033</span>"
    "<span>Train/Val Development Mode · Test Locked</span>"
    "</div>",
    unsafe_allow_html=True,
)
