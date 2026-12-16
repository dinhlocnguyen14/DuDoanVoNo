# Công dụng: Hiển thị giao diện khám phá dữ liệu và mô hình vỡ nợ.
# Hoạt động: Đọc kết quả đã kiểm tra, hiển thị bảng/biểu đồ và xuất báo cáo bằng Streamlit.

"""Credit risk research dashboard. Run with streamlit run streamlit_app.py."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from src.dashboard import (ROOT, comparison_png, csv_bytes, excel_bytes,
                           load_experiments, read_json, report_tables)
from src.evaluate import binary_metrics, select_threshold_on_val, threshold_curve

st.set_page_config(page_title="Credit Lab · Nhóm 07", page_icon="📊", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem;}
h1 {letter-spacing: -0.04em; font-weight: 750;}
[data-testid="stMetric"] {background: white; border: 1px solid #dce5ef;
  border-radius: 14px; padding: 18px; min-height: 110px;}
[data-testid="stSidebar"] {border-right: 1px solid #dce5ef;}
.eyebrow {color: #087f8c; font-weight: 700; letter-spacing: .13em; font-size: 14px;}
.hero {background: #132e4e; color: #fff; padding: 26px 30px; border-radius: 18px;
  margin-bottom: 24px; border-left: 5px solid #40c9be;}
.hero p {color: #d9e7f5; font-size: 16px; margin-bottom: 0;}
.hero h2 {color: white; padding-top: 0;}
</style>
""", unsafe_allow_html=True)

PAGES = ["Tổng quan dữ liệu", "Khám phá dữ liệu", "Kết quả mô hình", "So sánh & xuất báo cáo"]
LABELS = {"roc_auc": "ROC-AUC", "gini": "Gini", "ks": "KS", "brier": "Brier",
          "log_loss": "Log-loss", "cost_total": "Tổng chi phí", "cost_per_customer": "Chi phí / khách hàng"}


def table_file(name):
    path = ROOT / "results/tables" / name
    try:
        return pd.read_csv(path)
    except (OSError, ValueError) as exc:
        st.warning(f"Chưa đọc được {name}: {exc}")
        st.code(r".\.venv\Scripts\python.exe run_all.py --seed 2033")
        return None


def chart(fig):
    fig.update_layout(template="plotly_white", font=dict(family="Arial", size=14, color="#172b4d"),
                      paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=20, r=20, t=45, b=30))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def metrics_row(metrics, keys):
    for col, key in zip(st.columns(len(keys)), keys):
        value = metrics.get(key)
        text = "Không áp dụng" if value is None or pd.isna(value) else (
            f"{value:,.0f}" if key == "cost_total" else f"{value:.4f}")
        col.metric(LABELS.get(key, key), text)


def exp_label(key):
    return "Baseline · Xác suất hằng" if key == "baseline_constant_val" else key


with st.sidebar:
    st.markdown("### CREDIT LAB")
    st.caption("HỌC MÁY NÂNG CAO · NHÓM 07")
    st.divider()
    page = st.radio("Không gian nghiên cứu", PAGES, key="page")
    st.divider()
    st.markdown("**Nguyễn Đình Lộc**")
    st.caption("Phụ trách giao diện mô hình")
    st.info("Phát triển trên Train / Val\n\nTest dành cho đánh giá cuối.")
    if st.button("Đọc lại kết quả", width="stretch"):
        st.rerun()

st.markdown('<div class="eyebrow">DỰ BÁO VỠ NỢ & CHẤM ĐIỂM TÍN DỤNG</div>', unsafe_allow_html=True)
st.title(page)
st.caption("UCI Default of Credit Card Clients · Nhóm 07 · Seed 2033")


def overview():
    st.markdown('''<div class="hero"><h2>Từ dữ liệu đến quyết định tín dụng</h2>
    <p>Khám phá rủi ro vỡ nợ, kiểm chứng mô hình và theo dõi chi phí quyết định trên cùng một bộ dữ liệu.</p></div>''', unsafe_allow_html=True)
    summary = table_file("split_summary.csv")
    if summary is None:
        return
    train = summary.loc[summary.split == "train"].iloc[0]
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Khách hàng", "Tỷ lệ vỡ nợ · Train", "Biến giải thích gốc", "Seed cố định"],
                                  [f"{summary.rows.sum():,}", f"{train.default_rate:.2%}", "23", "2033"]):
        col.metric(label, value)
    left, right = st.columns([1.3, 1])
    with left:
        st.subheader("Bộ chia dữ liệu")
        melted = summary.melt(id_vars="split", value_vars=["non_default", "default"], var_name="Nhãn", value_name="Số khách hàng")
        melted["Nhãn"] = melted["Nhãn"].map({"non_default": "Không vỡ nợ", "default": "Vỡ nợ"})
        chart(px.bar(melted, x="split", y="Số khách hàng", color="Nhãn", barmode="stack",
                     color_discrete_sequence=["#167d9a", "#f0a44b"], labels={"split": "Tập dữ liệu"}))
    with right:
        st.subheader("Trạng thái nghiên cứu")
        st.success("Dữ liệu, EDA và baseline đã có đầu ra.")
        st.write("Tiền xử lý học trên Train. Chọn cấu hình và ngưỡng trên Val. Kết quả Test chưa được đưa vào ứng dụng.")
        st.write("**Chi phí quyết định:** bỏ sót một khách hàng vỡ nợ = 5; gắn cờ nhầm một khách hàng tốt = 1.")
        st.caption("Baseline dự đoán cùng một xác suất cho mọi khách hàng; chưa phải mô hình đã học quan hệ giữa các đặc trưng.")
    st.dataframe(summary, hide_index=True, width="stretch")
    st.caption("Thống kê Test ở đây chỉ dùng kiểm tra chia tập; ứng dụng không đọc test.csv.")
    with st.expander("Nguồn dữ liệu và dấu vết lần chạy"):
        for name in ("source_metadata.json", "run_metadata.json"):
            path = ROOT / "results" / name
            if path.exists():
                st.write(name)
                st.json(read_json(path), expanded=False)
            else:
                st.warning(f"Thiếu results/{name}")


def eda():
    st.write("Phân tích trên tập Train trước khi học mô hình. Mỗi hình đi kèm nhận xét định lượng từ pipeline.")
    choices = {"Phân bố nhãn": "fig_1_1_train_labels.png", "Hạn mức tín dụng": "fig_1_2_train_limit.png",
               "Trạng thái thanh toán": "fig_1_3_train_pay0.png", "Tương quan biến số": "fig_1_4_train_correlation.png",
               "Mã phân loại": "fig_1_5_train_codes.png"}
    selected = st.selectbox("Nội dung khám phá", list(choices))
    filename = choices[selected]
    path = ROOT / "results/figures" / filename
    if path.exists():
        st.image(str(path), width="stretch")
        st.download_button("Tải hình EDA · PNG", path.read_bytes(), filename, "image/png")
    else:
        st.warning(f"Chưa có {filename}. Chạy run_all.py để tạo hình.")
    observations = table_file("eda_observations.csv")
    if observations is not None:
        for note in observations.loc[observations.figure == filename, "observation"]:
            st.info(note)
    tabs = st.tabs(["Từ điển dữ liệu", "Chất lượng dữ liệu", "Thống kê mô tả"])
    for tab, name in zip(tabs, ["data_dictionary.csv", "train_quality.csv", "train_descriptive.csv"]):
        with tab:
            frame = table_file(name)
            if frame is not None:
                st.dataframe(frame, hide_index=True, width="stretch")
                st.download_button("Tải bảng · CSV", csv_bytes(frame), name, "text/csv", key=name)


def results(experiments):
    key = st.selectbox("Thí nghiệm", list(experiments), format_func=exp_label, key="experiment")
    exp = experiments[key]
    p, score = exp.predictions, exp.score_column
    if key == "baseline_constant_val":
        st.info("Baseline xác suất hằng: PD bằng tỷ lệ vỡ nợ trên Train. AUC = 0,5 là mốc so sánh, chưa phản ánh chất lượng mô hình học máy.")
    with st.expander("Cấu hình và thông tin thí nghiệm"):
        st.json(exp.metadata, expanded=False)
    threshold = exp.metrics["threshold"]
    trial = st.checkbox("Thử ngưỡng trên Val", value=False)
    if trial:
        if score == "pd":
            best, _ = select_threshold_on_val(p.y.to_numpy(), p.pd.to_numpy())
            st.caption(f"Ngưỡng chi phí thấp nhất trên Val: {best:.8g}. Chỉ dùng để tham khảo trong phát triển.")
        threshold = st.number_input("Ngưỡng thử trên Val", value=float(threshold), format="%.8f", key=f"threshold_{key}")
        st.caption("Các chỉ số bên dưới được tính lại trên toàn bộ Val; ngưỡng chính thức và tệp nguồn không thay đổi.")
    if not np.isfinite(threshold):
        st.error("Ngưỡng phải là số hữu hạn.")
        return
    metrics = binary_metrics(p.y.to_numpy(), p[score].to_numpy(), threshold=threshold, probabilities=score == "pd")
    st.caption(f"Toàn bộ Val · {len(p):,} khách hàng · Ngưỡng {'thử' if trial else 'chính thức'} = {threshold:g}")
    metrics_row(metrics, ["roc_auc", "gini", "ks", "cost_total"])
    metrics_row(metrics, ["log_loss", "brier", "cost_per_customer"])
    left, right = st.columns(2)
    with left:
        st.subheader("Khả năng phân biệt")
        fpr, tpr, _ = roc_curve(p.y, p[score])
        fig = go.Figure(go.Scatter(x=fpr, y=tpr, name="ROC", line=dict(color="#087f8c", width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Ngẫu nhiên", line=dict(color="#95a3b8", dash="dash")))
        fig.update_layout(xaxis_title="Tỷ lệ dương tính giả", yaxis_title="Tỷ lệ dương tính thật")
        chart(fig)
    with right:
        st.subheader("Ma trận nhầm lẫn")
        chart(px.imshow([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
                        x=["Không vỡ nợ", "Vỡ nợ"], y=["Không vỡ nợ", "Vỡ nợ"],
                        text_auto=True, color_continuous_scale="Blues",
                        labels={"x": "Dự đoán", "y": "Thực tế", "color": "Số khách hàng"}))
    if score == "pd":
        curve = threshold_curve(p.y.to_numpy(), p.pd.to_numpy())
        chart(px.line(curve.sort_values("threshold"), x="threshold", y="cost_total", markers=True,
                      labels={"threshold": "Ngưỡng PD", "cost_total": "Chi phí (5 × FN + FP)"}, title="Chi phí theo ngưỡng · Val"))
    else:
        st.caption("PLA trả điểm quyết định, không phải xác suất; log-loss và Brier không áp dụng.")
    if exp.learning_curve is None:
        st.caption("Chưa có đường học cho thí nghiệm này.")
    else:
        chart(px.line(exp.learning_curve, x="epoch", y=["train_loss", "val_loss"], labels={"value": "Loss", "variable": "Tập"}, title="Đường học"))
    st.subheader("Tra cứu dự đoán")
    lookup = st.text_input("Tìm theo ID khách hàng", placeholder="Nhập ID trong tập Val")
    display = p.copy()
    display["threshold"] = threshold
    display["predicted"] = (display[score] >= threshold).astype(int)
    if lookup.strip():
        display = display.loc[display.ID.astype(str) == lookup.strip()]
    st.caption(f"Hiển thị {len(display):,} dòng. Bộ lọc ID không thay đổi chỉ số toàn bộ Val ở trên.")
    st.dataframe(display, hide_index=True, width="stretch")


def comparison(experiments):
    keys = st.multiselect("Chọn thí nghiệm để so sánh và xuất", list(experiments), default=list(experiments), format_func=exp_label, key="comparison_experiments")
    if not keys:
        st.info("Chọn ít nhất một thí nghiệm.")
        return
    selected = [experiments[k] for k in keys]
    summary = table_file("split_summary.csv")
    tables = report_tables(selected, summary if summary is not None else pd.DataFrame())
    frame = tables["Metrics"]
    st.caption("Toàn bộ Val · Cùng bộ chia đã khóa · Ngưỡng chính thức của từng thí nghiệm")
    st.dataframe(frame, hide_index=True, width="stretch")
    metric = st.selectbox("Chỉ số so sánh", list(LABELS), format_func=lambda key: LABELS[key])
    chart_data = frame.dropna(subset=[metric])
    if chart_data.empty:
        st.info("Chỉ số này không áp dụng cho các mô hình đã chọn.")
    else:
        chart(px.bar(chart_data, x=metric, y="experiment_id", orientation="h", text_auto=".4f",
                     labels={metric: LABELS[metric], "experiment_id": "Thí nghiệm"}, color_discrete_sequence=["#167d9a"]))
    st.caption("AUC/Gini/KS: cao hơn là tốt hơn; log-loss/Brier/chi phí: thấp hơn là tốt hơn. Chưa có khoảng tin cậy trong bảng này.")
    st.subheader("Xuất báo cáo")
    st.write("Tệp xuất chứa các thí nghiệm đang chọn, toàn bộ dự đoán Val và ngưỡng chính thức. Ngưỡng thử ở màn hình kết quả không được đưa vào báo cáo này.")
    a, b, c, d = st.columns(4)
    a.download_button("Chỉ số · CSV", lambda: csv_bytes(frame), "val_metrics.csv", "text/csv", width="stretch", on_click="ignore")
    b.download_button("Dự đoán · CSV", lambda: csv_bytes(tables["Predictions"]), "val_predictions.csv", "text/csv", width="stretch", on_click="ignore")
    c.download_button("Báo cáo · Excel", lambda: excel_bytes(tables), "credit_lab_val.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch", on_click="ignore")
    if not chart_data.empty:
        d.download_button("Biểu đồ · PNG", lambda: comparison_png(chart_data, metric), f"val_{metric}.png", "image/png", width="stretch", on_click="ignore")


if page == PAGES[0]:
    overview()
elif page == PAGES[1]:
    eda()
else:
    experiments, errors = load_experiments()
    if errors:
        with st.expander("Đầu ra cần kiểm tra", expanded=not experiments):
            for error in errors:
                st.warning(error)
            st.code(r".\.venv\Scripts\python.exe run_all.py --seed 2033")
    st.caption("Logistic / PLA / MLP chỉ xuất hiện trong bộ chọn sau khi có đầu ra hợp lệ trong results/experiments/.")
    if not experiments:
        st.info("Chưa có thí nghiệm hợp lệ. Bạn vẫn có thể xem Tổng quan và Khám phá dữ liệu.")
    elif page == PAGES[2]:
        results(experiments)
    else:
        comparison(experiments)

st.divider()
st.caption("Credit Lab · Nguyễn Đình Lộc · Nhóm 07 | Kết quả phục vụ nghiên cứu học phần")
