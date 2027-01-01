# HMNC — Nhóm 07 — Đề 2: Dự báo vỡ nợ và chấm điểm tín dụng khách hàng thẻ

Mã nhóm `G = 7`, hạt giống `SEED = 2026 + 7 = 2033`. Dữ liệu chia phân tầng 60/20/20 (Train/Val/Test).

## 1. Cấu trúc thư mục

```text
HMNC_BCCD_N07_De2/
├── README.md
├── requirements.txt            thư viện cốt lõi (khóa phiên bản tại requirements-lock.txt)
├── requirements-ui.txt         thư viện giao diện Streamlit (tùy chọn)
├── config.json                 group = 7, seed = 2033, tỷ lệ chia 60/20/20
├── run_all.py                  tải dữ liệu, làm sạch, chia tập, EDA, baseline (--full-experiments chạy trọn bộ)
├── run_logistic.py             chạy riêng B3 (Logistic GD/SGD/mini-batch/Momentum)
├── run_perceptron.py           chạy riêng B4 (PLA/Pocket, kiểm tra khả tách LP, 5 seed)
├── run_mlp.py                  chạy riêng B5 (MLP) và B6.5 (so sánh 4 bộ đặc trưng)
├── run_credit_risk.py          chạy B6.5 tuyến tính, B7.1, R1–R4, B9 và khóa mô hình trên Val
├── run_final_evaluation.py     đánh giá đúng 1 lần trên Test (--confirm-frozen)
├── streamlit_app.py            giao diện trực quan hóa thực nghiệm và thử ngưỡng chi phí
├── data/                       để trống khi nộp
│   └── download_data.py        tải dữ liệu, in kích thước và mã băm SHA-256
├── src/
│   ├── data_prep.py            đọc, làm sạch, chia dữ liệu (SEED = 2033)
│   ├── eda.py                  EDA trên Train
│   ├── features.py             đặc trưng mới, Fisher/IV, PCA, LDA, chọn đặc trưng
│   ├── linear_features.py      B6.5 tuyến tính và đường cong học Logistic
│   ├── woe.py                  WoE/IV cho B3, phân nhóm cho thẻ điểm
│   ├── scorecard.py            thẻ điểm tín dụng R1 (ghép bin đơn điệu, bảng điểm)
│   ├── optim_linear.py         Logistic + L2: GD, SGD, mini-batch, momentum
│   ├── perceptron.py           PLA, Pocket, kiểm tra khả tách tuyến tính
│   ├── mlp.py                  forward, backward, grad_check, train
│   ├── pd_analysis.py          Sorting Smoothing (R2), giải thích và công bằng (R4)
│   ├── evaluate.py             chỉ số, bootstrap, ngưỡng chi phí, vẽ hình
│   ├── hand_calc.py            in kết quả đối chiếu tính tay cho Phụ lục A (B7)
│   ├── logistic_experiments.py kịch bản thí nghiệm B3
│   ├── perceptron_experiments.py kịch bản thí nghiệm B4
│   ├── mlp_experiments.py      kịch bản thí nghiệm B5, B6.5
│   ├── credit_risk_experiments.py kịch bản tích hợp R1–R4, B6.5, B7.1, B9
│   ├── final_evaluation.py     đánh giá cuối trên tập Test đã khóa
│   ├── dashboard.py            nạp và kiểm tra dữ liệu thực nghiệm cho giao diện
│   └── progress_report.py      tổng hợp báo cáo kỹ thuật
├── tests/                      bộ kiểm thử tự động (unittest)
├── docs/figures_ch2..ch6/      hình tổng hợp Chương 2–6
└── results/
    ├── figures/                hình (xem bảng ánh xạ mục 5)
    └── tables/                 bảng (xem bảng ánh xạ mục 5)
```

## 2. Môi trường và cài đặt

- Python **3.14.3** (Windows 11, 64-bit).
- Thư viện (`requirements.txt`): `numpy==2.4.6`, `pandas==3.0.3`, `scipy==1.17.1`, `scikit-learn==1.8.0`, `matplotlib==3.11.1`, `xlrd==2.0.2`, `joblib==1.5.3`, `threadpoolctl==3.8.0`.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-ui.txt   # tùy chọn: nếu chạy giao diện streamlit_app.py
```

## 3. Dữ liệu

| Mục | Giá trị |
|---|---|
| Bộ dữ liệu | Default of Credit Card Clients — UCI (ID 350), giấy phép CC BY 4.0 |
| Đường dẫn gốc | https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| Tệp tải | https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip |
| Ngày tải | 26/11/2026 |
| Tệp sử dụng | `default of credit card clients.xls` |
| Kích thước | 5.539.328 byte |
| SHA-256 | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |

Cách đặt tệp:

- **Tự động:** `python data/download_data.py` — tải ZIP, giải nén tệp `.xls` vào `data/raw/`, in kích thước và SHA-256.
- **Thủ công:** giải nén và đặt tệp tại `data/raw/default of credit card clients.xls`, sau đó chạy lệnh trên để kiểm tra mã băm.

## 4. Chạy lại toàn bộ

Chạy tích hợp toàn bộ quy trình phát triển trên Train/Val bằng một lệnh:

```bash
python run_all.py --seed 2033 --full-experiments
```

Hoặc chạy từng khối riêng lẻ:

```bash
python run_all.py --seed 2033 --include-b3   # dữ liệu, chia tập, EDA, baseline, B3 (hoặc python run_logistic.py --seed 2033)
python run_mlp.py --seed 2033                # B5 (MLP), B6.5
python run_perceptron.py --seed 2033         # B4 (PLA/Pocket)
python run_credit_risk.py --seed 2033        # B6.5 tuyến tính, B7.1, R1–R4, B9 trên Val
python -m src.features                       # B6.1–B6.4: Fisher/IV, PCA, LDA, chọn đặc trưng
python -m src.woe                            # bảng WoE/IV
python -m src.pd_analysis                    # R2, R4
python -m src.hand_calc                      # số liệu đối chiếu Phụ lục A
python -m unittest discover -s tests -v      # chạy toàn bộ kiểm thử
streamlit run streamlit_app.py               # mở giao diện trực quan hóa (tùy chọn)
```

Thời gian chạy ước tính trên máy của nhóm (Intel 6 nhân/12 luồng, không tính thời gian tải dữ liệu):

| Lệnh | Thời gian |
|---|---:|
| `run_all.py --seed 2033` (dữ liệu, EDA, baseline) | ~4 giây |
| `run_logistic.py --seed 2033` (Khối B3) | ~112 giây |
| `run_mlp.py --seed 2033` (Khối B5, B6.5) | ~20–30 giây |
| `run_perceptron.py --seed 2033` (Khối B4) | ~318 giây |
| `run_credit_risk.py --seed 2033` (R1–R4, B6.5 tuyến tính, B7.1, B9) | ~88 giây |
| `src.features`, `src.woe`, `src.pd_analysis`, `src.hand_calc` | ~20 giây |
| **Tổng (`run_all.py --seed 2033 --full-experiments`)** | **~9 phút** |

## 5. Bảng ánh xạ tệp kết quả với hình, bảng trong báo cáo

### 5.1. Hình

| Số hình | Tệp |
|---|---|
| Hình 1.1 | `results/figures/fig_1_1_train_labels.png` |
| Hình 1.2 | `results/figures/fig_1_2_train_limit.png` |
| Hình 1.3 | `results/figures/fig_1_3_train_pay0.png` |
| Hình 1.4 | `results/figures/fig_1_4_train_correlation.png` |
| Hình 1.5 | `results/figures/fig_1_5_train_codes.png` |
| Hình 2.1 – 2.5 | `docs/figures_ch2/fig_2_1_*.png` … `fig_2_5_*.png` |
| Hình 3.1 – 3.5 | `docs/figures_ch3/fig_3_1_*.png` … `fig_3_5_*.png` (Hình 3.5 dùng `results/figures/b65_logistic_learning_curves.png`) |
| Hình 4.1 – 4.5 | `docs/figures_ch4/fig_4_1_*.png` … `fig_4_5_*.png` (dùng `results/figures/b3_optimizer_curves.png`, `b3_learning_rates.png`, `b4_train_errors.png`, `b4_decision_regions.png`) |
| Hình 5.1 – 5.4 | `docs/figures_ch5/fig_5_1_*.png` … `fig_5_4_*.png` (dùng `results/figures/b5_init_optimizer.png`, `b5_learning_curves.png`) |
| Hình 6.1 – 6.5 | `docs/figures_ch6/fig_6_1_*.png` … `fig_6_5_*.png` (dùng `results/figures/r2_pd_val.png`, `r3_strategy_val.png`) |

### 5.2. Bảng

| Số bảng | Tệp trong `results/tables/` |
|---|---|
| Bảng 1.1 | `data_dictionary.csv` |
| Bảng 1.2 | `train_descriptive.csv`, `train_quality.csv` |
| Bảng 1.3 | `train_undocumented_codes.csv`, `train_pay_code_crosscheck.csv` |
| Bảng 1.4 | `split_summary.csv` |
| Bảng 3.1 | `b3_woe_bins.csv` |
| Bảng 3.2 | `credit_risk_pca_summary.csv` |
| Bảng 3.3 | `b65_logistic_feature_sets.csv` |
| Bảng 3.4 | `b65_mlp_feature_sets.csv`, `b65_all_models.csv` |
| Bảng 4.1 | `b3_curvature.csv` |
| Bảng 4.2 | `b3_experiments.csv`, `b3_momentum_updates.csv` |
| Bảng 4.3 | `b3_gradient_checks.csv`, `b3_sklearn_comparison.csv` |
| Bảng 4.4 | `b4_experiments.csv`, `b4_learning_rate_invariance.csv` |
| Bảng 4.5 | `b4_seed_summary.csv`, `b4_model_comparison.csv` |
| Bảng 5.1 | `b5_gradient_check.csv` |
| Bảng 5.2 | `b5_val_experiments.csv` |
| Bảng 6.1 | `r1_bin_checks.csv`, `r1_scorecard_points.csv` |
| Bảng 6.2 | `r1_three_customers_val.csv` |
| Bảng 6.3 | `r2_pd_val.csv` |
| Bảng 6.4 | `r3_costs_val.csv` |
| Bảng 6.5 | `r4_scorecard_reasons_val.csv`, `r4_mlp_same_customers_val.csv` |
| Bảng 6.6 | `r4_groups_val.csv` |
| Bảng 6.7 | `model_comparison_val.csv`, `paired_auc_differences_val.csv` |
| Bảng 6.8 | `error_analysis_val.csv` |
| Bảng A.1 – A.3 | `b7_samples.csv`, `b7_1_pla_steps.csv` và đầu ra `python -m src.hand_calc` |
| Bảng D.1 | `artifact_trace.csv` |
