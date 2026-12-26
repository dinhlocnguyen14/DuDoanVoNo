# Học Máy Nâng Cao — Nhóm 07 — Đề 2: Dự Báo Vỡ Nợ và Chấm Điểm Tín Dụng Khách Hàng Thẻ

Mã nguồn và hướng dẫn tái lập toàn bộ kết quả thực nghiệm cho Báo cáo chuyên đề học phần **Học máy nâng cao (`004295`)** trên bộ dữ liệu **UCI Default of Credit Card Clients**.

- **Đề tài:** Đề 2 — Dự báo vỡ nợ và chấm điểm tín dụng khách hàng thẻ (Fintech)
- **Mã nhóm:** `G = 7`
- **Hạt giống ngẫu nhiên cố định:** `SEED = 2026 + G = 2033`
- **Tỷ lệ chia dữ liệu:** `60% Train (18.000 mẫu) / 20% Val (6.000 mẫu) / 20% Test (6.000 mẫu)`, chia phân tầng theo nhãn (`stratify=y`).
- **Chỉ số đánh giá:** Chỉ số chính **ROC-AUC** (kèm **Gini** $= 2 \cdot \text{AUC} - 1$); chỉ số phụ **KS**, **Log-loss**, **Brier score** và **Chi phí nghiệp vụ** ($5 \cdot \text{FN} + 1 \cdot \text{FP}$).

---

## 1. Cấu trúc thư mục mã nguồn (theo Phụ lục 2)

Thư mục dự án (khi đóng gói nộp đặt tên `HMNC_BCCD_N07_De2/`) được tổ chức bám sát quy định tại Phụ lục 2 của đề bài:

```text
HMNC_BCCD_N07_De2/
├── README.md                    # Môi trường, nguồn & cách tải dữ liệu, lệnh chạy lại, ánh xạ Hình/Bảng
├── config.json                  # Cấu hình cố định: group = 7, seed = 2033, tỷ lệ chia 60/20/20
├── requirements.txt             # Thư viện cốt lõi cho toàn bộ pipeline học máy (khóa phiên bản)
├── requirements-lock.txt        # Bản khóa đầy đủ phụ thuộc trực tiếp và gián tiếp của pipeline
├── requirements-ui.txt          # Thư viện bổ sung cho ứng dụng minh họa Streamlit (tùy chọn)
├── requirements-ui-lock.txt     # Bản khóa đầy đủ môi trường giao diện Streamlit
├── run_all.py                   # Chạy lại quy trình dữ liệu, chia tập, EDA, baseline và thực nghiệm B3
├── run_b3.py                    # Chạy riêng khối B3 (Hồi quy Logistic NumPy + L2: GD/SGD/Mini-batch/Momentum)
├── run_b5.py                    # Chạy khối B5 (MLP thuần NumPy, grad check, đối chứng) & B6.5 (4 bộ đặc trưng)
├── streamlit_app.py             # Ứng dụng giao diện trực quan hóa, thử ngưỡng chi phí và xuất báo cáo
├── data/                        # Khi đóng gói nộp chỉ giữ script tải; để trống data/raw/ và data/processed/
│   ├── __init__.py
│   └── download_data.py         # Tải dữ liệu gốc từ UCI, kiểm tra định dạng, in kích thước & mã băm SHA-256
├── src/
│   ├── __init__.py
│   ├── data_prep.py             # Đọc .xls 2 dòng tiêu đề, làm sạch mã, từ điển dữ liệu, chia tập (SEED = 2033)
│   ├── eda.py                   # Phân tích khám phá dữ liệu (EDA) chỉ trên tập Train, xuất hình & bảng
│   ├── features.py              # 7 đặc trưng mới, Fisher/IV, NumpyPCA, NumpyLDA, chọn đặc trưng (IV/SFS/L1)
│   ├── woe.py                   # Mã hóa Weight of Evidence (WoEEncoder cho B3 & WoEBinner đơn điệu cho R1)
│   ├── optim_linear.py          # Hồi quy Logistic + L2 thuần NumPy (GD, SGD, mini-batch, Momentum, grad_check)
│   ├── mlp.py                   # Mạng neural NumpyMLP (forward, backward BP1–BP4, grad_check, train, Early Stopping)
│   ├── pd_analysis.py           # Sorting Smoothing Method (R2 – Yeh & Lien, 2009), giải thích & công bằng (R4)
│   ├── evaluate.py              # Bộ chỉ số ROC-AUC/Gini/KS/Log-loss/Brier/Chi phí, bootstrap 1.000 vòng, theo nhóm
│   ├── hand_calc.py             # Chọn 6 mẫu chuẩn hóa và in kết quả đối chiếu 4 chữ số thập phân cho Phụ lục A
│   ├── b3_experiments.py        # Kịch bản 45 thí nghiệm Logistic NumPy, độ cong Hessian & đối chứng scikit-learn
│   ├── b5_experiments.py        # Kịch bản thí nghiệm kiến trúc/khởi tạo/tối ưu/chính quy hóa MLP & B6.5
│   └── dashboard.py             # Xác thực manifest/chỉ số và kết xuất báo cáo CSV/Excel/PNG cho Streamlit
├── tests/                       # Bộ kiểm thử tự động (unittest) cho dữ liệu, đạo hàm, mô hình và giao diện
├── docs/
│   └── figures_ch2..figures_ch6 # Bộ hình tổng hợp chất lượng cao đánh số theo Chương 2 – Chương 6 của báo cáo
└── results/
    ├── figures/                 # Hình ảnh PNG sinh tự động từ mã nguồn thực nghiệm
    ├── tables/                  # Bảng số liệu CSV đối chiếu trực tiếp với báo cáo và artifact_trace.csv
    ├── experiments/             # Hồ sơ chi tiết từng cấu hình mô hình (metadata, metrics, predictions, curve)
    └── artifacts/               # Bộ tiền xử lý và mã hóa đã khớp trên tập Train (.joblib, .npz)
```

> **Lưu ý khi đóng gói nộp bài:** Theo Phụ lục 2, thư mục `data/raw/` và `data/processed/` được để trống khi nộp (không đính kèm tệp dữ liệu gốc dung lượng lớn và không nộp kèm thư mục môi trường ảo `.venv/`). Mọi tệp dữ liệu và kết quả đều được tái tạo tự động qua `data/download_data.py` và các lệnh chạy dưới đây.

---

## 2. Môi trường phần mềm và hướng dẫn cài đặt

### 2.1. Phiên bản Python và thư viện

Môi trường đã kiểm chứng thực nghiệm của nhóm:

- **Hệ điều hành:** Windows 11 (`Windows-11-10.0.26300-SP0`, 64-bit) — mã nguồn dùng đường dẫn `pathlib.Path` độc lập nền tảng, chạy tương thích trên Windows, Linux, macOS và Google Colab.
- **Phiên bản Python:** **Python `3.14.3`** (tương thích Python `>= 3.11`).
- **Thư viện cốt lõi (`requirements.txt`):**
  - `numpy==2.4.6` (cài đặt toàn bộ thuật toán lõi ở độ chính xác `float64`)
  - `pandas==3.0.3`
  - `scipy==1.17.1`
  - `scikit-learn==1.8.0` (chỉ dùng cho tiền xử lý cơ sở, chia phân tầng và mô hình đối chứng)
  - `matplotlib==3.11.1`
  - `xlrd==2.0.2` (đọc định dạng Excel `.xls` gốc của UCI)
  - `joblib==1.5.3`
- **Thư viện giao diện minh họa tùy chọn (`requirements-ui.txt`):**
  - `streamlit==1.68.0`, `plotly==7.2.0`, `openpyxl==3.1.5`

### 2.2. Cách cài đặt

Mở terminal / PowerShell tại thư mục gốc dự án, khởi tạo môi trường ảo và cài đặt thư viện chuẩn bằng `pip install -r requirements.txt`:

**Trên Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Trên Linux / macOS / Google Colab:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

- Nếu muốn khóa chính xác cả các thư viện phụ thuộc gián tiếp như trên máy của nhóm: `pip install -r requirements-lock.txt`.
- Nếu muốn chạy thêm ứng dụng giao diện trực quan Streamlit: `pip install -r requirements-ui.txt` (hoặc `pip install -r requirements-ui-lock.txt`).

---

## 3. Nguồn dữ liệu, cách tải / đặt tệp vào `data/` và mã băm SHA-256

### 3.1. Thông tin nguồn dữ liệu và giấy phép

- **Tên bộ dữ liệu:** *Default of Credit Card Clients* — UCI Machine Learning Repository (Dataset ID: `350`).
- **Đường dẫn trang gốc:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- **Đường dẫn tải tệp nén gốc:** https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip
- **Ngày tải kiểm chứng của nhóm:** **26/11/2026** (`2026-11-26T04:05:04.840876+00:00`, tức `11:05:04` giờ Việt Nam `UTC+7`).
- **Giấy phép:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Trích dẫn bắt buộc:**
  - Bộ dữ liệu: Yeh, I.-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
  - Bài báo gốc: Yeh, I.-C., & Lien, C.-H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*. Expert Systems with Applications, 36(2), 2473–2480. https://doi.org/10.1016/j.eswa.2007.12.020

### 3.2. Kích thước tệp và mã băm SHA-256 đã dùng

| Thành phần kiểm chứng | Giá trị |
|---|---|
| Tên tệp dữ liệu gốc | `default of credit card clients.xls` |
| Kích thước tệp `.xls` | **5.539.328 byte** (~5,28 MB) |
| Mã băm **SHA-256** tệp `.xls` | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |
| Mã băm **SHA-256** gói `.zip` từ UCI | `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602` |
| Mã băm **SHA-256** bộ chia `split_manifest.csv` (`SEED = 2033`) | `08b4213d3e9a2b667ccf34bcccb305c17a885c4ff364692c02a1f0f40b2cdb0d` |

### 3.3. Cách tải tự động hoặc đặt tệp thủ công vào thư mục `data/`

- **Cách 1 — Tải tự động bằng script (Khuyến nghị):**
  ```bash
  python data/download_data.py
  ```
  Script tự động tải gói ZIP từ UCI, trích xuất an toàn tệp `default of credit card clients.xls` vào `data/raw/`, kiểm tra chữ ký định dạng workbook OLE2, ghi biên nhận `data/raw/source_metadata.json` và in thông tin kích thước cùng mã băm SHA-256 ra màn hình. *(Nếu chạy `run_all.py` ngay từ đầu, chương trình cũng tự động gọi `download_data.py` nếu chưa có tệp).*

- **Cách 2 — Đặt tệp thủ công (khi chạy ở môi trường ngoại tuyến):**
  1. Tải và giải nén tệp `default of credit card clients.xls` từ gói ZIP của UCI.
  2. Đặt tệp vào đúng đường dẫn:
     ```text
     data/raw/default of credit card clients.xls
     ```
  3. Chạy `python data/download_data.py` (hoặc giữ kèm `data/raw/source_metadata.json` khớp mã băm SHA-256 ở bảng trên). Bộ tải sẽ đối chiếu SHA-256 để đảm bảo tệp gốc khớp tuyệt đối từng byte và không bao giờ ghi đè âm thầm dữ liệu nguồn.

---

## 4. Lệnh chạy lại toàn bộ và thời gian chạy ước tính

### 4.1. Các lệnh chạy lại kết quả thực nghiệm

Tất cả lệnh dưới đây chạy từ thư mục gốc dự án với hạt giống của nhóm `--seed 2033` (giới hạn `blas_threads = 1` trong các runner để đảm bảo tính tái lập tất định):

1. **Chạy pipeline chuẩn bị dữ liệu, chia tập 60/20/20, EDA, baseline và toàn bộ thực nghiệm tối ưu Hồi quy Logistic (B1, B3):**
   ```bash
   python run_all.py --seed 2033 --include-b3
   ```
   *(Lưu ý: chạy `python run_all.py --seed 2033` nếu chỉ muốn tạo dữ liệu sạch, khóa bộ chia, xuất bảng/hình EDA Chương 1 và baseline; hoặc chạy `python run_b3.py --seed 2033` để chạy lại riêng 45 thí nghiệm Logistic B3 trên bộ chia đã khóa).*

2. **Chạy toàn bộ thực nghiệm Mạng neural nhiều lớp `NumpyMLP` (B5.2–B5.5) và so sánh 4 bộ đặc trưng kèm Bootstrap CI (B6.5):**
   ```bash
   python run_b5.py --seed 2033
   ```

3. **Chạy kiểm chứng xây dựng đặc trưng mới, Fisher/IV, `NumpyPCA`, `NumpyLDA`, 3 họ chọn đặc trưng (B6.1–B6.4) và phân nhóm WoE đơn điệu (R1):**
   ```bash
   python -m src.features
   python -m src.woe
   ```

4. **Chạy đánh giá chất lượng xác suất PD theo Sorting Smoothing Method (R2) và phân tích giải thích / công bằng trên MLP (R4):**
   ```bash
   python -m src.pd_analysis
   ```

5. **In kết quả đối chiếu từng bước tính tay (làm tròn 4 chữ số thập phân) cho Phụ lục A (B7):**
   ```bash
   python -m src.hand_calc
   ```

6. **Chạy toàn bộ kiểm thử tự động (`unittest`) và khởi động giao diện Streamlit (tùy chọn):**
   ```bash
   python -m unittest discover -s tests -v
   python -m streamlit run streamlit_app.py
   ```

### 4.2. Thời gian chạy ước tính trên máy của nhóm

Đo thực tế trên máy của nhóm (**Windows 11, CPU Intel 6 nhân / 12 luồng `Intel64 Family 6 Model 158`, Python 3.14.3**, không tính thời gian tải tệp `.zip` qua mạng lần đầu khoảng `2–5 giây`):

| Bước thực thi | Lệnh chạy | Thời gian đo thực tế | Đầu ra chính |
|---|---|---:|---|
| Tải & kiểm tra SHA-256 | `python data/download_data.py` | ~2–5 giây (lần đầu) / `< 0,1 giây` (cache) | `data/raw/*.xls`, `source_metadata.json` |
| Dữ liệu, chia tập, EDA & Baseline | `python run_all.py --seed 2033` | **~3,8 giây** | `data/processed/*`, 5 hình & 10 bảng Chương 1 |
| Thực nghiệm tối ưu Logistic (B3) | `python run_b3.py --seed 2033` *(hoặc `--include-b3`)* | **~111,4 giây** (~1,9 phút) | 45 cấu hình NumPy, 2 đối chứng `sklearn`, 6 bảng & 2 hình B3 |
| Thực nghiệm MLP & 4 bộ đặc trưng (B5, B6.5) | `python run_b5.py --seed 2033` | **~18–22 giây** | Grad check 3 kiến trúc, 12 mô hình MLP, 4 bộ B6.5 + 1.000 Bootstrap |
| Đặc trưng, PCA/LDA, chọn biến & WoE (B6, R1) | `python -m src.features` & `python -m src.woe` | **~12–15 giây** | Bảng xếp hạng IV/Fisher, đối chiếu PCA/LDA, IV/SFS/L1, bảng WoE |
| Chất lượng PD, công bằng & Tính tay (R2, R4, B7) | `python -m src.pd_analysis` & `python -m src.hand_calc` | **~3–5 giây** | Hồi quy Sorting Smoothing, biểu đồ PD, Top-5 giải thích, số liệu Phụ lục A |
| **Tổng thời gian chạy tuần tự các lệnh trên** | — | **~2,5 – 3,0 phút** | *(Toàn bộ luồng tích hợp mở rộng B1–B9 cũng chỉ ~534 giây ≈ 8,9 phút, dưới ngưỡng 60 phút)* |

> **Quy tắc chống rò rỉ dữ liệu được cưỡng chế trong mã nguồn:** Mọi phép biến đổi (`StandardScaler`, `OneHotEncoder`, `WoEEncoder`, `WoEBinner`, `NumpyPCA`, `NumpyLDA`, chọn đặc trưng IV/SFS/L1) đều **chỉ `fit` trên tập Train** (`18.000` mẫu). Hàm `load_split('test', ...)` mặc định chặn đọc tập `Test` trong suốt quá trình phát triển và lựa chọn siêu tham số/ngưỡng trên `Val`. Danh tính bộ chia được khóa cứng bằng SHA-256 trong `data/processed/split_lock.json`.

---

## 5. Bảng ánh xạ tệp kết quả với số hình, số bảng trong báo cáo

### 5.1. Bảng ánh xạ tệp hình ảnh với Số hình trong báo cáo (Chương 1 – Chương 6)

| Số hình trong báo cáo | Tệp kết quả hình ảnh | Tệp hình thành phần / đối ứng trong `results/` | Khối yêu cầu & Nội dung hiển thị |
|---|---|---|---|
| **Hình 1.1** | `results/figures/fig_1_1_train_labels.png` | — | **B1.3:** Phân bố nhãn vỡ nợ (`22,12%`) và không vỡ nợ (`77,88%`) trên tập Train (`18.000` mẫu). |
| **Hình 1.2** | `results/figures/fig_1_2_train_limit.png` | — | **B1.3:** Phân bố mật độ hạn mức tín dụng (`LIMIT_BAL`) theo trạng thái vỡ nợ trên tập Train. |
| **Hình 1.3** | `results/figures/fig_1_3_train_pay0.png` | — | **B1.3:** Tỷ lệ vỡ nợ và cỡ mẫu theo từng mã trạng thái trả nợ tháng 9 (`PAY_0`, giữ riêng `-2` và `0`). |
| **Hình 1.4** | `results/figures/fig_1_4_train_correlation.png` | — | **B1.3:** Ma trận nhiệt tương quan Pearson giữa 14 biến số định lượng trên tập Train. |
| **Hình 1.5** | `results/figures/fig_1_5_train_codes.png` | — | **B1.3:** Phân bố tần suất mã gốc của `EDUCATION` (chỉ ra `0, 5, 6`) và `MARRIAGE` (chỉ ra `0`). |
| **Hình 2.1** | `docs/figures_ch2/fig_2_1_gd_scaling_momentum.png` | — | **B2.1:** Minh họa bề mặt hàm mất mát độ cong lệch, tác động chuẩn hóa z-score và quỹ đạo Momentum. |
| **Hình 2.2** | `docs/figures_ch2/fig_2_2_perceptron_pla_pocket.png` | — | **B2.1:** Minh họa quy tắc cập nhật siêu phẳng PLA và cơ chế giữ nghiệm ít lỗi nhất của Pocket. |
| **Hình 2.3** | `docs/figures_ch2/fig_2_3_mlp_activations_early_stopping.png` | — | **B2.1:** Đồ thị hàm kích hoạt (`sigmoid`, `tanh`, `ReLU`), đạo hàm và cơ chế dừng sớm (Early Stopping). |
| **Hình 2.4** | `docs/figures_ch2/fig_2_4_pca_lda_hughes.png` | — | **B2.1:** Trực quan hóa hướng chiếu PCA vs Fisher LDA 2 lớp và đường cong hiện tượng Hughes. |
| **Hình 2.5** | `docs/figures_ch2/fig_2_5_evaluation_roc_ks_calibration_cost.png` | — | **B2.1:** Minh họa đường ROC, khoảng cách KS, đường hiệu chỉnh xác suất và hàm chi phí bất đối xứng. |
| **Hình 3.1** | `docs/figures_ch3/fig_3_1_original_iv_fisher_correlation.png` | — | **B6.1:** Xếp hạng IV & tiêu chí Fisher của 23 biến gốc và cụm tương quan cao `BILL_AMT1..6`. |
| **Hình 3.2** | `docs/figures_ch3/fig_3_2_payment_check_and_engineered_gain.png` | — | **B6.2:** Kiểm chứng giả định trễ kỳ `PAY_AMT_k / BILL_AMT_{k+1}` và mức cải thiện IV/Fisher của 7 đặc trưng mới. |
| **Hình 3.3** | `docs/figures_ch3/fig_3_3_pca_scree_loadings_lda.png` | — | **B6.3:** Biểu đồ phương sai tích lũy (Scree plot), hệ số tải PC1–PC2 của `BILL_AMT`/`PAY_AMT` và phân bố chiếu LDA. |
| **Hình 3.4** | `docs/figures_ch3/fig_3_4_feature_selection_3_families.png` | — | **B6.4:** Đối chiếu tập đặc trưng được chọn bởi 3 họ: Lọc (IV), Bọc (SFS 3-fold CV) và Nhúng (Logistic L1). |
| **Hình 3.5** | `docs/figures_ch3/fig_3_5_b65_comparison_and_hughes_curves.png` | `results/figures/b65_logistic_learning_curves.png` | **B6.5:** So sánh hiệu năng & khoảng tin cậy Bootstrap 95% trên 4 bộ đặc trưng (Logistic & MLP) kèm đường cong học. |
| **Hình 4.1** | `docs/figures_ch4/fig_4_1_woe_and_45_runs_overview.png` | — | **B3.1:** Biểu diễn WoE trên tập Train và bức tranh tổng quan 45 cấu hình thực nghiệm Logistic NumPy. |
| **Hình 4.2** | `docs/figures_ch4/fig_4_2_optimizer_curves_and_momentum_speedup.png` | `results/figures/b3_optimizer_curves.png` | **B3.1–B3.2:** Đường cong hội tụ BCE theo số bước cập nhật của GD, SGD, Mini-batch và tốc độ tăng tốc của Momentum. |
| **Hình 4.3** | `docs/figures_ch4/fig_4_3_lr_and_scaling_effect.png` | `results/figures/b3_learning_rates.png` | **B3.3:** Ảnh hưởng của 4 mức tốc độ học $\eta \in \{10^{-3}, 10^{-2}, 10^{-1}, 1\}$ trên dữ liệu chuẩn hóa, chưa chuẩn hóa và WoE. |
| **Hình 4.4** | `docs/figures_ch4/fig_4_4_logistic_verification.png` | — | **B3.4:** Kết quả kiểm tra gradient sai phân hữu hạn ($\le 10^{-6}$) và độ khớp với `scikit-learn`. |
| **Hình 4.5** | `docs/figures_ch4/fig_4_5_pla_pocket_and_model_comparison.png` | `results/figures/b4_train_errors.png`, `results/figures/b4_decision_regions.png` | **B4.3–B4.4:** Số lỗi Train theo epoch của PLA vs Pocket (5 hạt giống), vùng quyết định 2D trên mặt phẳng PCA(2) và so sánh mô hình. |
| **Hình 5.1** | `docs/figures_ch5/fig_5_1_mlp_architecture_and_grad_check.png` | — | **B5.1–B5.2:** Sơ đồ luồng lan truyền thuận/ngược `NumpyMLP` và sai số gradient trên 3 kiến trúc kiểm định. |
| **Hình 5.2** | `docs/figures_ch5/fig_5_2_architecture_activation_init.png` | `results/figures/b5_init_optimizer.png` | **B5.3:** So sánh 4 kiến trúc độ rộng/sâu, 3 hàm kích hoạt và hiện tượng kẹt đối xứng khi khởi tạo `Zeros` so với `Xavier`/`He`. |
| **Hình 5.3** | `docs/figures_ch5/fig_5_3_optimization_regularization_diagnosis.png` | `results/figures/b5_learning_curves.png` | **B5.4:** Đường cong học Train–Val so sánh Mini-batch SGD vs Momentum và tác động chống quá khớp của L2 + Early Stopping. |
| **Hình 5.4** | `docs/figures_ch5/fig_5_4_sklearn_comparison.png` | — | **B5.5:** Đối chiếu đường cong ROC và phân phối xác suất PD giữa `NumpyMLP` tự cài đặt và `MLPClassifier` (`scikit-learn`). |
| **Hình 6.1** | `docs/figures_ch6/fig_6_1_scorecard_woe_iv_and_profiles.png` | — | **R1 (B8):** Phân phối điểm Thẻ điểm tín dụng (`PDO = 20`, `600` điểm tại odds `50:1`), đóng góp điểm thành phần và hồ sơ mẫu. |
| **Hình 6.2** | `docs/figures_ch6/fig_6_2_pd_calibration_yeh_lien.png` | `results/figures/r2_pd_val.png` *(Test: `results/final/figures/r2_pd_test.png`)* | **R2 (B8):** Đồ thị phân tán & hồi quy tuyến tính Sorting Smoothing ($n = 50$, Yeh & Lien, 2009) kèm Reliability Diagram. |
| **Hình 6.3** | `docs/figures_ch6/fig_6_3_cost_thresholds_and_strategy.png` | `results/figures/r3_strategy_val.png` *(Test: `results/final/figures/r3_strategy_test.png`)* | **R3 (B8):** Đường chi phí theo ngưỡng $\tau$ (so sánh $\tau^* = 1/6$ và ngưỡng thực nghiệm) cùng đường chiến lược can thiệp. |
| **Hình 6.4** | `docs/figures_ch6/fig_6_4_explainability_and_fairness.png` | — | **R4 (B8):** Đối chiếu lý do từ chối từ Thẻ điểm vs `Gradient × Input` của MLP và chỉ số công bằng theo nhóm giới tính. |
| **Hình 6.5** | `docs/figures_ch6/fig_6_5_credit_lab_and_overall_benchmark.png` | — | **B9 & Mục 6.5:** Tổng hợp xếp hạng toàn bộ mô hình kèm khoảng tin cậy Bootstrap 95% và giao diện ứng dụng Streamlit. |

---

### 5.2. Bảng ánh xạ tệp bảng số liệu với Số bảng trong báo cáo (Chương 1 – Chương 6 & Phụ lục)

| Số bảng trong báo cáo | Tệp kết quả trong `results/tables/` (và `results/final/tables/` cho tập Test) | Nguồn sinh kết quả | Khối yêu cầu & Nội dung bảng số liệu |
|---|---|---|---|
| **Bảng 1.1** | `results/tables/data_dictionary.csv` | `src/data_prep.py` | **B1.2:** Từ điển dữ liệu đầy đủ của bộ dữ liệu (tên biến, ý nghĩa, đơn vị Đài tệ/mã, kiểu, thang đo). |
| **Bảng 1.2** | `results/tables/train_descriptive.csv`, `results/tables/train_quality.csv` | `src/eda.py` | **B1.3:** Thống kê mô tả (mean, std, phân vị), kiểm tra giá trị thiếu, âm, bằng 0 và ngoại lai IQR trên tập Train. |
| **Bảng 1.3** | `results/tables/train_undocumented_codes.csv`, `results/tables/train_pay_code_crosscheck.csv`, `results/tables/train_pay0_default_rates.csv`, `results/tables/eda_observations.csv` | `src/eda.py` | **B1.3 & B6:** Thống kê tần suất mã ngoài mô tả (`EDUCATION` `0/5/6`, `MARRIAGE` `0`, `PAY_x` `-2/0`) và đối chiếu với dư nợ/thanh toán. |
| **Bảng 1.4** | `results/tables/split_summary.csv`, `results/tables/val_unknown_categories.csv` | `src/data_prep.py`, `run_all.py` | **B1.4:** Quy mô và tỷ lệ nhãn vỡ nợ trên 3 tập Train/Val/Test (`60/20/20`, `SEED = 2033`) và các mã hiếm trên Val. |
| **Bảng 3.1** | Đầu ra `python -m src.features` (`rank_features`) & `results/tables/b3_woe_bins.csv` | `src/features.py`, `src/woe.py` | **B6.1–B6.2:** Công thức, ý nghĩa nghiệp vụ, tiêu chí Fisher và Information Value (IV) của 23 biến gốc & 7 biến mới. |
| **Bảng 3.2** | `results/tables/credit_risk_pca_summary.csv`, `results/tables/pca_val.csv` *(Test: `results/final/tables/pca_test.csv`)* | `src/features.py` (`NumpyPCA`) | **B6.3:** Trị riêng, tỷ lệ phương sai giải thích tích lũy (PC1 `BILL_AMT` giữ `90,42%`), sai số tái tạo và loadings đối chiếu `sklearn`. |
| **Bảng 3.3** | Đầu ra `python -m src.features` (`select_by_iv`, `select_by_sfs`, `select_by_l1`) & `results/tables/b65_logistic_*_features.csv` | `src/features.py` | **B6.4:** Tập đặc trưng được tuyển chọn từ 3 họ phương pháp: Lọc (IV $\ge 0,02$), Bọc (SFS 3-fold CV) và Nhúng (L1). |
| **Bảng 3.4** | `results/tables/b65_mlp_feature_sets.csv`, `results/tables/b65_logistic_feature_sets.csv`, `results/tables/b65_all_models.csv` | `src/b5_experiments.py` | **B6.5:** So sánh cùng mô hình Logistic và MLP trên 4 bộ đặc trưng *(i) gốc, (ii) gốc + 7 biến mới, (iii) PCA, (iv) chọn theo IV* kèm 95% CI. |
| **Bảng 4.1** | `results/tables/b3_curvature.csv` | `src/b3_experiments.py` | **B3.3:** Trị riêng lớn nhất, hạng số và số điều kiện ma trận Hessian tại điểm khởi tạo (chưa chuẩn hóa vs chuẩn hóa z-score). |
| **Bảng 4.2** | `results/tables/b3_experiments.csv`, `results/tables/b3_momentum_updates.csv` | `src/b3_experiments.py` | **B3.1–B3.3:** Tổng hợp 45 thí nghiệm tối ưu Logistic NumPy (GD, SGD, Mini-batch, Momentum) và số cập nhật đạt mục tiêu hội tụ. |
| **Bảng 4.3** | `results/tables/b3_gradient_checks.csv`, `results/tables/b3_sklearn_comparison.csv` | `src/b3_experiments.py` | **B3.4:** Sai số gradient tương đối ($\approx 3,21 \times 10^{-11} \le 10^{-6}$) và đối chiếu chỉ số với `scikit-learn` (lệch $< 2,33 \times 10^{-5} \le 0,005$). |
| **Bảng 4.4** | `results/b4_separability.json`, `results/tables/b4_experiments.csv`, `results/tables/b4_learning_rate_invariance.csv` | Thực nghiệm khối B4 | **B4.1–B4.3:** Bằng chứng tập Train không khả tách tuyến tính, kết quả 26 lượt chạy PLA/Pocket và kiểm chứng bất biến theo $\eta$. |
| **Bảng 4.5** | `results/tables/b4_seed_summary.csv`, `results/tables/b4_model_comparison.csv` | Thực nghiệm khối B4 | **B4.3–B4.4:** Trung bình ± độ lệch chuẩn qua 5 hạt giống (`2033..2037`) của PLA/Pocket và bảng đối chiếu với Logistic & MLP. |
| **Bảng 5.1** | `results/tables/b5_gradient_check.csv` | `src/b5_experiments.py` | **B5.2:** Bảng sai số gradient sai phân hữu hạn trung tâm theo từng tầng trọng số/bias trên 3 kiến trúc MLP ($\le 10^{-6}$). |
| **Bảng 5.2** | `results/tables/b5_val_experiments.csv` *(nhóm `architecture`, `activation`, `initialization`)* | `src/b5_experiments.py` | **B5.3:** Kết quả thực nghiệm 4 cấu hình độ rộng/sâu, 3 hàm kích hoạt (`ReLU`, `tanh`, `sigmoid`) và khởi tạo `Zeros` vs `Xavier`/`He`. |
| **Bảng 5.3** | `results/tables/b5_val_experiments.csv` *(nhóm `optimizer`, `regularization`, `sklearn_reference`)* | `src/b5_experiments.py` | **B5.4–B5.5:** So sánh Mini-batch SGD vs Momentum, L2 + Early Stopping và đối chiếu `MLPClassifier` (`scikit-learn`). |
| **Bảng 6.1** | `results/tables/r1_bin_checks.csv`, `results/tables/r1_scorecard_points.csv` | `src/woe.py` & khối R1 | **R1 (B8):** Bảng WoE, IV, kiểm tra tính đơn điệu của 10 biến và bảng quy đổi điểm thành phần Thẻ điểm tín dụng. |
| **Bảng 6.2** | `results/tables/r1_three_customers_val.csv`, `results/tables/r1_points_val.csv` *(Test: `results/final/tables/r1_three_customers_test.csv`)* | Khối R1 | **R1 (B8):** Minh họa chấm điểm chi tiết cho 3 khách hàng và kiểm chứng tổng điểm thành phần khớp điểm từ mô hình. |
| **Bảng 6.3** | `results/tables/r2_pd_val.csv`, `results/tables/r2_*_reliability.csv`, `results/tables/r2_*_smoothing.csv` *(Test: `results/final/tables/r2_pd_test.csv`)* | `src/pd_analysis.py` | **R2 (B8):** Kết quả hồi quy OLS $P_i = A + B \cdot \widehat{\text{PD}}_i$ theo Sorting Smoothing ($n = 50$): $R^2, A, B$ và Brier score đối chiếu [5]. |
| **Bảng 6.4** | `results/tables/r3_costs_val.csv`, `results/tables/r3_*_curve.csv` *(Test: `results/final/tables/r3_costs_test.csv`)* | `src/evaluate.py` & khối R3 | **R3 (B8):** So sánh tổng chi phí và chi phí/khách hàng giữa ngưỡng lý thuyết $\tau^* = 1/6$, ngưỡng $0,5$ và ngưỡng tối ưu trên Val. |
| **Bảng 6.5** | `results/tables/r4_scorecard_reasons_val.csv`, `results/tables/r4_mlp_same_customers_val.csv` *(Test: `results/final/tables/r4_*_test.csv`)* | `src/pd_analysis.py` & khối R4 | **R4a (B8):** Top 3 lý do rủi ro từ Thẻ điểm đối chiếu với đóng góp `Gradient × Input` của MLP trên 5 khách hàng rủi ro cao nhất. |
| **Bảng 6.6** | `results/tables/r4_groups_val.csv` *(Test: `results/final/tables/r4_groups_test.csv`)* | `src/pd_analysis.py`, `src/evaluate.py` | **R4b (B8):** Chỉ số ROC-AUC, tỷ lệ gắn cờ và tỷ lệ bỏ sót theo nhóm giới tính khi giữ và khi loại bỏ `SEX, MARRIAGE, AGE`. |
| **Bảng 6.7** | `results/tables/model_comparison_val.csv`, `results/tables/baseline_val_metrics.csv`, `results/tables/paired_auc_differences_val.csv` *(Test: `results/final/tables/model_comparison_test.csv`, `paired_auc_differences_test.csv`)* | `src/evaluate.py` | **B9.1 & Mục 6.5:** Bảng tổng hợp toàn bộ mô hình (kèm baseline), khoảng tin cậy Bootstrap 95% (`1.000` vòng) và kiểm định ghép cặp $\Delta\text{AUC}$. |
| **Bảng 6.8** | `results/tables/error_analysis_val.csv` *(Test: `results/final/tables/error_analysis_test.csv`)* | Khối B9.2 | **B9.2:** Phân tích các mẫu dự đoán sai điển hình (bỏ sót vỡ nợ FN và cảnh báo nhầm FP). |
| **Bảng A.1 – A.3** | `results/tables/b7_samples.csv`, `results/tables/b7_1_pla_steps.csv`, `results/b7_1_verification.json` & đầu ra `python -m src.hand_calc` | `src/hand_calc.py` | **Phụ lục A (B7.1–B7.3):** Ma trận 6 mẫu × 2 đặc trưng Fisher lớn nhất (`SEED = 2033`) và số liệu đối chiếu 4 chữ số thập phân (sai khác $\le 10^{-4}$). |
| **Bảng D.1** | `results/tables/artifact_trace.csv` *(kèm `results/run_metadata.json`, `results/b3_run_metadata.json`)* | `run_all.py` | **Phụ lục D (B10):** Bảng truy vết tự động ánh xạ từng tệp bảng/hình tới hàm sinh, tập dữ liệu, `SEED` và mã băm SHA-256. |

---

## 6. Giao diện minh họa Streamlit (Điểm khuyến khích Mục 6.5)

Dự án đi kèm ứng dụng tương tác tại `streamlit_app.py` gồm 4 màn hình: **Tổng quan dữ liệu**, **Khám phá dữ liệu (EDA trên Train)**, **Kết quả mô hình & Thử ngưỡng chi phí**, **So sánh mô hình & Xuất báo cáo (CSV UTF-8 BOM / Excel 4 sheet / PNG)**.

```bash
pip install -r requirements-ui.txt
python -m streamlit run streamlit_app.py
```

Sau khi chạy lệnh, mở trình duyệt tại địa chỉ `http://127.0.0.1:8501` (nhấn `Ctrl+C` tại terminal để dừng). Ứng dụng chỉ đọc kết quả đã kiểm chứng trên tập Train/Val, không bao giờ tự động đọc `test.csv` hay huấn luyện ngầm làm thay đổi kết quả đã khóa.
