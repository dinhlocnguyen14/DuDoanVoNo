# Học máy nâng cao — Nhóm 07 — Đề 2

Dự báo vỡ nợ và chấm điểm tín dụng khách hàng thẻ trên bộ dữ liệu UCI Default of Credit Card Clients.

**Mã nhóm:** `G = 7`. **Hạt giống:** `SEED = 2026 + 7 = 2033`.

**Bài toán nghiệp vụ:** bộ phận quản trị rủi ro dùng xác suất vỡ nợ tháng tới để xếp hạng khách hàng và chọn trường hợp cần can thiệp. Theo đề, bỏ sót một khách hàng sẽ vỡ nợ tốn 5 đơn vị, can thiệp nhầm khách hàng tốt tốn 1 đơn vị; ví dụ 2 ca bỏ sót và 3 ca can thiệp nhầm có tổng chi phí 13. Chỉ số chính là ROC-AUC, kèm Gini; KS, log-loss, Brier và chi phí bổ sung thông tin về khả năng phân biệt, chất lượng xác suất và quyết định theo ngưỡng.

**Phân công từ 05/12/2026:** Người 1 nhận toàn bộ phần A + B (dữ liệu, đánh giá, tích hợp, mô hình tuyến tính); Người 2 nhận toàn bộ phần C + D (MLP, chất lượng PD, đặc trưng, PCA/LDA, WoE). Các ký hiệu phần A–D trong bằng chứng cũ dùng để truy vết công việc, không còn là bốn người riêng biệt.

## 1. Trạng thái triển khai

Đã triển khai phần A ở giai đoạn chuẩn bị dữ liệu, EDA và hạ tầng đánh giá:

- Tải dữ liệu gốc và ghi nguồn, thời điểm tải, kích thước, SHA-256.
- Đọc đúng `.xls`, kiểm tra schema, ID, nhãn, giá trị thiếu và dữ liệu không hữu hạn.
- Chia phân tầng 60/20/20, lưu thứ tự mẫu và khóa danh tính bộ chia.
- Làm sạch theo quy tắc cố định; tiền xử lý chỉ fit trên Train.
- Từ điển dữ liệu, 5 hình EDA và bảng nhận xét định lượng trên Train.
- Bộ chỉ số, đường ngưỡng chi phí, bootstrap AUC, đánh giá theo nhóm và baseline xác suất hằng trên Val.
- Truy vết bảng/hình, phiên bản môi trường, hash mã nguồn, kiểm thử các hợp đồng dữ liệu/chỉ số.

**Cập nhật 05/12/2026:** Đã triển khai thêm **B3 — Tối ưu Gradient Descent**: hồi quy logistic NumPy + L2, GD/SGD/mini-batch/Momentum, WoE học trên Train, kiểm tra gradient và đối chứng scikit-learn. Có 45 thí nghiệm NumPy và 2 đối chứng trên Val; kết quả và phân tích ở mục 9.

**Bổ sung B4 ngày 10/12/2026:** đã có PLA/Pocket NumPy, kiểm tra khả tách bằng LP, runner thực nghiệm nhiều seed và đầu ra Val theo định dạng chung; xem mục 10. `src/features.py` và `WoEBinner` cũng đã có mã đặc trưng/PCA/LDA/WoE; bộ thực nghiệm B6 đầy đủ còn cần tích hợp.

`run_all.py` mặc định chạy nền dữ liệu/EDA/baseline; thêm `--include-b3 --include-b4` để chạy hai khối mô hình tuyến tính. `run_b3.py` và `run_b4.py` chạy riêng từng khối trên bộ chia đã khóa. MLP, thẻ điểm hoàn chỉnh, tính tay B7 và R1–R4 còn ở các bước tiếp theo. Baseline xác suất hằng vẫn được giữ làm mốc so sánh.

Kế hoạch đầy đủ: [KE_HOACH_PHAT_TRIEN_VA_PHAN_CONG_DE2.md](KE_HOACH_PHAT_TRIEN_VA_PHAN_CONG_DE2.md).

## 2. Cài đặt và chạy

### Khởi động nhanh toàn bộ ứng dụng

Mở PowerShell tại thư mục gốc dự án, tạo môi trường và cài cả hai nhóm dependency:

```powershell
cd D:\Project\HocMayNC
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-ui-lock.txt
.\.venv\Scripts\python.exe -m pip install "xlrd>=2.0.1"
```

Sau đó chạy pipeline dữ liệu cùng B3/B4 bằng seed của nhóm:

```powershell
.\.venv\Scripts\python.exe run_all.py --seed 2033 --include-b3 --include-b4
```

Khởi động giao diện Streamlit:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Mở trình duyệt tại `http://127.0.0.1:8501`. Nhấn `Ctrl+C` trong cửa sổ terminal để dừng ứng dụng.

Nếu đã chạy pipeline và chỉ cần mở lại giao diện:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Nếu chỉ muốn chạy lại thí nghiệm B3 trên bộ chia đã khóa:

```powershell
.\.venv\Scripts\python.exe run_b3.py --seed 2033
```

### Giao diện Streamlit — Nguyễn Đình Lộc

Ứng dụng tại `streamlit_app.py` có bốn màn hình: Tổng quan dữ liệu, Khám phá dữ liệu, Kết quả mô hình, So sánh và xuất báo cáo. Plotly hiển thị biểu đồ tương tác; Matplotlib tạo hình PNG; báo cáo có CSV UTF-8 BOM và Excel bốn sheet.

Chạy từ thư mục gốc dự án sau khi tạo `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ui-lock.txt
.\.venv\Scripts\python.exe run_all.py --seed 2033 --include-b3
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Mở `http://127.0.0.1:8501`. Nếu đã có đầy đủ đầu ra pipeline, bỏ qua bước `run_all.py`. Dừng ứng dụng bằng `Ctrl+C`. `requirements-ui.txt` khóa các thư viện trực tiếp; `requirements-ui-lock.txt` lưu toàn bộ môi trường giao diện. Bộ thư viện pipeline vẫn có tệp khóa riêng như hướng dẫn bên dưới.

Ứng dụng đọc baseline, Logistic B3 và PLA/Pocket B4 đã sinh trên 6.000 mẫu Val; MLP chưa triển khai. Chạy `run_b3.py`/`run_b4.py` hoặc thêm `--include-b3 --include-b4` vào lệnh pipeline để tạo kết quả. B4 xuất điểm quyết định, không có PD, log-loss hoặc Brier. EDA dùng Train; ứng dụng không đọc `test.csv` hoặc tự huấn luyện khi đổi màn hình. CSV/Excel/PNG được tạo khi bấm tải xuống để tránh chặn trang khi có nhiều thí nghiệm.

- Màn hình kết quả cho phép thử ngưỡng Val và tra cứu ID. Thử ngưỡng không sửa tệp nguồn; bộ lọc ID không thay đổi chỉ số toàn bộ Val.
- Màn hình xuất báo cáo dùng ngưỡng chính thức và toàn bộ Val của các thí nghiệm đang chọn. Excel gồm `Metrics`, `Predictions`, `Config`, `DataSummary`.
- Nếu thiếu đầu ra, ứng dụng thông báo tên tệp và hướng dẫn chạy pipeline. Một thí nghiệm lỗi bị loại khỏi danh sách; EDA và các thí nghiệm hợp lệ vẫn xem được.
- Mô hình bổ sung đặt tại `results/experiments/<experiment_id>/`: `metadata.json`, `metrics.csv`, `predictions.csv` và tùy chọn `learning_curve.csv`. Metadata theo mục 10 của kế hoạch; `metrics.csv` có một dòng, gồm `experiment_id,model,split,seed` và toàn bộ trường của `binary_metrics`. Dự đoán theo hợp đồng tại mục 6 bên dưới. Bộ đọc kiểm tra hash manifest, ID/thứ tự, nhãn, điểm, ngưỡng và đối chiếu chỉ số trước khi hiển thị.

Kiểm tra giao diện và xuất báo cáo dùng [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest) cùng kiểm thử Python:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Các kiểm thử tích hợp giao diện cần dữ liệu đã sinh từ pipeline và phụ thuộc trong `requirements-ui-lock.txt`. Nếu chỉ cài môi trường pipeline, chạy riêng `python -m unittest discover -s tests -p test_data_and_metrics.py -v`.

Các kiểm thử bao gồm dữ liệu/chỉ số, thuật toán Logistic/WoE, đọc lại tham số và kết quả B3, cùng giao diện/báo cáo. Đã có kiểm tra chuyển màn hình, thử ngưỡng, tìm ID, lựa chọn rỗng, thiếu kết quả, từ chối dữ liệu sai và đọc lại Excel/CSV/PNG. AppTest không thay thế kiểm tra trực quan trên trình duyệt và máy khác.

### Pipeline dữ liệu

Môi trường đã kiểm chứng: **Windows, Python 3.14.3**, NumPy 2.4.6, pandas 3.0.3, SciPy 1.17.1, scikit-learn 1.8.0, Matplotlib 3.11.1, xlrd 2.0.2, joblib 1.5.3. Dùng cùng phiên bản Python để tái lập môi trường đã kiểm chứng; chưa xác nhận các phiên bản Python khác.

PowerShell tại thư mục dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install "xlrd>=2.0.1"
.\.venv\Scripts\python.exe run_all.py --seed 2033 --include-b3
```

`requirements.txt` khóa các thư viện trực tiếp; `requirements-lock.txt` ghi cả các phụ thuộc gián tiếp của môi trường đã chạy. Không cần kích hoạt virtualenv nếu dùng đường dẫn Python như trên.

Kiểm thử:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Kết quả kiểm chứng: **11 kiểm thử đạt**. Chạy lại pipeline cùng seed cho **26 tệp dữ liệu, bảng và hình giống hệt từng byte**; bằng chứng ở `results/reproducibility_check.json`. Kiểm tra này thực hiện trên cùng máy, không thay cho kiểm tra máy khác/Colab mới cuối dự án.

Chỉ tải dữ liệu:

```powershell
.\.venv\Scripts\python.exe data/download_data.py
```

Lần chạy đầu cần Internet để tải dữ liệu/thư viện. Các lần chạy tiếp theo dùng cache dữ liệu và kiểm tra hash; dữ liệu gốc không bị tự động ghi đè. Lệnh có thể chạy từ thư mục khác vì các đường dẫn mặc định được tính theo vị trí mã nguồn.

Thời gian xử lý phần A quan sát lần đầu khoảng **3,83 giây sau tải và khởi tạo thư viện** trên máy hiện tại; tổng thời gian khởi động tiến trình phụ thuộc máy/cache. Đây không phải thời gian toàn bộ thực nghiệm B1–B10. Số đo từng lần nằm trong `results/run_metadata.json`.

## 3. Nguồn và giấy phép dữ liệu

- Nguồn chính thức: [UCI, bộ dữ liệu 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
- Tệp tải: [ZIP chính thức](https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip).
- Tệp Excel: `default of credit card clients.xls`.
- Ngày tải của lần chuẩn bị này: **26/11/2026**, thời điểm nguồn `2026-11-26T04:05:04.840876+00:00`, tương ứng 11:05:04 giờ Việt Nam.
- Kích thước Excel: **5.539.328 byte**.
- SHA-256 Excel: `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`.
- Giấy phép theo UCI: **CC BY 4.0**.
- Dữ liệu: Yeh, I.-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI. DOI: [10.24432/C55S3H](https://doi.org/10.24432/C55S3H).
- Bài báo cần đọc/trích dẫn theo đề: Yeh, I.-C., & Lien, C.-H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*. Expert Systems with Applications, 36(2), 2473–2480. DOI: [10.1016/j.eswa.2007.12.020](https://doi.org/10.1016/j.eswa.2007.12.020).

Receipt chính xác của máy chạy được lưu tại `data/raw/source_metadata.json` và sao chép sang `results/source_metadata.json`. README ghi lần tải đã kiểm chứng; một máy mới có thể có thời điểm tải khác. Ghi nhận biến đổi của nhóm: đổi tên nhãn thành `default`, chuẩn hóa schema, gộp mã EDUCATION không được mô tả và tạo đầu vào baseline; tệp Excel gốc giữ nguyên byte.

Không nộp kèm dữ liệu gốc dung lượng lớn; các thư mục dữ liệu sinh lại được đã được đưa vào `.gitignore`. Khi đóng gói ZIP vẫn phải chủ động loại `.venv`, dữ liệu gốc và các tệp trung gian không cần thiết; `.gitignore` không tự lọc nội dung ZIP.

## 4. Bộ chia chính thức và quy tắc chống rò rỉ

| Tập | Số mẫu | Không vỡ nợ | Vỡ nợ | Tỷ lệ vỡ nợ |
|---|---:|---:|---:|---:|
| Train | 18.000 | 14.018 | 3.982 | 22,1222% |
| Val | 6.000 | 4.673 | 1.327 | 22,1167% |
| Test | 6.000 | 4.673 | 1.327 | 22,1167% |

Chia hai bước bằng `train_test_split`, cả hai đều `stratify=y`, `random_state=2033`: giữ Train 60%, rồi chia phần còn lại thành Val/Test bằng nhau. Không chia lại riêng cho từng mô hình.

- `data/processed/split_manifest.csv`: ID, tên tập và vị trí trong tập; **giữ nguyên thứ tự này để chọn 6 mẫu B7**.
- `data/processed/split_lock.json`: seed, mã nhóm, hash nguồn và hash manifest; runner từ chối thay bộ chia hiện có nếu danh tính thay đổi.
- Hash manifest hiện tại: `08b4213d3e9a2b667ccf34bcccb305c17a885c4ff364692c02a1f0f40b2cdb0d`.
- Tiền xử lý chỉ fit trên Train; EDA có nhãn và các nhận xét thực hiện trên Train.
- Chỉ dùng tổng số mẫu/tỷ lệ nhãn Test để kiểm tra chia tập theo B1.4. Chưa tạo dự đoán, chưa tính chỉ số hay chọn mô hình trên Test.
- Test được lưu CSV riêng; không xuất ma trận Test đã biến đổi ở giai đoạn này.
- `load_split('test', ...)` mặc định từ chối, cần `allow_test=True` ở giai đoạn đánh giá cuối. Đây là quy ước phần mềm, không phải cơ chế khóa truy cập hệ điều hành.

## 5. Quy tắc làm sạch và schema bàn giao

| Thành phần | Cách xử lý |
|---|---|
| ID | Giữ để truy vết, loại khỏi mọi đầu vào mô hình. |
| Nhãn | `default`, 0 = không vỡ nợ, 1 = vỡ nợ. PLA tự đổi sang ±1. |
| EDUCATION | Gộp 0/5/6 thành 0 = mã không được mô tả; giữ 4 = khác riêng. |
| MARRIAGE | Giữ 0 là nhóm không được mô tả; không tự gán là độc thân/khác. |
| SEX/EDUCATION/MARRIAGE | One-hot, không coi mã số là đại lượng liên tục. |
| PAY_0, PAY_2…PAY_6 | Giữ -2/0 riêng, chưa khẳng định ý nghĩa; baseline one-hot cả 6 cột để tránh áp đặt thứ tự cho mã chưa rõ. |
| LIMIT_BAL, AGE, BILL_AMT1…6, PAY_AMT1…6 | StandardScaler fit trên Train; giữ giá trị âm/0 và ngoại lai, chưa clipping hoặc winsorize. |
| Thiếu/không hữu hạn | Dữ liệu hiện tại không có; pipeline dừng nếu gặp thay vì impute âm thầm. |
| Mã mới trên Val | OneHotEncoder `handle_unknown='ignore'`: toàn 0 trong khối tương ứng, có bảng thống kê mã chưa gặp. |

Baseline có **14 cột số + 73 cột one-hot = 87 cột**, kiểu float64. Đây là biểu diễn nền tảng, không thay cho 23 biến gốc trong B6. Người 2 dùng các CSV trước one-hot để tạo đặc trưng, WoE và PCA/LDA; khi cần mã gốc EDUCATION trước gộp, đọc workbook gốc và ghép ID theo manifest. EDA dùng mã gốc trên Train trước gộp để không che giấu vấn đề dữ liệu.

Ở bộ chia này, Val có 1 mẫu `PAY_4=8` và 1 mẫu `PAY_5=8` chưa xuất hiện trong Train. Pipeline ghi nhận chúng nhưng không học lại danh mục từ Val.

Kiểm chứng mã PAY: `train_pay_code_crosscheck.csv` ghi số mẫu, trung vị dư nợ/thanh toán, tỷ lệ dư nợ bằng 0/âm và thanh toán bằng 0 cho từng mã/tháng. Ví dụ Train có `PAY_0=-2` với tỷ lệ dư nợ bằng 0 khoảng 24,53%; `PAY_0=0` có trung vị dư nợ 49.740 TWD. Các thống kê này **chưa đủ xác nhận định nghĩa chính thức của -2/0**; tiếp tục giữ chúng riêng. Bảng đối chiếu dùng số tiền cùng tháng, chưa xác minh giả định tỷ lệ `PAY_AMT_k/BILL_AMT_(k+1)` dành cho phần đặc trưng của Người 2.

## 6. Sử dụng dữ liệu và chỉ số dùng chung

Ví dụ mô hình cho cả hai người, chạy từ thư mục gốc dự án:

```python
import numpy as np
from src.evaluate import binary_metrics

train = np.load('data/processed/train_baseline.npz', allow_pickle=False)
val = np.load('data/processed/val_baseline.npz', allow_pickle=False)
X_train, y_train = train['X'], train['y']
X_val, y_val = val['X'], val['y']
# model.fit(X_train, y_train)          # Mô hình tự cài đặt của Người 1/Người 2
# pd_val = model.predict_proba(X_val) # Quy ước: PD lớp 1, vector (n,)
# metrics = binary_metrics(y_val, pd_val, threshold=0.5)
```

Ví dụ đặc trưng cho Người 2:

```python
from src.data_prep import FEATURE_COLUMNS, TARGET, load_split

train = load_split('train', 'data/processed')
val = load_split('val', 'data/processed')
X_train, y_train = train[FEATURE_COLUMNS], train[TARGET]
# Fit các phép biến đổi trên Train, sau đó transform Val.
```

Các hàm tại `src/evaluate.py`:

- `binary_metrics(y, scores, threshold=..., probabilities=True)`: AUC, Gini, KS, log-loss, Brier, TP/FP/FN/TN, tỷ lệ gắn cờ/bỏ sót, `5*FN + FP` và chi phí bình quân.
- KS là `max(abs(TPR-FPR))`, không nhân 100; AUC cho biết chiều xếp hạng. Nhóm chỉ có một lớp được ghi AUC/Gini/KS không xác định, không ép thành 0.
- Với PLA: truyền `probabilities=False, threshold=0`; không tính log-loss/Brier từ điểm quyết định chưa hiệu chỉnh.
- `select_threshold_on_val`: chọn trên Val theo `5*FN + FP`; nếu hòa, ưu tiên ít can thiệp hơn. Bao gồm phương án không can thiệp và can thiệp tất cả, xử lý các điểm PD bằng nhau cùng nhau.
- `threshold_curve`: xuất tỷ lệ gắn cờ/bỏ sót theo ngưỡng; quyết định dương khi `score >= threshold`.
- `bootstrap_auc(..., seed=2033, n_bootstrap=1000)`: bootstrap phân tầng percentile 95%; giữ số lượng từng lớp. CI mô tả bất định đánh giá với mô hình và split đã cố định, không bao gồm bất định huấn luyện. Chưa chạy bootstrap trên Test.
- `metrics_by_group`: bảng chỉ số theo nhóm, cùng ngưỡng đã chọn. Hàm đánh giá không tự học/chọn mô hình.

### Quy ước loss và L2

Với mẫu nhãn $y_i\in\{0,1\}$ và xác suất mô hình $\hat p_i\in(0,1)$, hàm loss cơ sở là binary cross-entropy (BCE) trung bình:

$$
J_{\mathrm{BCE}}=-\frac1n\sum_i\left[y_i\log \hat p_i+(1-y_i)\log(1-\hat p_i)\right].
$$

Logistic tự cài đặt dùng `loss=BCE_mean` và quy ước nhãn/dấu như sau:

- Có L2: $J=J_{\mathrm{BCE}}+\frac{\lambda}{2}\lVert w\rVert_2^2$, trong đó chỉ trọng số $w$ bị phạt; bias không bị phạt.
- Gradient: $\partial J/\partial w=X^\top(\hat p-y)/n+\lambda w$, $\partial J/\partial b=\mathrm{mean}(\hat p-y)$.
- Không L2 hoặc tài liệu tính tay B7.1: đặt $\lambda=0$; loss và gradient không có thành phần chính quy.
- MLP dùng cùng BCE trung bình ở tầng ra sigmoid. Với L2: $J=J_{\mathrm{BCE}}+\frac{\lambda}{2}\sum_\ell\lVert W_\ell\rVert_F^2$, bias ở mọi tầng không bị phạt.
- Khi đối chứng scikit-learn, ghi rõ phép quy đổi L2/C và cùng fit trên Train; objective của thư viện phải tương đương về mặt hệ số trước khi so chỉ số. Nếu không đạt cùng objective, chỉ đối chứng hiện tượng hội tụ/chất lượng, không nói kết quả bằng hệt.

PLA không dùng BCE/L2 như loss huấn luyện: dùng quy tắc cập nhật trên mẫu sai $y_i g_i\le0$ với nhãn $y_i\in\{-1,+1\}$, theo đúng quy ước ở B4.

### Định dạng lưu thí nghiệm và kết quả

Mỗi thí nghiệm mô hình/đặc trưng của hai người phải lưu đủ để tái lập và ghép báo cáo:

- `experiment_id`: chuỗi ổn định, ví dụ `B3_logistic_gd_l2_seed2033`, phản ánh mô hình/thuật toán/cấu hình.
- `seed`: luôn là `2033` cho seed chính; seed phụ cho thí nghiệm nhiều lần phải ghi riêng.
- `model`, `algorithm`, `feature_set`, `split`: tên mô hình, GD/SGD/mini-batch/Momentum, bộ đặc trưng và tập đang đánh giá.
- `hyperparameters`: learning rate, batch size, epoch, kiến trúc, activation, `lambda_l2`, ngưỡng và các tham số khác.
- `environment`: Python, NumPy, pandas, thư viện liên quan và hash mã nguồn; không ghi máy cụ thể làm giá trị kết quả.
- `metrics`: dùng cùng tên cột với `binary_metrics`, ví dụ `roc_auc`, `gini`, `ks`, `log_loss`, `brier`, `cost_total`, `cost_per_customer`.

Kết quả tổng hợp lưu dạng CSV một dòng mỗi cấu hình/cấu hình-pivot trong `results/tables/`; dự đoán lưu dạng CSV theo hàng khách hàng. Các cột dự đoán bắt buộc dùng thứ tự sau:

| Cột | Kiểu/ý nghĩa |
|---|---|
| `ID` | Mã khách hàng, lấy từ split manifest |
| `y` | Nhãn 0/1 |
| `pd` hoặc `decision` | Logistic/MLP lưu xác suất PD ở `pd`; PLA lưu điểm quyết định ở `decision` |
| `predicted` | Nhãn dự đoán theo ngưỡng đã ghi |
| `threshold` | Ngưỡng dùng để tạo `predicted` |

Nếu Logistic/MLP không hiệu chỉnh xác suất, không thay `pd` bằng sigmoid tùy ý rồi tuyên bố xác suất đã hiệu chỉnh. Với PLA, không tính log-loss/Brier từ `decision`. Tham số huấn luyện, bộ siêu tham số và learning curve lưu JSON/CSV riêng kèm `experiment_id`; không ghi đè kết quả hoặc split đã khóa.

## 7. Bảng/hình và kết quả hiện tại

| Tệp trong `results/` | Nội dung | Khối |
|---|---|---|
| `tables/data_dictionary.csv` | Tên biến, ý nghĩa, đơn vị, kiểu, thang đo và mã | B1.2 |
| `tables/split_summary.csv` | Kích thước/tỷ lệ nhãn ba tập | B1.4 |
| `tables/train_descriptive.csv` | Thống kê mô tả Train | B1.3 |
| `tables/train_quality.csv` | Thiếu, âm, 0, số giá trị, ngoại lai IQR ở biến số | B1.3 |
| `tables/train_undocumented_codes.csv` | Số lượng mã không được mô tả | B1.3 |
| `tables/train_pay_code_crosscheck.csv` | Đối chiếu PAY với dư nợ/thanh toán | B1.3/B6 |
| `tables/val_unknown_categories.csv` | Mã Val chưa gặp khi fit Train | B1.4 |
| `figures/fig_1_1_train_labels.png` | Phân bố nhãn Train | B1.3 |
| `figures/fig_1_2_train_limit.png` | Hạn mức theo nhãn | B1.3 |
| `figures/fig_1_3_train_pay0.png` | Tỷ lệ vỡ nợ theo PAY_0, kèm cỡ mẫu | B1.3 |
| `figures/fig_1_4_train_correlation.png` | Tương quan biến số | B1.3 |
| `figures/fig_1_5_train_codes.png` | Phân bố mã EDUCATION/MARRIAGE | B1.3 |
| `tables/eda_observations.csv` | Nhận xét định lượng cho từng hình | B1.3 |
| `tables/baseline_val_metrics.csv` | Baseline xác suất hằng trên Val | Chuẩn bị B9 |
| `tables/baseline_val_predictions.csv` | ID, nhãn, PD baseline trên Val | Truy vết |
| `tables/artifact_trace.csv` | Ánh xạ đầu ra → hàm → khối → split → seed/hash nguồn | Chuẩn bị Phụ lục D |
| `run_metadata.json` | Môi trường, thời gian, hash mã và trạng thái hoàn thành | Tái lập |

Số hình hiện tại dự kiến thuộc Chương 1, có thể cập nhật khi ghép báo cáo. Bảng truy vết phải được mở rộng cùng phần mô hình tuyến tính của Người 1 và phần MLP/đặc trưng của Người 2.

Một số kết quả EDA để nhóm kiểm chứng và tự diễn giải:

- Train có 22,12% vỡ nợ; đoán lớp đông nhất vẫn đạt accuracy 77,88%.
- Trung vị hạn mức: không vỡ nợ 150.000 TWD; vỡ nợ 90.000 TWD.
- `PAY_0=-1`: tỷ lệ vỡ nợ 16,43% (`n=3420`); `PAY_0=2`: 68,90% (`n=1624`).
- Tương quan `BILL_AMT1`–`BILL_AMT2` là 0,9507.
- Train có 196 mẫu EDUCATION thuộc 0/5/6 và 34 mẫu MARRIAGE=0.
- Baseline PD hằng lấy tỷ lệ Train cho **Val AUC = 0,5**, **Brier ≈ 0,172252**. Đây là mốc so sánh, chưa thể hiện chất lượng mô hình học máy.

## 8. Bàn giao và phần còn lại

- **Người 1 (A + B):** đã có nền dữ liệu/EDA/đánh giá, B3 Logistic + L2 và triển khai B4 PLA/Pocket. Tiếp theo ghép báo cáo tiến độ từ GD/PLA, hoàn thiện tính tay GD/PLA, thẻ điểm và ngưỡng chi phí; tích hợp MLP/đặc trưng của Người 2; bổ sung so sánh MLP của B4.4, điều phối đánh giá cuối sau khi khóa cấu hình và kiểm tra trên máy/Colab mới.
- **Người 2 (C + D):** triển khai MLP, gradient check và phân tích chất lượng PD; dùng CSV trước one-hot để tạo đặc trưng, Fisher/IV, PCA/LDA, chọn đặc trưng và WoE. Giữ thứ tự hàng/ID, ghi mọi cấu hình; bàn giao phép biến đổi fit trên Train và kết quả MLP cho Người 1.
- **Cả hai:** chỉ đánh giá Val khi phát triển; làm lý thuyết, tính tay và giải thích kết quả theo phần phụ trách, phối hợp R4, kiểm tra chéo, hoàn thiện báo cáo và bảo vệ. Chi tiết tiến độ theo tuần và đầu ra bàn giao nằm trong tài liệu kế hoạch.

Chưa có kiểm chứng chạy trên máy khác/Colab mới; môi trường `.venv` hiện tại được tạo mới trên máy làm việc. Dự án ban đầu chưa có Git; cần tạo kho và giữ lịch sử commit theo từng thành viên khi nhóm bắt đầu cộng tác.

Theo mục 7 PDF, nhóm cần khai báo việc dùng công cụ AI trong Phụ lục C và tự hiểu/kiểm chứng các kết quả. README này là tài liệu kỹ thuật bàn giao, không thay cho phần phân tích học thuật và việc đọc tài liệu tham khảo của từng thành viên.

## 9. B3 — Tối ưu Gradient Descent – Chương 1 (1,25 điểm)

Tên khối theo [đề bài, trang 6](BCCD_HMNC_004295_DeBai_5De.pdf#page=6). Áp dụng cho Đề 2 theo trang 13: **hồi quy logistic trên đặc trưng đã chuẩn hóa và đặc trưng WoE**, phục vụ dự báo vỡ nợ và chấm điểm tín dụng.

### Chạy và sử dụng mô hình

Nếu đã có dữ liệu và bộ chia khóa:

```powershell
.\.venv\Scripts\python.exe run_b3.py --seed 2033
```

Chạy từ dữ liệu gốc qua EDA, baseline và B3:

```powershell
.\.venv\Scripts\python.exe run_all.py --seed 2033 --include-b3
```

Runner không đọc `test.csv` để huấn luyện, chọn cấu hình hay đánh giá. `run_all.py` chỉ tạo/lưu Test khi chia dữ liệu. B3 giữ nguyên ID, thứ tự hàng và tên cột; kiểm tra ma trận đã lưu với bộ tiền xử lý trước khi huấn luyện.

```python
from src.optim_linear import LogisticRegression

model = LogisticRegression(optimizer="momentum", learning_rate=0.1,
                           l2=0.001, max_epochs=300, seed=2033)
model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
pd_val = model.predict_proba(X_val)  # vector (n,), PD của lớp 1
```

`fit` khởi tạo lại tham số mỗi lần gọi; mặc định trọng số và bias bằng 0. Val chỉ dùng ghi đường học, không cập nhật tham số hoặc chọn checkpoint. Mô hình trả tham số ở lần cập nhật cuối; trạng thái `max_epochs` nghĩa là hết ngân sách, không phải đã hội tụ. Trường hợp số không hữu hạn được dừng và trả checkpoint hữu hạn gần nhất với trạng thái lỗi rõ ràng.

### Thuật toán và ngân sách thực nghiệm

- Loss dùng BCE trung bình tính ổn định từ logits; phạt `lambda * ||w||² / 2`, không phạt bias. Gradient theo mục 6.
- GD cập nhật toàn bộ Train. SGD xáo trộn Train mỗi epoch, cập nhật từng mẫu. Mini-batch dùng 256 mẫu/lô và vẫn cập nhật lô cuối thiếu mẫu.
- Momentum theo `v = beta*v + gradient`, `theta = theta - eta*v`, `beta=0,9`, dùng toàn bộ Train. GD và Momentum cùng khởi tạo, cùng learning rate và cùng ngân sách 300 cập nhật.
- Bốn learning rate: `0,001; 0,01; 0,1; 1`. L2 chính bằng `0,001`; thêm đối chứng không L2 tại learning rate `0,1`.
- Dữ liệu chuẩn hóa và WoE đều chạy đủ bốn thuật toán. So sánh ảnh hưởng chuẩn hóa dùng GD/Momentum trên cùng các cột one-hot, chỉ thay đổi việc z-score 14 cột số.
- Ngân sách mặc định: GD/Momentum 300 epoch, SGD 8 epoch, mini-batch 40 epoch. Hai lần kiểm chứng sát nghiệm thư viện có tối đa 5.000 epoch Momentum. CSV lưu `updates`, `samples_seen`, thời gian và trạng thái; không so sánh tốc độ chỉ bằng số epoch khi các thuật toán có số cập nhật khác nhau.
- Có thể đổi ngân sách bằng `--epochs`, `--sgd-epochs`, `--mini-batch-epochs`, và L2 bằng `--l2`. Tên thí nghiệm chứa cấu hình/ngân sách; chạy lại cùng tên sẽ cập nhật đầu ra của cấu hình đó, không ghi đè baseline.

**WoE cho B3:** `src/woe.py` chia tối đa 10 bin theo phân vị Train cho biến số, giữ riêng mã danh mục và làm trơn `0,5`. `WoE = log(tỷ lệ không vỡ nợ / tỷ lệ vỡ nợ)` theo từng bin; mã Val chưa thấy trên Train nhận 0. Cả ranh giới lẫn tỷ lệ nhãn chỉ học trên Train. Đây là biểu diễn B3 trên 23 biến hiện có, chưa phải bộ bin đơn điệu/thẻ điểm R1 hoặc đặc trưng tự tạo B6. Người 2 có thể tiếp tục phát triển và kiểm tra phần này.

**Đối chứng thư viện:** dùng scikit-learn đã khóa `1.8.0`, solver `lbfgs`, L2, bias không bị phạt. Quy đổi `C = 1 / (n_train * lambda) = 1/18 ≈ 0,055556` để cùng objective BCE trung bình. Công thức tham chiếu ở [tài liệu Logistic của scikit-learn](https://scikit-learn.org/1.8/modules/linear_model.html#logistic-regression). Thư viện chỉ dùng đối chứng, không thay phần tối ưu NumPy.

### Kết quả và diễn giải ngày 05/12/2026

Chọn cấu hình NumPy theo **log-loss Val thấp nhất** trong các lần chạy chuẩn hóa/WoE hữu hạn, có objective Train giảm. Không chọn theo Test và không tuyên bố đây là chất lượng tổng quát cuối cùng.

| Kết quả | Giá trị |
|---|---|
| Cấu hình được chọn | WoE, Momentum, learning rate 1, L2 0,001, 300 epoch |
| ROC-AUC Val | 0,778369 |
| Log-loss Val | 0,431099 |
| Brier Val | 0,134919 |
| Baseline Val để so sánh | AUC 0,5; log-loss 0,528381; Brier 0,172252 |
| Sai số gradient tương đối lớn nhất | Khoảng `3,21 × 10^-11`, thấp hơn yêu cầu `10^-6` |
| Chênh lệch lớn nhất của AUC/Gini/KS/log-loss/Brier với thư viện | Nhỏ hơn `2,33 × 10^-5`, thấp hơn yêu cầu `0,005` |

Ở learning rate 1, mức objective mục tiêu là nghiệm thư viện cộng `0,001`: trên dữ liệu chuẩn hóa, GD cần **177** cập nhật và Momentum cần **47**; trên WoE tương ứng **66** và **46**. Những cấu hình không đạt mục tiêu trong ngân sách được ghi `reached_target=False`, không gán số cập nhật giả. Learning rate nhỏ chưa đạt mục tiêu sau 300 cập nhật cho thấy hội tụ chậm trong ngân sách hiện tại.

Tại khởi tạo 0, trị riêng lớn nhất Hessian giảm từ khoảng `1,69 × 10^10` khi không chuẩn hóa xuống `1,58` khi chuẩn hóa; số điều kiện có L2 giảm từ khoảng `4,94 × 10^13` xuống `4,52 × 10^3`. Thang đo tiền tệ lớn làm độ cong rất chênh lệch, khiến các bước `0,001…1` quá lớn trên dữ liệu chưa chuẩn hóa. Các lần chạy đó có loss lớn/dao động, không được chọn làm mô hình cuối. Ma trận one-hot có phụ thuộc tuyến tính nên số điều kiện không L2 có thể không hữu hạn; bảng ghi trống cùng hạng số, không thay bằng giá trị hữu hạn giả. So sánh có L2 còn chịu ảnh hưởng của việc đổi thang đo hình phạt; các đối chứng không L2 giúp phân biệt yếu tố này.

Các đường học biểu diễn BCE Train/Val không cộng L2; cột `train_objective` cộng L2 dùng cho so sánh tối ưu. Log-loss trong bảng chỉ số dùng quy ước clipping của bộ đánh giá scikit-learn; với mô hình bão hòa/phân kỳ, nó có thể khác BCE tính trực tiếp từ logits. Chênh lệch rất nhỏ giữa hai cấu hình WoE tốt nhất trên Val không đủ để kết luận lợi thế có ý nghĩa thống kê.

### Đầu ra và kiểm chứng

| Tệp/thư mục | Nội dung |
|---|---|
| `results/tables/b3_experiments.csv` | 45 lần chạy NumPy, chỉ số Val, ngân sách và trạng thái |
| `results/tables/b3_gradient_checks.csv` | Sai phân hữu hạn toàn bộ 88/24 tham số, có và không L2 |
| `results/tables/b3_sklearn_comparison.csv` | Hai đối chứng cùng objective, sai lệch chỉ số và hội tụ thư viện |
| `results/tables/b3_momentum_updates.csv` | Số cập nhật GD/Momentum để đạt cùng mức objective |
| `results/tables/b3_curvature.csv` | Trị riêng, hạng số và số điều kiện Hessian tại khởi tạo |
| `results/tables/b3_woe_bins.csv` | Ranh giới/mã bin, số mẫu, WoE và IV trên Train |
| `results/figures/b3_*.png` | Đường học theo learning rate và theo thuật toán |
| `results/experiments/B3_*/` | Metadata, chỉ số, dự đoán, đường học NumPy và `parameters.npz` |
| `results/artifacts/b3_woe_encoder.joblib` | Encoder WoE fit trên Train để biến đổi dữ liệu tiếp theo |
| `results/b3_run_metadata.json` | Phiên bản, hash mã, cấu hình được chọn và giới hạn đánh giá |
| `results/b3_reproducibility_check.json` | 233 phép đối chiếu giữa các lần chạy trên cùng máy; bỏ thời gian khỏi so sánh đường học |
| `results/b3_ui_verification.json` | Kiểm tra ứng dụng đang chạy và đọc lại CSV/Excel của baseline + Logistic |

Tham số được lưu riêng cùng tên cột để tái tạo dự đoán. **31 kiểm thử đạt** (11 dữ liệu/chỉ số, 11 Logistic/WoE, 2 bộ đầu ra B3, 7 giao diện/báo cáo). Bộ kiểm thử đọc lại toàn bộ kết quả B3, kiểm tra 6.000 ID Val, đối chiếu chỉ số và dự đoán từ trọng số đã lưu. Đã kiểm chứng 233 phép so sánh khớp giữa các lần chạy trên cùng máy, gồm chỉ số, dự đoán, tham số và đường học bỏ cột thời gian. Kiểm tra kiểu bằng `ty` đạt cho các mô-đun B3, runner và giao diện. B3 có đầu ra kỹ thuật trên Train/Val; kiểm tra chéo thành viên, báo cáo học thuật và chạy trên máy khác vẫn cần thực hiện.

## 10. B4 — Perceptron và Pocket

Căn cứ: PDF trang 6–7 (B4.1–B4.4), trang 13 (Đề 2). Mã lõi ở `src/perceptron.py`, thực nghiệm ở `src/perceptron_experiments.py`. Chỉ đọc Train/Val và manifest; không đọc `test.csv`.

### Chạy và giao diện mô hình

```powershell
# Dùng dữ liệu, bộ chia và preprocessor đã có
.\.venv\Scripts\python.exe run_b4.py --seed 2033

# Chạy từ dữ liệu gốc, có cả đối chiếu Logistic
.\.venv\Scripts\python.exe run_all.py --seed 2033 --include-b3 --include-b4

# Kiểm thử thuật toán; kiểm thử toàn dự án dùng lệnh ở mục 2
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_perceptron.py -v
```

`run_b4.py --epochs 100` là ngân sách mặc định. Có thể chọn `--pocket-check update` để đánh giá Pocket sau từng cập nhật thay cho cuối epoch; chế độ này tốn nhiều thời gian hơn vì phải đếm lỗi trên toàn bộ Train mỗi lần cập nhật. Với pipeline chung, `--b4-epochs` điều chỉnh ngân sách B4. Chạy lại cùng cấu hình cập nhật đúng thư mục thí nghiệm đó; cấu hình/ngân sách khác có ID riêng. B3 và baseline được giữ nguyên.

```python
from src.perceptron import PLA, Pocket

y_pm = 2 * y_train - 1  # Chuyển 0/1 sang -1/+1 trước fit
model = Pocket(max_epochs=100, learning_rate=1.0, seed=2033,
               shuffle=True, pocket_check="epoch")
model.fit(X_train, y_pm, X_val=X_val, y_val=2 * y_val - 1)
decision = model.decision_function(X_val)
labels_pm = model.predict(X_val)  # -1/+1; điểm bằng 0 dự đoán +1
```

### Quy ước B4.1

- Nhãn `+1` là vỡ nợ, `-1` là không vỡ nợ. Mọi lần `fit` khởi tạo lại `w=0, b=0`.
- Với `g = x @ w + b`, cập nhật khi `y*g <= 0`: `w += eta*y*x`, `b += eta*y`. Bias là thành phần cuối của véc tơ mở rộng `(x, 1)`.
- PLA trả nghiệm cuối. Pocket trả nghiệm có ít lỗi `y*g <= 0` nhất trên **Train** trong các thời điểm được kiểm tra; nếu hòa giữ nghiệm xuất hiện trước. Quỹ đạo PLA tiếp tục từ trọng số hiện tại, không khởi động lại từ nghiệm Pocket.
- Mặc định dùng **Pocket kiểm tra cuối mỗi epoch**, không tuyên bố đã chọn nghiệm tốt nhất sau mọi cập nhật. Chế độ `pocket_check="update"` kiểm tra từng cập nhật và được kiểm thử riêng trên trường hợp nghiệm trung gian tốt hơn nghiệm cuối epoch.
- Dừng khi không còn lỗi margin trên Train hoặc hết ngân sách. `max_epochs` nghĩa là hết ngân sách, không phải đã hội tụ. Val chỉ ghi chỉ số/đường học, không chọn trọng số Pocket. Phép tính không hữu hạn phát sinh lỗi rõ ràng.
- `train_errors` đếm cả điểm nằm đúng biên cho hai lớp, theo đề. Khi xuất dự đoán 0/1 cho bộ đánh giá, dùng quy ước `decision >= 0`; vì vậy số lỗi margin có thể khác `FP+FN` tại biên 0.
- `train_loss`/`val_loss` là **perceptron loss trung bình** `mean(max(0, -y*g))`, không phải BCE. Loss này bằng 0 tại khởi tạo dù mọi margin bằng 0 và đều cần cập nhật. Dùng số lỗi margin để đánh giá hội tụ; không dùng loss bằng 0 làm điều kiện dừng.
- PLA/Pocket không cung cấp xác suất. ROC-AUC/Gini/KS dùng `decision`; ngưỡng chính thức là 0. Không tính log-loss/Brier và không biến điểm thành PD bằng sigmoid tùy ý.

### Ma trận thực nghiệm và kiểm chứng

| Yêu cầu | Cách triển khai |
|---|---|
| B4.2 — Khả tách | Giải LP khả thi `y_i*(x_i @ w+b) >= 1`, mọi trọng số/bias không bị chặn dấu. Nếu có hai hàng đặc trưng giống nhau nhưng trái nhãn, giải LP trên cặp đó để làm chứng cứ toàn Train không khả tách. Hết thời gian LP được ghi “chưa kết luận”. |
| B4.3 — Nhiều seed | Giữ split seed `2033`; seed huấn luyện `2033…2037` chỉ đổi hoán vị duyệt mẫu. Lưu riêng `training_seed`; bảng tổng hợp có trung bình ± độ lệch chuẩn mẫu (`ddof=1`). |
| Chuẩn hóa và thứ tự | Hai biểu diễn có cùng 87 cột, cùng one-hot; chỉ đổi z-score của 14 biến số. Mỗi biểu diễn chạy PLA/Pocket với 5 seed xáo trộn và một đối chứng thứ tự cố định. Không lặp 5 lần một thứ tự cố định để tạo độ lệch chuẩn giả. |
| Learning rate | Trên toàn Train, cùng khởi tạo 0, cùng thứ tự, chạy `eta=0,125; 1; 8` trong tối đa 10 epoch. So hash thứ tự cập nhật, trọng số/bias chia cho eta và dự đoán Val; dùng lũy thừa 2 để giảm nhiễu biểu diễn số tại margin 0. |
| B4.4 — So sánh | Bảng PLA/Pocket và Logistic trên cùng Val, cùng biểu diễn chuẩn hóa nếu có B3. Mỗi phương pháp chọn thứ tự bằng Val ở seed gốc; không chọn seed có kết quả may mắn nhất. Ngưỡng PLA/Pocket là 0, Logistic là 0,5; chi phí chỉ mô tả hai quyết định đó, chưa phải tối ưu R3. |
| Vùng quyết định | PCA hai chiều fit trên toàn Train chuẩn hóa, sau đó huấn luyện riêng PLA/Pocket trên toàn bộ tọa độ Train 2D. Hình chỉ lấy mẫu điểm để dễ đọc; không phải mặt cắt của mô hình 87 chiều. Chưa có vùng quyết định MLP. |

Với khởi tạo 0 và cùng thứ tự mẫu, bằng quy nạp ta có `w_eta = eta*w_1`, `b_eta = eta*b_1` với `eta > 0`: dấu của margin không đổi, nên quyết định cập nhật và dự đoán không đổi trong số học chính xác. Pocket dùng số lỗi cũng giữ cùng checkpoint. Điều này không áp dụng nguyên xi khi thay khởi tạo, thêm regularization hoặc để sai số dấu phẩy động thay đổi quyết định tại biên.

Perceptron loss không phạt mẫu phân loại đúng nằm sát biên; BCE của Logistic vẫn phạt dự đoán xác suất thiếu chắc chắn. Hai mô hình có biên tuyến tính nên không biểu diễn được XOR trong không gian đầu vào gốc. MLP có tầng ẩn phi tuyến có thể tạo biên phức tạp hơn, nhưng cần thực nghiệm MLP thực tế trước khi kết luận lợi thế trên dữ liệu này.

### Đầu ra và giới hạn nghiệm thu

| Tệp trong `results/` | Nội dung |
|---|---|
| `tables/b4_experiments.csv` | 24 thí nghiệm chính và 2 mô hình 2D; cấu hình, số lỗi Train, chỉ số Val, thời gian |
| `tables/b4_seed_summary.csv` | Trung bình và độ lệch chuẩn qua 5 seed, tách theo biểu diễn và thuật toán |
| `tables/b4_learning_rate_invariance.csv` | 12 dòng đối chiếu learning rate trên hai biểu diễn và hai thuật toán |
| `tables/b4_model_comparison.csv` | So sánh Val với Logistic khi có kết quả B3 hợp lệ |
| `b4_separability.json` | Trạng thái LP, công thức ràng buộc và ID cặp mâu thuẫn nếu có |
| `figures/b4_train_errors.png` | Số lỗi Train theo epoch cho PLA/Pocket, chuẩn hóa và chưa chuẩn hóa |
| `figures/b4_decision_regions.png` | Hai vùng quyết định của mô hình PLA/Pocket trên PCA(2) |
| `artifacts/b4_pca2.joblib` | Phép chiếu học trên Train để tái tạo dự đoán 2D |
| `experiments/B4_*/` | Metadata, dự đoán Val đúng thứ tự ID, chỉ số, đường học và trọng số |
| `b4_run_metadata.json` | Seed, phiên bản, hash mã, ngân sách, trạng thái kiểm chứng và giới hạn |

Các tên `B4_*` tự xuất hiện trong giao diện khi bộ đọc xác nhận đầu ra hợp lệ. Bảng truy vết được mở rộng trong `tables/artifact_trace.csv`. Kiểm thử đọc lại đối chiếu dự đoán với trọng số, số lỗi Train, chỉ số Val và xác nhận không đọc `test.csv`.

### Kết quả kiểm chứng ngày 10/12/2026

Đã chạy 26 thí nghiệm với ngân sách 100 epoch trong khoảng **373 giây** trên máy hiện tại. Cả 12 đối chiếu learning rate đều có cùng chuỗi cập nhật, cùng dự đoán Val và trọng số/bias sau chia eta khớp chính xác.

| Biểu diễn | Thuật toán | AUC Val trung bình ± độ lệch chuẩn, 5 seed |
|---|---|---|
| Chuẩn hóa | PLA | 0,682294 ± 0,034035 |
| Chuẩn hóa | Pocket cuối epoch | 0,739075 ± 0,029871 |
| Chưa chuẩn hóa | PLA | 0,609718 ± 0,020660 |
| Chưa chuẩn hóa | Pocket cuối epoch | 0,626495 ± 0,038887 |

Cấu hình được chọn ở seed gốc là Pocket chuẩn hóa, thứ tự xáo trộn: **AUC Val 0,761467**, giữ nghiệm epoch 67 với 3.448 lỗi Train; PLA cuối epoch 100 trên cùng quỹ đạo có 5.410 lỗi. Pocket tối ưu số lỗi Train nên không bảo đảm AUC Val cao nhất trong mọi seed. Logistic chuẩn hóa trong bảng đối chiếu có AUC Val **0,775658**; chưa có bằng chứng PLA/Pocket vượt Logistic về khả năng xếp hạng. Chi phí giữa các mô hình còn phụ thuộc các ngưỡng khác nhau đã ghi trong bảng.

Hai khách hàng Train ID **7267** và **10742** có cùng véc tơ đặc trưng đã tiền xử lý nhưng nhãn trái nhau. Hai ràng buộc margin tương ứng mâu thuẫn; LP trả trạng thái 2 (infeasible), chứng minh tập Train không khả tách trong biểu diễn này. Kết quả này giải thích vì sao PLA tiếp tục dao động; việc tăng epoch không thể tạo biên tuyến tính phân loại đúng toàn bộ Train.

Hai mô hình PCA(2) là minh họa phụ, có AUC Val thấp; không dùng chúng làm kết quả đại diện cho mô hình 87 chiều. Trong hình, đỏ biểu diễn lớp vỡ nợ, xanh biểu diễn không vỡ nợ; các điểm hiển thị lấy tối đa 500 mẫu mỗi lớp để dễ quan sát, không thể hiện tỷ lệ nhãn thực tế.

**57 kiểm thử toàn dự án đạt**, gồm 11 kiểm thử thuật toán/LP B4 và 2 kiểm thử đầu ra B4. Pipeline tích hợp `run_all.py --include-b4 --b4-epochs 1` cũng chạy thành công trong thư mục dữ liệu/đầu ra tạm riêng, tạo đủ 26 thí nghiệm; bằng chứng ở `results/b4_pipeline_check.json`. Đây là kiểm chứng tích hợp ngân sách nhỏ; thời gian 373 giây ở trên thuộc lần chạy B4 độc lập 100 epoch.

Đã huấn luyện lại mô hình Pocket chuẩn hóa được chọn trong 100 epoch: trọng số, bias và chuỗi cập nhật khớp chính xác; đường học khớp khi bỏ cột thời gian. Hash mã khớp metadata tại thời điểm kiểm chứng. `results/b4_reproducibility_check.json` ghi bằng chứng cho **một mô hình này trên cùng máy**, không đại diện cho việc chạy lại cả 26 thí nghiệm hoặc một máy khác. Metadata lịch sử giữ đường dẫn/hash của lần chạy đó; các lần chạy sau dùng tên mô-đun `logistic_experiments.py` và `perceptron_experiments.py`.

B4.4 còn thiếu so sánh và hình MLP; chưa đánh giá Test. Kiểm thử một epoch trên dữ liệu nhỏ không thay thế bài tính tay B7 trên đúng sáu khách hàng theo đề. Chưa có nghiệm thu chéo thành viên hoặc chạy lại trên máy khác. Các kết quả B4 là bằng chứng kỹ thuật để ghép báo cáo tiến độ, không thay cho bản báo cáo 2–3 trang.
