# Học máy nâng cao — Nhóm 07 — Đề 2

Dự báo vỡ nợ và chấm điểm tín dụng khách hàng thẻ trên bộ dữ liệu UCI Default of Credit Card Clients.

**Mã nhóm:** `G = 7`. **Hạt giống:** `SEED = 2026 + 7 = 2033`.

**Bài toán nghiệp vụ:** bộ phận quản trị rủi ro dùng xác suất vỡ nợ tháng tới để xếp hạng khách hàng và chọn trường hợp cần can thiệp. Theo đề, bỏ sót một khách hàng sẽ vỡ nợ tốn 5 đơn vị, can thiệp nhầm khách hàng tốt tốn 1 đơn vị; ví dụ 2 ca bỏ sót và 3 ca can thiệp nhầm có tổng chi phí 13. Chỉ số chính là ROC-AUC, kèm Gini; KS, log-loss, Brier và chi phí bổ sung thông tin về khả năng phân biệt, chất lượng xác suất và quyết định theo ngưỡng.

## 1. Trạng thái triển khai

Đã triển khai phần A ở giai đoạn chuẩn bị dữ liệu, EDA và hạ tầng đánh giá:

- Tải dữ liệu gốc và ghi nguồn, thời điểm tải, kích thước, SHA-256.
- Đọc đúng `.xls`, kiểm tra schema, ID, nhãn, giá trị thiếu và dữ liệu không hữu hạn.
- Chia phân tầng 60/20/20, lưu thứ tự mẫu và khóa danh tính bộ chia.
- Làm sạch theo quy tắc cố định; tiền xử lý chỉ fit trên Train.
- Từ điển dữ liệu, 5 hình EDA và bảng nhận xét định lượng trên Train.
- Bộ chỉ số, đường ngưỡng chi phí, bootstrap AUC, đánh giá theo nhóm và baseline xác suất hằng trên Val.
- Truy vết bảng/hình, phiên bản môi trường, hash mã nguồn, kiểm thử các hợp đồng dữ liệu/chỉ số.

`run_all.py` hiện chạy **toàn bộ phần A đã triển khai**, chưa phải toàn bộ báo cáo cuối. Logistic/PLA/MLP tự cài đặt, đặc trưng mới, PCA/LDA, WoE, tính tay và R1–R4 thuộc các bước tiếp theo. Baseline hiện tại chỉ dự đoán xác suất bằng tỷ lệ nhãn trên Train; không phải Logistic hay MLP.

Kế hoạch đầy đủ: [KE_HOACH_PHAT_TRIEN_VA_PHAN_CONG_DE2.md](KE_HOACH_PHAT_TRIEN_VA_PHAN_CONG_DE2.md).

## 2. Cài đặt và chạy

Môi trường đã kiểm chứng: **Windows, Python 3.14.3**, NumPy 2.4.6, pandas 3.0.3, SciPy 1.17.1, scikit-learn 1.8.0, Matplotlib 3.11.1, xlrd 2.0.2, joblib 1.5.3. Dùng cùng phiên bản Python để tái lập môi trường đã kiểm chứng; chưa xác nhận các phiên bản Python khác.

PowerShell tại thư mục dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe run_all.py --seed 2033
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

Baseline có **14 cột số + 73 cột one-hot = 87 cột**, kiểu float64. Đây là biểu diễn nền tảng, không thay cho 23 biến gốc trong B6. Người D dùng các CSV trước one-hot để tạo đặc trưng, WoE và PCA/LDA; khi cần mã gốc EDUCATION trước gộp, đọc workbook gốc và ghép ID theo manifest. EDA dùng mã gốc trên Train trước gộp để không che giấu vấn đề dữ liệu.

Ở bộ chia này, Val có 1 mẫu `PAY_4=8` và 1 mẫu `PAY_5=8` chưa xuất hiện trong Train. Pipeline ghi nhận chúng nhưng không học lại danh mục từ Val.

Kiểm chứng mã PAY: `train_pay_code_crosscheck.csv` ghi số mẫu, trung vị dư nợ/thanh toán, tỷ lệ dư nợ bằng 0/âm và thanh toán bằng 0 cho từng mã/tháng. Ví dụ Train có `PAY_0=-2` với tỷ lệ dư nợ bằng 0 khoảng 24,53%; `PAY_0=0` có trung vị dư nợ 49.740 TWD. Các thống kê này **chưa đủ xác nhận định nghĩa chính thức của -2/0**; tiếp tục giữ chúng riêng. Bảng đối chiếu dùng số tiền cùng tháng, chưa xác minh giả định tỷ lệ `PAY_AMT_k/BILL_AMT_(k+1)` dành cho phần D.

## 6. Sử dụng dữ liệu và chỉ số dùng chung

Ví dụ cho B/C, chạy từ thư mục gốc dự án:

```python
import numpy as np
from src.evaluate import binary_metrics

train = np.load('data/processed/train_baseline.npz', allow_pickle=False)
val = np.load('data/processed/val_baseline.npz', allow_pickle=False)
X_train, y_train = train['X'], train['y']
X_val, y_val = val['X'], val['y']
# model.fit(X_train, y_train)          # Mô hình tự cài đặt của B/C
# pd_val = model.predict_proba(X_val) # Quy ước: PD lớp 1, vector (n,)
# metrics = binary_metrics(y_val, pd_val, threshold=0.5)
```

Ví dụ cho D:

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

Số hình hiện tại dự kiến thuộc Chương 1, có thể cập nhật khi ghép báo cáo. Bảng truy vết phải được mở rộng cùng các phần B/C/D.

Một số kết quả EDA để nhóm kiểm chứng và tự diễn giải:

- Train có 22,12% vỡ nợ; đoán lớp đông nhất vẫn đạt accuracy 77,88%.
- Trung vị hạn mức: không vỡ nợ 150.000 TWD; vỡ nợ 90.000 TWD.
- `PAY_0=-1`: tỷ lệ vỡ nợ 16,43% (`n=3420`); `PAY_0=2`: 68,90% (`n=1624`).
- Tương quan `BILL_AMT1`–`BILL_AMT2` là 0,9507.
- Train có 196 mẫu EDUCATION thuộc 0/5/6 và 34 mẫu MARRIAGE=0.
- Baseline PD hằng lấy tỷ lệ Train cho **Val AUC = 0,5**, **Brier ≈ 0,172252**. Đây là mốc so sánh, chưa thể hiện chất lượng mô hình học máy.

## 8. Bàn giao và phần còn lại

- **B:** dùng split/ma trận chung để triển khai GD/Logistic và PLA; giữ nhãn đúng quy ước; chỉ đánh giá Val khi phát triển.
- **C:** dùng cùng ma trận để triển khai MLP; gradient check trên dữ liệu nhỏ; ghi mọi cấu hình.
- **D:** dùng CSV trước one-hot để tạo đặc trưng, PCA/LDA, IV/WoE; giữ thứ tự hàng và ID.
- **A tiếp theo:** tích hợp đầu ra B/C/D, mở rộng truy vết, ghép báo cáo tiến độ khi đã có GD/PLA, chạy đánh giá cuối sau khi khóa cấu hình, kiểm tra trên máy/Colab mới.

Chưa có kiểm chứng chạy trên máy khác/Colab mới; môi trường `.venv` hiện tại được tạo mới trên máy làm việc. Dự án ban đầu chưa có Git; cần tạo kho và giữ lịch sử commit theo từng thành viên khi nhóm bắt đầu cộng tác.

Theo mục 7 PDF, nhóm cần khai báo việc dùng công cụ AI trong Phụ lục C và tự hiểu/kiểm chứng các kết quả. README này là tài liệu kỹ thuật bàn giao, không thay cho phần phân tích học thuật và việc đọc tài liệu tham khảo của từng thành viên.
