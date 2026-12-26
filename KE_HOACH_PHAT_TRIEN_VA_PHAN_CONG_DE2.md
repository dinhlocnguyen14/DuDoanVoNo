# Kế hoạch phát triển và phân công — Đề 2: Dự báo vỡ nợ và chấm điểm tín dụng

> **Bổ sung 16/12/2026:** phần Người 1 so với `main@016c319` được triển khai và
> truy vết trong [docs/CREDIT_RISK_WORKFLOW.md](docs/CREDIT_RISK_WORKFLOW.md).
> Gồm tích hợp B4, Logistic B6.5/R4, scorecard R1, R3, B7.1 và runner/báo cáo Val.
> Trạng thái ngày 05/12 bên dưới là lịch sử; Test cuối, báo cáo học thuật và xác
> nhận kiểm tra chéo không được tự đánh dấu hoàn tất bởi thay đổi mã.

## 1. Phạm vi và tài liệu căn cứ

Kế hoạch này tổng hợp phần đối chiếu yêu cầu, phân công, quy trình phát triển và lịch bàn giao cho nhóm thực hiện Đề 2.

**Cập nhật thực trạng: 05/12/2026.** Đã có nền tảng dữ liệu, EDA, bộ đánh giá, giao diện và B3 Logistic NumPy + L2 với GD/SGD/mini-batch/Momentum trên dữ liệu chuẩn hóa/WoE. Đã chạy 45 thí nghiệm NumPy và 2 đối chứng scikit-learn trên Val. Chưa có PLA/MLP, bộ thực nghiệm đặc trưng B6 hay báo cáo học thuật hoàn chỉnh. “Đã triển khai” chỉ xác nhận mã và đầu ra hiện có; “đã nghiệm thu” còn cần kiểm tra chéo theo mục 4.3. Mục 8 ghi trạng thái B1–B10, mục 9 ghi tiến độ giao diện, mục 7 là thứ tự công việc tiếp theo.

- Roadmap: [ROADMAP_DE2_DU_BAO_VO_NO.md](ROADMAP_DE2_DU_BAO_VO_NO.md).
- Đề bài: [BCCD_HMNC_004295_DeBai_5De.pdf](BCCD_HMNC_004295_DeBai_5De.pdf).
- Các phần PDF được dùng để đối chiếu: yêu cầu chung trang 2–9; Đề 2 trang 13–15; cấu trúc báo cáo, hồ sơ và kiểm tra trước khi nộp trang 22–30.
- Phân công cập nhật ngày **05/12/2026**: **2 người** — Người 1 nhận toàn bộ phần A + B; Người 2 nhận toàn bộ phần C + D.
- `T0`: ngày giảng viên công bố đề, **chưa được cung cấp**; chưa quy đổi được hạn nộp và chưa đủ căn cứ kết luận đúng/chậm hạn.
- Mã nhóm đã xác nhận: `G = 7`; `SEED = 2026 + G = 2033`.

Roadmap đã bao phủ B1–B10. Kế hoạch này bổ sung tiêu chí nghiệm thu, thứ tự phụ thuộc và trách nhiệm bàn giao. Các tên tệp, giao diện và cách tổ chức công việc dưới đây là đề xuất triển khai; yêu cầu chấm điểm căn cứ vào PDF.

## 2. Những điểm cần sửa hoặc làm rõ trong roadmap

| Nội dung                 | Đối chiếu với PDF                                                                                                                                     | Cách đưa vào kế hoạch                                                                                                                               |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fit trên Train/Val       | Cụm “fit trên Train hoặc Val” dễ gây hiểu nhầm. B1.4 và phần Đề 2 quy định phép biến đổi, ranh giới bin và WoE học trên Train.                        | Fit chuẩn hóa, mã hóa, WoE, PCA, LDA trên Train; dùng Val chọn cấu hình, ngưỡng và early stopping. Nếu dùng CV, fit lại trong từng fold huấn luyện. |
| PCA — B6.3               | Cần phương sai tích lũy, lý do chọn `k`, sai số tái tạo, diễn giải ít nhất 2 thành phần qua loadings. Sai số `10^-6` áp dụng cho đối chiếu trị riêng. | Thêm đủ bảng/hình; làm PCA riêng trên nhóm `BILL_AMT1…6` và nhóm `PAY_AMT1…6`.                                                                      |
| Chọn đặc trưng — B6.4    | Yêu cầu chung là ít nhất 2 họ; bảng áp dụng Đề 2 còn liệt kê IV, SFS và L1.                                                                           | Để bao phủ cả hai phần, lên kế hoạch IV + SFS + L1; giới hạn quy mô SFS để bảo đảm thời gian chạy.                                                  |
| So sánh đặc trưng — B6.5 | Cần khoảng tin cậy hoặc độ lệch chuẩn, ngoài bảng điểm trung bình.                                                                                    | Mỗi cấu hình có kết quả Val và độ bất định; giữ cùng split, chỉ số và quy trình chọn cấu hình.                                                      |
| Tính tay — B7            | Cần đủ trọng số khởi tạo MLP, BCE không L2 cho bước GD, quy ước dấu véc tơ riêng PCA và xử lý LDA suy biến.                                           | Dùng checklist tại mục 5.6, đối chiếu trực tiếp trang 8–9 PDF.                                                                                      |
| Thẻ điểm — R1            | Cần WoE đơn điệu với biến thứ tự hoặc giải thích ngoại lệ; có bảng điểm thành phần.                                                                   | Kiểm tra tổng điểm thành phần khớp điểm từ Logistic; điểm tăng khi odds tốt/xấu tăng.                                                               |
| Sorting Smoothing — R2   | `n = 50` nghĩa là cửa sổ 101 mẫu, bỏ 50 mẫu ở mỗi đầu sau khi sắp xếp PD.                                                                             | Cố định cách tính trước đánh giá Test; hồi quy ở R2 phục vụ đánh giá, không dùng để sửa mô hình theo Test.                                          |
| Chi phí — R3             | Phải báo cáo chi phí Test cho cả hai ngưỡng; ngưỡng `1/6` có ý nghĩa khi PD được hiệu chỉnh tốt.                                                      | Chốt ngưỡng thực nghiệm trên Val; liên hệ chênh lệch chi phí với R2.                                                                                |
| Kết luận và hồ sơ        | Cần ghi rõ 4 câu hỏi nghiên cứu, kiểm tra chạy trên môi trường mới và giới hạn phụ lục.                                                               | Gắn từng câu hỏi với bảng kết quả; phụ lục tổng không quá 15 trang, Phụ lục A tối đa 4 trang theo khung báo cáo.                                    |

**Lưu ý về PLA:** không hội tụ sau số epoch hữu hạn là bằng chứng thực nghiệm; không gọi đó là chứng minh toán học dữ liệu không khả tách. Có thể dùng bài toán LP theo đề để đưa ra kết luận rõ hơn.

## 3. Phân công nhân sự

**Cập nhật phân công ngày 05/12/2026:** Gộp bốn vai trò cũ thành hai người: **Người 1 = A + B**, **Người 2 = C + D**. Việc gộp phân công không tự thay đổi trạng thái hoàn thành. B3 được triển khai bổ sung ngày 05/12/2026, có bằng chứng riêng tại mục 8.3.

### 3.1. Phân công nhóm 2 người

Điền tên thật cho Người 1 và Người 2 sau khi nhóm thống nhất. Mỗi người phụ trách cả mã, thực nghiệm, phân tích và phần báo cáo của hai vai trò được gộp. A–D chỉ còn dùng để truy vết phần việc cũ.

Nguyễn Đình Lộc đã được giao giao diện Streamlit, tích hợp kết quả và xuất báo cáo từ ngày 02/12/2026. Chưa xác định Nguyễn Đình Lộc là Người 1 hay Người 2; trách nhiệm giao diện được giữ theo phân công đã có, không tính thành người thứ ba.

| Người phụ trách | Phần việc gộp                                       | Phần chính                                                                               | Tệp dự kiến                                                                                                                                  | Trách nhiệm bàn giao                                                                                                                        |
| --------------- | --------------------------------------------------- | ---------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| **Người 1**     | **A + B** — Dữ liệu, tích hợp và mô hình tuyến tính | B1, B3, B4, khung đánh giá B9, khả năng tái lập B10, R3; Logistic và quy đổi điểm của R1 | `data/download_data.py`, `src/data_prep.py`, `src/evaluate.py`, `run_all.py`, `src/optim_linear.py`, `src/perceptron.py`, `src/scorecard.py` | Dữ liệu chuẩn, split chung, EDA, bộ chỉ số, Logistic, PLA/Pocket, thí nghiệm tối ưu, ngưỡng chi phí, thẻ điểm, tổng hợp kết quả và đóng gói |
| **Người 2**     | **C + D** — Mạng neural và đặc trưng                | B5, B6, R2; phân bin/WoE của R1; giải thích MLP và phối hợp R4                           | `src/mlp.py`, `src/pd_analysis.py`, `src/features.py`, `src/woe.py`                                                                          | MLP NumPy, gradient check, đối chứng thư viện, phân tích chất lượng PD, đặc trưng mới, Fisher/IV, PCA/LDA, chọn đặc trưng và dữ liệu WoE    |

### 3.2. Phân công các phần chung

| Phần             | Phân công                                                                                                                                          |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| B2 — Lý thuyết   | Mỗi người viết lý thuyết phần mình; Người 1 thống nhất ký hiệu và trích dẫn.                                                                       |
| B7 — Tính tay    | Người 1 chọn/kiểm tra 6 mẫu và làm GD/PLA; Người 2 làm MLP, PCA/LDA. Hai người kiểm tra chéo; kết quả đối chiếu tập hợp trong `src/hand_calc.py`.  |
| R4 — Công bằng   | Người 2 chuẩn bị bộ đầu vào có/không thuộc tính nhạy cảm và huấn luyện MLP; Người 1 huấn luyện mô hình tuyến tính, tổng hợp chỉ số theo giới tính. |
| B9 và kết luận   | Người 1 ghép bảng; mỗi người giải thích kết quả thuộc phần mình.                                                                                   |
| B10 và hồ sơ     | Người 1 kiểm tra cấu trúc; từng người cung cấp hướng dẫn chạy và truy vết kết quả của mình.                                                        |
| Slide và vấn đáp | Mỗi người trình bày phần phụ trách, đồng thời đọc và giải thích được các phần còn lại.                                                             |

Tỉ lệ đóng góp được ghi theo công việc thực tế, lịch sử commit và thống nhất của nhóm; tổng bằng 100%, có chữ ký khi nộp.

### 3.3. Tiến độ gộp và cách bàn giao

| Người phụ trách | Đã có theo cập nhật 05/12/2026                                                                                                           | Công việc còn lại                                                                                                                                   |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Người 1 (A + B) | Nền dữ liệu/EDA/split/đánh giá; B3 Logistic + L2, GD/SGD/mini-batch/Momentum, WoE Train, kiểm tra gradient, thực nghiệm và đối chứng Val | Kiểm tra chéo B3; PLA/Pocket, GD/PLA tính tay, thẻ điểm R1, R3, tích hợp MLP/đặc trưng, báo cáo tiến độ, đánh giá cuối và hồ sơ                     |
| Người 2 (C + D) | Dữ liệu và một số thống kê nền hỗ trợ; chưa có mô hình MLP hoặc bộ thực nghiệm đặc trưng                                                 | MLP và gradient check, Fisher/IV, ≥5 đặc trưng mới, PCA/LDA, chọn đặc trưng, phân bin/WoE, tính tay MLP/PCA/LDA, R2 và phần giải thích/công bằng R4 |

Người 1 bàn giao dữ liệu/split và bộ đánh giá cho Người 2; Người 2 trả lại phép biến đổi đặc trưng, WoE, mô hình MLP và kết quả để Người 1 tích hợp. Hai người kiểm tra chéo đầu ra của nhau. Mỗi người sắp xếp các phần việc của mình theo phụ thuộc; các nhánh song song trong kế hoạch là giữa hai người, không giả định còn bốn người thực hiện độc lập.

## 4. Quy ước kỹ thuật và cách phối hợp

### 4.1. Quy ước phải chốt trước khi lập trình

- Dùng `G` và `SEED = 2026 + G` thống nhất trong cấu hình.
- Nhãn chung là `0/1`; chỉ chuyển sang `-1/+1` trong PLA.
- Cột ID chỉ dùng truy vết khách hàng, không làm đặc trưng.
- Thống nhất tên và thứ tự cột, định dạng dữ liệu, cách lưu tham số tiền xử lý.
- Thống nhất định nghĩa loss, hệ số L2 và việc regularize bias để đối chiếu thư viện đúng.
- Giao diện mô hình gồm `fit`, `predict`; Logistic/MLP có `predict_proba`; PLA có `decision_function`.
- Mỗi kết quả lưu mã thí nghiệm, seed, bộ đặc trưng, cấu hình, chỉ số và thời gian chạy.
- Train dùng để học tham số và phép biến đổi; Val dùng chọn cấu hình/ngưỡng; Test chỉ dùng trong giai đoạn đánh giá cuối.
- Các phần lõi bắt buộc tự cài đặt bằng NumPy; không dùng autograd hay mô hình thư viện thay cho phần lõi. Thư viện mô hình dùng để đối chứng.

**Nhiều seed:** B4 yêu cầu ít nhất 5 seed, đồng thời đề quy định seed chung. Nhóm cần ghi rõ cách sinh seed phụ từ seed gốc, giữ nguyên split và dùng cùng danh sách seed cho các cấu hình so sánh. Đây là quy ước triển khai cần được thể hiện rõ trong báo cáo.

### 4.2. Cấu trúc dự án hiện có và phần dự kiến

```text
HMNC_BCCD_N<G>_De2/
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── requirements-ui.txt
├── requirements-ui-lock.txt
├── run_all.py
├── streamlit_app.py
├── .streamlit/
│   └── config.toml
├── data/
│   └── download_data.py
├── src/
│   ├── data_prep.py
│   ├── eda.py
│   ├── dashboard.py
│   ├── features.py            # Chưa triển khai
│   ├── woe.py                 # Chưa triển khai
│   ├── optim_linear.py        # Chưa triển khai
│   ├── perceptron.py          # Chưa triển khai
│   ├── mlp.py                 # Chưa triển khai
│   ├── scorecard.py           # Chưa triển khai
│   ├── pd_analysis.py         # Chưa triển khai
│   ├── evaluate.py
│   └── hand_calc.py           # Chưa triển khai
├── tests/
│   ├── test_data_and_metrics.py
│   └── test_dashboard.py
├── notebooks/                # Tùy chọn, chưa có
└── results/
    ├── figures/
    ├── tables/
    └── experiments/          # Chưa có; nơi nhận bàn giao mô hình mới
```

Không nộp kèm dữ liệu gốc dung lượng lớn. Có thể bổ sung thư mục cấu hình, mô hình đã lưu và log nếu cần; tài liệu phải ghi cách tái tạo kết quả.

### 4.3. Quy tắc bàn giao

Một đầu việc chỉ hoàn thành khi có đủ:

1. Mã chạy lại được với dữ liệu và giao diện chung.
2. Kết quả kiểm chứng phù hợp với thuật toán.
3. Bảng/hình, cấu hình và đường dẫn truy vết.
4. Phân tích ý nghĩa, hạn chế và phần lý thuyết liên quan.
5. Một thành viên khác đọc và kiểm tra kết quả.

Mỗi người commit phần việc của mình; thay đổi giao diện dùng chung phải báo cho các thành viên phụ thuộc trước khi tích hợp.

## 5. Quy trình phát triển từng bước

Các bước dưới đây là yêu cầu triển khai/nghiệm thu toàn dự án. Checklist chỉ đánh dấu những điều đã có bằng chứng; phần chưa đánh dấu không đồng nghĩa chưa có hạ tầng hỗ trợ. Trạng thái tổng hợp hiện tại ở mục 8.

### 5.1. Bước 1 — Chốt quy ước và giao diện chung

**Phụ trách:** cả nhóm; Người 1 tổng hợp.

**Công việc:**

- Điền tên thành viên, mã nhóm, ngày `T0` và các hạn nộp.
- Chốt các quy ước tại mục 4.
- Tạo cấu trúc dự án và môi trường dùng chung.
- Lập danh sách nhiệm vụ có người thực hiện, người kiểm tra và đầu ra.

**Bàn giao:** cấu trúc dự án, cấu hình chung, giao diện mô-đun và bảng phân công.

**Phụ thuộc:** chưa có; đây là điểm bắt đầu.

### 5.2. Bước 2 — Tạo dữ liệu chuẩn và khóa cách chia tập

**Phụ trách:** Người 1; Người 2 kiểm tra.

**Công việc:**

1. Tạo script tải dữ liệu; ghi ngày tải, kích thước, SHA-256.
2. Đọc đúng hai dòng tiêu đề của `.xls`; kiểm tra cột `PAY_0`.
3. Kiểm tra ID, nhãn, kiểu dữ liệu, mã bất thường và giá trị thiếu.
4. Chia phân tầng 60/20/20; lưu ID và thứ tự mẫu của từng tập.
5. Làm EDA phục vụ thiết kế trên Train; lập từ điển dữ liệu đầy đủ và ít nhất 4 hình có nhận xét định lượng.
6. Chốt xử lý `EDUCATION`, `MARRIAGE`, `PAY_x`; kiểm chứng cách hiểu mã bất thường bằng dữ liệu liên quan.
7. Tạo pipeline mã hóa/chuẩn hóa fit trên Train; biến định danh không đưa trực tiếp dưới dạng số nguyên vào mô hình tuyến tính.

**Nghiệm thu:**

- [x] Không trùng khách hàng giữa các tập; đã có kiểm thử bộ chia.
- [ ] Mọi thành viên dùng cùng split và thứ tự mẫu.
- [x] Có bảng kích thước và tỷ lệ nhãn từng tập.
- [x] Phép biến đổi hiện tại chỉ học trên Train.
- [x] Test chưa được dùng để phát triển mô hình theo pipeline và metadata hiện có.

Đã có manifest/khóa bộ chia để bàn giao; chưa có xác nhận sử dụng từ tất cả thành viên. Các mã PAY `-2/0` được giữ riêng và có bảng đối chiếu, chưa khẳng định được định nghĩa chính thức.

**Phối hợp:** sau khi bàn giao dữ liệu nền, Người 1 cài mô hình tuyến tính trên dữ liệu nhỏ tự tạo; Người 2 cài MLP và thiết kế công thức đặc trưng theo thứ tự ưu tiên.

### 5.3. Bước 3 — Xây các mô-đun lõi song song

**Phụ thuộc:** giao diện ở bước 1; dùng dữ liệu chung khi bước 2 hoàn thành.

| Nhánh      | Người   | Công việc                                                               | Điều kiện bàn giao                                                                                                                |
| ---------- | ------- | ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Tuyến tính | Người 1 | Logistic + L2; GD, SGD, mini-batch, Momentum; PLA và Pocket             | Gradient Logistic có sai số tương đối ≤ `10^-6` trên float64; đối chiếu thư viện; PLA đúng quy tắc `y*g <= 0`                     |
| MLP        | Người 2 | Forward theo batch, BP1–BP4, mini-batch, Momentum, ít nhất 2 activation | Gradient check toàn bộ tham số trên ít nhất 2 kiến trúc, có mạng ≥ 2 tầng ẩn; sai số ≤ `10^-6`; bảng sai số theo ma trận trọng số |
| Đặc trưng  | Người 2 | Fisher/IV, ≥ 5 đặc trưng mới, PCA/LDA, chọn đặc trưng, phân bin/WoE     | Công thức và tên cột rõ; không NaN/Inf; PCA đối chiếu trị riêng ≤ `10^-6`                                                         |
| Đánh giá   | Người 1 | ROC-AUC, Gini, KS, log-loss, Brier, chi phí; baseline; xuất bảng/hình   | Cùng đầu vào cho cùng kết quả; hàm đánh giá không tự huấn luyện/chọn mô hình                                                      |

**Đặc trưng mới đề xuất:**

- Tỷ lệ sử dụng hạn mức hiện tại.
- Tỷ lệ sử dụng hạn mức trung bình 6 tháng.
- Số tháng chậm trả.
- Mức chậm trả lớn nhất.
- Số tháng chậm trả liên tiếp gần nhất.
- Xu hướng dư nợ theo thời gian.
- Tỷ lệ thanh toán, sau khi kiểm chứng quan hệ tháng của `PAY_AMT_k` và `BILL_AMT_(k+1)`.

Các tỷ lệ phải ghi cách xử lý mẫu số bằng 0; xu hướng phải dùng đúng chiều thời gian. Mọi thống kê học từ nhiều mẫu chỉ được tính trên Train.

**Bàn giao:** mô-đun chạy độc lập, ví dụ sử dụng, kết quả kiểm chứng và phần lý thuyết tương ứng.

### 5.4. Bước 4 — Tích hợp phiên bản đầu và nộp tiến độ

**Phụ trách:** Người 1 tích hợp và sửa mô hình tuyến tính; Người 2 sửa MLP/đặc trưng; hai người kiểm tra chéo.

**Luồng tích hợp:**

```text
Dữ liệu → Tiền xử lý → Mô hình → Dự đoán Val → Chỉ số → Bảng/hình
```

**Ưu tiên hoàn thành:**

- EDA và bảng chia tập.
- Logistic GD ban đầu.
- PLA/Pocket ban đầu.
- MLP chạy được để phát hiện sớm lỗi tích hợp.
- Danh sách việc còn lại và phân công cập nhật.

**Nghiệm thu:** báo cáo tiến độ 2–3 trang trước `T0 + 3 tuần`, gồm EDA, cách chia dữ liệu, kết quả GD và Perceptron ban đầu, kế hoạch còn lại. Không chờ hoàn thiện mọi mô hình mới nộp.

### 5.5. Bước 5 — Chạy ma trận thực nghiệm trên Train/Val

**Phụ trách:** Người 1 thực nghiệm mô hình tuyến tính và tổng hợp; Người 2 thực nghiệm MLP/đặc trưng.

**Phụ thuộc:** mô-đun đã được kiểm chứng và tích hợp.

| Khối                         | Thực nghiệm bắt buộc                                                                                                                                                                                       |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| B3 — Tối ưu Gradient Descent | Ít nhất 4 learning rate theo thang log; có/không chuẩn hóa; GD/SGD/mini-batch/Momentum. GD và Momentum cùng khởi tạo, cùng learning rate; so theo số lần cập nhật và số lần cập nhật để đạt cùng mức loss. |
| B4                           | PLA/Pocket; ít nhất 5 seed; thứ tự duyệt; chuẩn hóa; bất biến theo learning rate khi khởi tạo 0; kiểm tra khả tách; vùng quyết định 2D cho Perceptron và MLP.                                              |
| B5                           | Ít nhất 3 kiến trúc; ít nhất 2 activation; khởi tạo 0/hằng so với Xavier/He; SGD so với Momentum; L2; early stopping; learning curve; đối chứng thư viện cùng kiến trúc và siêu tham số.                   |
| B6                           | Logistic và MLP trên 4 bộ: gốc, gốc + mới, PCA, sau chọn đặc trưng; learning curve và khoảng tin cậy/độ lệch chuẩn.                                                                                        |

**Các yêu cầu phân tích:**

- B3: giải thích hội tụ chậm, dao động/phân kỳ và ảnh hưởng chuẩn hóa qua độ cong/số điều kiện. Đối chiếu chỉ số Val với thư viện: chênh ≤ `0,005` hoặc giải thích nguyên nhân theo PDF.
- B4: báo cáo trung bình ± độ lệch chuẩn; giải thích khác biệt hàm mất mát và giới hạn biên tuyến tính.
- B5: giải thích đối xứng khi khởi tạo hằng, bão hòa/gradient biến mất, thiếu khớp/quá khớp và khác biệt với thư viện.
- B6: có xếp hạng Fisher/IV, nhận xét ít nhất 3 đặc trưng mạnh/yếu; bảng công thức–ý nghĩa–Fisher/IV cho đặc trưng mới; PCA có loadings, phương sai, sai số tái tạo; liệt kê đặc trưng được giữ lại.

Với B6.5, giữ cùng split và quy trình đánh giá; công bố cấu hình cố định hay được chọn lại theo cùng ngân sách tìm kiếm. Nhận xét hiện tượng Hughes dựa trên kết quả thực tế, không mặc định thêm đặc trưng luôn gây quá khớp.

**Nghiệm thu:** mỗi thí nghiệm có cấu hình tái lập, bảng/hình và nhận xét. Theo dõi tổng thời gian để bảo đảm giới hạn chạy lại 60 phút.

### 5.6. Bước 6 — Hoàn thành tính tay và chuẩn bị R1–R4

**Thời điểm:** làm song song với bước 5, sau khi có dữ liệu và mô-đun ổn định.

#### A. Tính tay — B7

- Người 1 chọn 6 mẫu đúng đoạn mã trang 8 PDF: 3 mẫu dương, 3 mẫu âm; dùng `np.random.default_rng(SEED)`; thứ tự xen kẽ `+, -, +, -, +, -`. Lưu ID và thứ tự mẫu.
- Người 2 chọn 2 đặc trưng có Fisher lớn nhất, chuẩn hóa z-score theo Train.
- Người 1 làm GD/PLA; Người 2 làm MLP và PCA/LDA.
- Làm tròn theo yêu cầu 4 chữ số thập phân; đối chiếu với mã, sai khác không quá `10^-4`.

| Phần            | Quy ước phải giữ                                                                                                                                                                                                                                                                           |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| B7.1 — Logistic | 6 mẫu; 2 trọng số và bias khởi tạo 0; learning rate `0,1`; loss là trung bình BCE không chính quy hóa. Tính dự đoán, loss, gradient, tham số mới và loss sau cập nhật.                                                                                                                     |
| B7.1 — PLA      | 1 epoch đúng thứ tự mẫu; trọng số mở rộng khởi tạo 0; ghi từng bước `g`, `y*g`, quyết định cập nhật và trọng số sau bước.                                                                                                                                                                  |
| B7.2 — MLP      | Mạng 2–2–1, sigmoid cả tầng ẩn và đầu ra, BCE; dùng mẫu đầu tiên. `W1` có hai hàng `(0,2; -0,3)` và `(0,4; 0,1)`; `b1 = (0; 0)`; `w2 = (0,5; -0,6)`; `b2 = 0`; learning rate `0,5`. Tính forward, backward, tham số mới và loss mới; kiểm chứng ít nhất một đạo hàm bằng sai phân hữu hạn. |
| B7.3 — PCA      | Trên ma trận 6×2; tính trung bình, hiệp phương sai chia `n-1`, trị riêng, véc tơ riêng đơn vị, phương sai giải thích và tọa độ chiếu mẫu đầu. Chọn dấu để thành phần có trị tuyệt đối lớn nhất của véc tơ riêng là dương.                                                                  |
| B7.3 — LDA      | Tính trung bình hai lớp, `SW`, hướng `w` tỉ lệ với `SW^-1(m+ - m-)`, chuẩn hóa độ dài 1, chiếu 6 mẫu. Nếu `SW` suy biến, cộng `10^-3 * I` và nêu rõ.                                                                                                                                       |

#### B. Chuẩn bị R1–R4

| Yêu cầu                   | Người                                               | Công việc trước khi mở Test                                                                                                                    |
| ------------------------- | --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| R1 — Thẻ điểm             | Người 2 phân bin/WoE; Người 1 làm Logistic/thẻ điểm | Phân nhóm ≥ 8 biến, gồm biến tự tạo; bin/WoE học trên Train; giải thích tính đơn điệu/ngoại lệ; Logistic WoE tự cài đặt; bảng điểm thành phần. |
| R2 — Chất lượng PD        | Người 2 chủ trì; Người 1 hỗ trợ đánh giá            | Script sắp xếp PD, smoothing 101 mẫu, hồi quy, scatter plot, reliability diagram và Brier; kiểm tra luồng trên Val.                            |
| R3 — Chi phí              | Người 1                                             | Chọn ngưỡng Val tối thiểu hóa `5 * FN + FP`; chuẩn bị so sánh với `1/6` và đường chiến lược.                                                   |
| R4 — Giải thích/công bằng | Cả hai người theo mục 3.2                           | Huấn luyện trước các biến thể có/không `SEX`, `MARRIAGE`, `AGE`; chuẩn bị giải thích từ điểm thành phần và MLP; bảng theo giới tính.           |

**R1 — Quy đổi điểm:**

```text
odds tốt/xấu = (1 - PD) / PD
Factor = 20 / ln(2) ≈ 28,854
Offset = 600 - Factor * ln(50) ≈ 487,12
Score = Offset + Factor * ln(odds tốt/xấu)
```

Tổng điểm thành phần phải khớp điểm từ mô hình. Kiểm tra cách phân bổ intercept và dấu của đóng góp.

**R2 — Quy tắc đánh giá:** sắp xếp PD tăng dần; lấy trung bình nhãn của mẫu ở vị trí `i-50` đến `i+50`; bỏ 50 mẫu ở mỗi đầu. Hồi quy PD thực ước lượng theo PD dự báo và báo cáo `R²`, hệ số chặn `A`, hệ số góc `B`. So sánh với kết luận bài báo [5], không đặt kết quả tham chiếu làm mục tiêu bắt buộc phải đạt.

**R4 — Bỏ thuộc tính nhạy cảm:** bỏ cả biến dẫn xuất trực tiếp từ các thuộc tính đó; vẫn giữ thông tin giới tính riêng để tính chỉ số theo nhóm. Xác định trước mô hình/quy tắc dùng để chọn 5 khách hàng rủi ro cao và dùng cùng các khách hàng khi đối chiếu giải thích.

**Nghiệm thu:** mã phân tích sẵn sàng; cấu hình, ngưỡng và quy tắc chọn khách hàng minh họa xác định trước đánh giá cuối.

### 5.7. Bước 7 — Chốt mô hình và đánh giá Test

**Phụ trách:** Người 1 điều phối; cả hai kiểm tra trước khi chạy.

**Phụ thuộc:** hoàn thành thực nghiệm Val, tính đúng thuật toán và các script R1–R4.

Trước khi chạy, chốt danh sách mô hình, phép biến đổi, đặc trưng, siêu tham số, ngưỡng và phương pháp đánh giá. Sau đó thực hiện một đợt đánh giá cuối để tạo:

- [ ] Bảng tổng hợp mọi mô hình và baseline: lớp đông nhất hoặc ngẫu nhiên, cùng mô hình tuyến tính trên biến gốc.
- [ ] Khoảng tin cậy 95% cho ROC-AUC bằng bootstrap ít nhất 1.000 lần theo phương án đã chọn trong roadmap.
- [ ] R1: chấm điểm minh họa 3 khách hàng Test, có điểm thành phần.
- [ ] R2: kết quả Logistic và MLP gồm `R²`, `A`, `B`, scatter plot, reliability diagram, Brier.
- [ ] R3: chi phí Test với cả ngưỡng `1/6` và ngưỡng chọn trên Val; đường chiến lược và giải thích liên hệ R2.
- [ ] R4: 5 khách hàng rủi ro cao, 3 lý do chính từ thẻ điểm và đối chiếu giải thích MLP; AUC, tỷ lệ gắn cờ, tỷ lệ bỏ sót theo giới tính cho biến thể có/không thuộc tính nhạy cảm.
- [ ] Phân tích ít nhất 10 dự đoán sai, phân nhóm nguyên nhân.

**Cách tổ chức “Test dùng một lần”:** một giai đoạn đánh giá cuối sau khi khóa lựa chọn. Các bảng, biểu đồ và bootstrap dùng chung dự đoán đã lưu; không quay lại chọn mô hình, đặc trưng hay ngưỡng theo kết quả Test. Việc chạy lại để kiểm tra tái lập giữ nguyên cấu hình đã khóa.

PLA không trực tiếp cung cấp PD: dùng điểm quyết định cho chỉ số xếp hạng; không coi điểm đó là xác suất để tính Brier/log-loss khi chưa có quy trình hiệu chỉnh phù hợp. Ghi rõ chỉ số không áp dụng nếu cần.

### 5.8. Bước 8 — Hoàn thiện báo cáo, tái lập và bảo vệ

**Phụ trách:** mỗi người hoàn thiện phần mình; Người 1 ghép và kiểm tra hồ sơ.

**Viết báo cáo song song với thực nghiệm**, theo khung trang 22–23 PDF; không đợi đến bước này mới bắt đầu viết.

Kết luận phải trả lời bằng số liệu của nhóm:

1. Đặc trưng nghiệp vụ cải thiện Logistic bao nhiêu so với biến gốc? Khi có các đặc trưng đó, MLP còn lợi thế không?
2. Mô hình nào cho PD đáng tin hơn theo R2? Kết luận có giống bài báo [5] không?
3. Thành phần chính thứ nhất của 6 tháng dư nợ giữ bao nhiêu phương sai và mang ý nghĩa gì?
4. Bỏ thuộc tính nhạy cảm làm hiệu năng và tỷ lệ gắn cờ giữa các nhóm thay đổi thế nào?

**Nghiệm thu hồ sơ:**

- [ ] Chạy lại toàn bộ bằng một lệnh, ví dụ `python run_all.py --seed <SEED>`.
- [ ] Chạy thử trên máy khác hoặc phiên Colab mới theo đúng README; thời gian không quá 60 phút, không tính tải dữ liệu.
- [ ] Số liệu trong báo cáo khớp kết quả chạy lại; mỗi bảng/hình có truy vết tới tệp, hàm và cấu hình sinh ra.
- [ ] Báo cáo có cả `.docx` và `.pdf`, tên `HMNC_BCCD_N<G>_De2`.
- [ ] Phần thân 25–35 trang; tổng phụ lục không quá 15 trang; Phụ lục A tối đa 4 trang theo khung báo cáo.
- [ ] Định dạng A4, Times New Roman 13, giãn dòng 1,3; lề trên/dưới/phải 2 cm, trái 3 cm; số trang giữa chân trang.
- [ ] Hình, bảng, công thức đánh số theo chương; đồ thị có tên trục/đơn vị; có trích dẫn và nhận xét trong văn bản.
- [ ] Tài liệu tham khảo có [1], [2], [3], bài báo [5] và bộ dữ liệu [6]; trích dẫn chương/mục/trang phù hợp.
- [ ] Phụ lục A: tính tay; B: phân công, đóng góp và chữ ký; C: khai báo AI; D: hướng dẫn chạy và bảng truy vết.
- [ ] README ghi môi trường, phiên bản thư viện, nguồn dữ liệu, ngày tải, kích thước hoặc SHA-256, lệnh chạy và thời gian ước tính.
- [ ] Có `requirements.txt`, script tải dữ liệu và lịch sử commit thể hiện phần việc từng người.
- [ ] Slide tối đa 15 trang; tập trình bày tối đa 12 phút; mọi người có phần trình bày.
- [ ] Mọi thành viên giải thích được phần mình, các mô-đun còn lại và các con số trong báo cáo; chuẩn bị ít nhất 3 câu hỏi cá nhân/người theo yêu cầu bảo vệ.

## 6. Lịch triển khai và các điểm bàn giao

Đây là lịch mục tiêu tương đối theo `T0`, chưa phải lịch đã hoàn thành. Hiện đã có nền dữ liệu/split của tuần 1, EDA và Logistic B3 của tuần 2; chưa có bằng chứng đăng ký nhóm và chưa có PLA. Mốc báo cáo tiến độ tuần 3 còn thiếu kết quả Perceptron và bản báo cáo 2–3 trang. Giao diện hoàn thành sớm một số chức năng không thay cho các đầu ra học thuật này.

| Thời gian     | Kết quả phải đạt                                                                         | Người điều phối                                                                                |
| ------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Tuần 1        | Đăng ký nhóm trước `T0 + 1 tuần`; chốt giao diện; dữ liệu và split chung                 | Người 1 chuẩn bị; Người 2 kiểm tra và cùng xác nhận                                            |
| Tuần 2        | EDA; Logistic/PLA ban đầu; MLP và đặc trưng phát triển song song                         | Người 1: EDA, Logistic/PLA; Người 2: MLP và đặc trưng                                          |
| Tuần 3        | Nộp tiến độ trước `T0 + 3 tuần`; tích hợp phiên bản đầu; hoàn thành kiểm tra thuật toán  | Người 1 tích hợp và viết tiến độ; hai người kiểm tra chéo                                      |
| Tuần 4        | Ma trận thực nghiệm Train/Val; tính tay; WoE/thẻ điểm; chuẩn bị R2–R4                    | Người 1: tuyến tính, thẻ điểm, R3 và tổng hợp; Người 2: MLP, đặc trưng, WoE và R2; cùng làm R4 |
| Tuần 5        | Hoàn thành so sánh; khóa cấu hình; đánh giá Test; viết kết luận                          | Cả hai người; Người 1 điều phối                                                                |
| Tuần 6        | Kiểm tra tái lập trên môi trường mới; hoàn thiện hồ sơ trước `T0 + 6 tuần`; luyện bảo vệ | Cả nhóm                                                                                        |
| Theo lịch thi | Trình bày và vấn đáp; mọi thành viên có mặt                                              | Cả nhóm                                                                                        |

### Luồng phụ thuộc chính

```text
Quy ước chung
    ↓
Dữ liệu và split chung
    ↓
Hai nhánh công việc:
    Người 1 (A + B): bộ đánh giá, EDA → Logistic và PLA/Pocket
    Người 2 (C + D): MLP; đặc trưng, PCA/LDA, WoE theo ưu tiên
    Người 2 bàn giao đặc trưng/WoE và MLP cho Người 1
    ↓
Tích hợp → Thực nghiệm Train/Val
    ↔ Tính tay và chuẩn bị R1–R4
    ↓
Khóa cấu hình và ngưỡng
    ↓
Đánh giá Test và phân tích cuối
    ↓
Kiểm tra tái lập → Hồ sơ cuối → Bảo vệ
```

## 7. Công việc tiếp theo theo mức ưu tiên

| Ưu tiên                   | Phụ trách dự kiến                                              | Công việc tiếp theo                                                                                        | Đầu ra cần bàn giao                                                                                           |
| ------------------------- | -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| 1                         | Cả hai người, Người 1 tổng hợp                                 | Xác nhận tên Người 1/Người 2, Nguyễn Đình Lộc thuộc người nào, ngày T0 và hạn nộp; hai người kiểm tra chéo | Bảng trách nhiệm và lịch có ngày cụ thể                                                                       |
| 1                         | Người 1                                                        | Tiếp tục B4 PLA/Pocket; kiểm tra chéo kết quả Logistic B3 đã có                                            | Mã PLA/Pocket, kiểm chứng thuật toán, dự đoán/chỉ số Val và so sánh Logistic; cấu hình đúng hợp đồng mục 10.5 |
| 2                         | Người 1 phối hợp với người phụ trách giao diện Nguyễn Đình Lộc | Logistic đã tích hợp; bổ sung PLA khi có và kiểm tra báo cáo trên máy khác                                 | Bảng kết quả Val tái tạo được, không chỉ là màn hình chờ mô hình                                              |
| 2                         | Người 1 chủ trì; Người 2 bổ sung tiến độ MLP/đặc trưng         | Viết báo cáo tiến độ 2–3 trang                                                                             | EDA, split, kết quả GD/Perceptron ban đầu, việc còn lại; nộp trước T0 + 3 tuần sau khi xác định T0            |
| Nhánh Người 2 — ưu tiên 1 | Người 2                                                        | Cài MLP, gradient check trên 2 kiến trúc; chạy bản đầu trên Train/Val                                      | Mã, bảng sai số gradient, cấu hình, dự đoán và learning curve                                                 |
| Nhánh Người 2 — ưu tiên 2 | Người 2                                                        | Fisher/IV, công thức ≥5 đặc trưng mới, PCA/LDA và thiết kế WoE                                             | Phép biến đổi fit trên Train, tên/thứ tự cột, kết quả đối chiếu và diễn giải                                  |
| Theo lịch giao diện       | Nguyễn Đình Lộc; người còn lại kiểm tra chéo                   | Kiểm tra trực quan, xuất báo cáo và chạy thử máy khác                                                      | Biên bản lỗi/khắc phục, đối chiếu CSV/Excel/PNG; ghi rõ giới hạn baseline                                     |

Mục tiêu gần nhất là đủ điều kiện báo cáo tiến độ. Sau đó mở rộng đầy đủ thực nghiệm B3–B6, tính tay và R1–R4 theo mục 5. Ưu tiên phần bắt buộc; chỉ mở rộng giao diện hoặc thuật toán khuyến khích khi không ảnh hưởng việc bàn giao mô hình. Chưa mở Test để phát triển/chọn cấu hình.

## 8. Thực trạng dự án — nền dữ liệu 02/12, bổ sung B3 ngày 05/12/2026

### 8.1. Dữ liệu, đánh giá và bằng chứng nền tại 02/12/2026

- Người dùng xác nhận mã nhóm `G = 7`, nên `SEED = 2033`.
- Đã có script tải UCI, kiểm tra SHA-256, đọc/làm sạch và chia phân tầng 18.000/6.000/6.000 mẫu; lưu ID và thứ tự cố định.
- Đã có pipeline chỉ fit trên Train, ma trận baseline Train/Val 87 cột và bộ chỉ số dùng chung.
- Đã xuất 5 hình EDA trên Train, từ điển dữ liệu, bảng kiểm tra mã bất thường, nhận xét định lượng và truy vết đầu ra.
- Đã có baseline xác suất hằng trên Val; chưa triển khai Logistic/PLA của Người 1 và MLP/đặc trưng của Người 2, chưa dùng Test để đánh giá.
- Hướng dẫn chạy và bàn giao: [README.md](README.md).
- Người 1 tiếp tục phần tích hợp khi có mô hình tuyến tính của mình và đầu ra MLP/đặc trưng từ Người 2: tích hợp mô hình, báo cáo tiến độ có kết quả GD/PLA, đánh giá cuối, hồ sơ đầy đủ và xác nhận chạy trên máy khác/Colab mới.

- Lần chạy nền được ghi nhận tại **02/12/2026, 22:20:29 giờ Việt Nam**, giai đoạn `person_a_data_eda_baseline`. Tệp `results/run_metadata.json` hiện đã cập nhật lần chạy tích hợp B3 ngày 05/12, giai đoạn `data_eda_logistic`; chưa phải toàn bộ thực nghiệm cuối.
- Baseline Val hiện tại: **AUC = 0,5**, Brier ≈ **0,172252**, chi phí **6.635** tại ngưỡng **0,5**. Đây là xác suất hằng theo tỷ lệ Train, không phải kết quả Logistic/MLP.
- Lần kiểm chứng đã thực hiện: **17 kiểm thử đạt** (11 dữ liệu/chỉ số, 6 giao diện/báo cáo); HTTP 200 và health check OK. Chưa kiểm tra trực quan trên trình duyệt hoặc máy khác.
- `results/reproducibility_check.json` lưu bằng chứng 26 tệp giống hệt từng byte cho lần kiểm tra phần A trên cùng máy; không đại diện cho toàn bộ ứng dụng hoặc thực nghiệm chưa triển khai.
- Git đã có commit khởi tạo `f624379` và commit dashboard `0b8b5ff`. Chưa có đủ lịch sử để xác nhận đóng góp thực tế của hai người theo phân công mới.

### 8.2. Đối chiếu roadmap B1–B10 — cập nhật 05/12/2026

| Khối                         | Trạng thái được ghi nhận                                                                                         | Phần còn lại để hoàn thành                                                                                              |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| B1                           | Cơ bản có đủ đầu ra kỹ thuật dữ liệu/EDA/split                                                                   | Đưa phân tích vào báo cáo học thuật; kiểm tra chéo, nêu giới hạn diễn giải mã PAY                                       |
| B2                           | Chưa thấy bản bàn giao lý thuyết                                                                                 | Thống nhất ký hiệu, suy dẫn công thức và trích dẫn theo chương/trang                                                    |
| B3 — Tối ưu Gradient Descent | Đã triển khai Logistic + L2, bốn thuật toán, chuẩn hóa/WoE, bốn learning rate; gradient và đối chứng đạt yêu cầu | Kiểm tra chéo thành viên, hoàn thiện diễn giải học thuật và kiểm chứng trên máy khác; xem mục 8.3                       |
| B4                           | Chưa triển khai mô hình                                                                                          | PLA/Pocket, kiểm tra khả tách và thực nghiệm bắt buộc                                                                   |
| B5                           | Chưa triển khai mô hình                                                                                          | MLP NumPy, gradient check, cấu hình/khởi tạo/tối ưu và đối chứng                                                        |
| B6                           | Có dữ liệu, thống kê hỗ trợ và WoE nền phục vụ B3; chưa phải bộ thực nghiệm B6                                   | Fisher/IV, ≥5 đặc trưng mới, PCA/LDA, chọn đặc trưng và so sánh 4 bộ                                                    |
| B7                           | Chưa triển khai                                                                                                  | Chọn đúng 6 mẫu, tính tay và đối chiếu mã                                                                               |
| B8 / R1–R4                   | Có hàm chi phí, chọn ngưỡng và đánh giá nhóm                                                                     | WoE/thẻ điểm, Sorting Smoothing, chính sách chi phí trên mô hình thật, giải thích/công bằng; Test sau khi khóa cấu hình |
| B9                           | Có bộ chỉ số, bootstrap, baseline và kết quả Logistic Val                                                        | Đánh giá cuối, CI, phân tích ≥10 lỗi và trả lời 4 câu hỏi nghiên cứu                                                    |
| B10                          | Có README, khóa thư viện, kiểm thử, Git và runner B3                                                             | Runner toàn bộ thực nghiệm, báo cáo DOCX/PDF, phụ lục, slide, kiểm tra môi trường mới và lịch sử đóng góp               |

Không quy đổi số màn hình hoặc số tệp thành phần trăm hoàn thành học thuật. B3 đã có kết quả; nút thắt gần nhất của Người 1 là PLA/Pocket và báo cáo 2–3 trang. Chưa đủ điều kiện nghiệm thu mốc báo cáo tiến độ.

### 8.3. B3 — Tối ưu Gradient Descent – Chương 1 (1,25 điểm)

**Phụ trách:** Người 1. **Triển khai:** 05/12/2026. Tên khối theo [đề bài, trang 6](BCCD_HMNC_004295_DeBai_5De.pdf#page=6); áp dụng cho Đề 2 theo trang 13 là hồi quy logistic trên đặc trưng đã chuẩn hóa và đặc trưng WoE.

- Mã: `src/optim_linear.py` (Logistic NumPy), `src/woe.py` (WoE học trên Train), `src/logistic_experiments.py` và `run_logistic.py` (thực nghiệm). `run_all.py --include-b3` chạy tích hợp.
- Đã chạy 45 thí nghiệm NumPy và 2 đối chứng: chuẩn hóa/WoE với GD, SGD, mini-batch, Momentum; bốn learning rate `0,001; 0,01; 0,1; 1`; so sánh không chuẩn hóa và đối chứng không L2.
- Bốn kiểm tra gradient trên float64 có sai số tương đối tối đa khoảng `3,21 × 10^-11`. Đối chứng scikit-learn cùng objective, `C=1/(18000×0,001)`, chênh AUC/Gini/KS/log-loss/Brier đều dưới `0,005`.
- Cấu hình chọn theo log-loss Val: WoE + Momentum, learning rate 1, L2 0,001, 300 epoch; **AUC 0,778369**, **log-loss 0,431099**, **Brier 0,134919**. Đây là kết quả phát triển/chọn cấu hình trên Val, chưa phải Test.
- GD/Momentum cùng khởi tạo và learning rate 1: trên dữ liệu chuẩn hóa đạt objective tham chiếu + 0,001 sau 177/47 cập nhật; trên WoE sau 66/46 cập nhật. Có bảng Hessian/số điều kiện và hình đường học.
- Kết quả tại `results/experiments/B3_*/`, bảng `results/tables/b3_*.csv`, hình `results/figures/b3_*.png`; `results/b3_run_metadata.json` ghi cấu hình và hash mã. Chi tiết cách chạy, quy ước và phân tích trong README mục 9.
- Tái lập trên cùng máy: 233 phép đối chiếu kết quả khớp giữa các lần chạy; hash mã ở lần chạy cuối khớp mã hiện tại. Có kiểm tra đọc lại trọng số/dự đoán, CSV/Excel và giao diện đang chạy với 48 thí nghiệm gồm baseline. Bằng chứng trong `results/b3_reproducibility_check.json` và `results/b3_ui_verification.json`.
- Bộ kiểm thử hiện tại: **31 kiểm thử đạt** (11 dữ liệu/chỉ số, 11 Logistic/WoE, 2 bộ đầu ra B3, 7 giao diện/báo cáo); kiểm tra kiểu bằng `ty` đạt cho mã B3, runner và giao diện.
- WoE hiện phục vụ B3 trên 23 biến có sẵn; chưa thay thế thiết kế bin đơn điệu, đặc trưng tự tạo và thẻ điểm R1/B6 của Người 2. Các hàm chọn ngưỡng sẵn có chưa đồng nghĩa R3 hoàn tất.
- Còn kiểm tra chéo của thành viên, bản báo cáo học thuật và chạy trên máy khác. B4/B7 và các mốc tiếp theo vẫn giữ nguyên trách nhiệm của Người 1.

## 9. Giao diện mô hình — Nguyễn Đình Lộc

### Công nghệ đã thống nhất

| Thành phần        | Công nghệ                                                                                                                                        |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Giao diện         | Streamlit                                                                                                                                        |
| Xử lý dữ liệu     | pandas, NumPy                                                                                                                                    |
| Mô hình           | scikit-learn hoặc mô hình tự cài đặt; các phần lõi bắt buộc của bài dùng mô hình NumPy tự cài đặt, scikit-learn dùng cho tiền xử lý và đối chứng |
| Biểu đồ tương tác | Plotly (chốt cho mốc 07/12; dùng một thư viện biểu đồ tương tác)                                                                                 |
| Xuất báo cáo      | CSV, Excel; Matplotlib tạo hình tĩnh cho báo cáo                                                                                                 |

### Phạm vi bàn giao

- Màn hình tổng quan dữ liệu, phân bố nhãn và các kết quả EDA đã có.
- Màn hình chọn mô hình đã được tích hợp, xem cấu hình, chỉ số Val và biểu đồ so sánh. Hiển thị rõ baseline xác suất hằng khi chưa có mô hình huấn luyện.
- Phiên bản hiện tại đọc đầu ra pipeline/mô hình đã lưu; không gọi fit/predict trực tiếp, không fit lại tiền xử lý hoặc tự chia lại dữ liệu. Tích hợp dự đoán trực tiếp chỉ xem xét sau khi có mô hình bàn giao.
- Xuất bảng kết quả CSV/Excel và hình Matplotlib; kèm tên mô hình, split, seed, cấu hình và ngưỡng nếu áp dụng.
- Hướng dẫn cài đặt, chạy giao diện và kiểm tra chức năng. Test chỉ được đưa vào báo cáo sau giai đoạn đánh giá cuối đã khóa cấu hình.

### Kế hoạch tuần 07–13/12/2026 và trạng thái hiện tại

Các ngày dưới đây là mốc dự kiến, không phải ngày thực tế hoàn thành. Một số chức năng đã được triển khai trước mốc; việc còn lại tập trung kiểm chứng và tích hợp đầu ra thật.

**Bổ sung ngày 05/12:** Logistic B3 đã được tích hợp và kiểm tra đọc kết quả trên giao diện; CSV/Excel/PNG tạo khi bấm tải xuống. Bảng bên dưới giữ ảnh chụp tiến độ tại 02/12; PLA/MLP và nghiệm thu trên máy khác còn tiếp tục.

| Mốc dự kiến                 | Trạng thái tại 02/12                                       | Công việc còn lại / tiêu chí nghiệm thu                                                                                 |
| --------------------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| 07/12 — đặc tả              | Đã có bố cục, hợp đồng dữ liệu và lựa chọn Plotly          | Hai người kiểm tra chéo hợp đồng; xác nhận người bàn giao và người kiểm tra                                             |
| 08–09/12 — giao diện        | Đã dựng 4 màn hình với dữ liệu, EDA và baseline Val        | Kiểm tra trực quan trên trình duyệt, ghi lỗi và sửa lỗi luồng sử dụng                                                   |
| 10–11/12 — tích hợp mô hình | Đã có bộ đọc/kiểm tra và bảng so sánh; chưa có mô hình mới | Tích hợp Logistic/PLA/MLP khi được bàn giao; đối chiếu chỉ số với pipeline. Không đánh dấu hoàn tất nếu chỉ có baseline |
| 12/12 — xuất báo cáo        | Đã có CSV/Excel/PNG và kiểm thử đọc lại                    | Kiểm tra chéo trên nhiều thí nghiệm thật khi sẵn sàng; số liệu khớp ngưỡng chính thức                                   |
| 13/12 — demo                | Có hướng dẫn, kiểm thử tự động và kiểm tra HTTP            | Chạy trên máy khác, nghiệm thu demo, ghi giới hạn và người xác nhận                                                     |

Phụ thuộc: Người 1 cung cấp dữ liệu, EDA, bộ đánh giá và đầu ra Logistic/PLA; Người 2 cung cấp MLP, đầu ra dự đoán tương ứng và các phép biến đổi đặc trưng. Nếu mô hình chưa sẵn sàng, bàn giao giao diện với baseline hiện có và ghi rõ trạng thái, không dùng kết quả mô phỏng làm kết quả thực nghiệm.

## 10. Đặc tả bàn giao mốc 07/12/2026

Chuẩn bị và cập nhật ngày 02/12/2026 cho mốc 07/12. Người phụ trách giao diện: **Nguyễn Đình Lộc**. Đặc tả đã được dùng để triển khai Streamlit với baseline; chưa có xác nhận kiểm tra chéo của hai người theo phân công mới. Các hợp đồng mô hình dưới đây phục vụ bàn giao tiếp theo, không phải bằng chứng đã có mô hình huấn luyện mới.

### 10.1. Công nghệ và phạm vi phiên bản đầu

- Streamlit cho giao diện; pandas/NumPy xử lý bảng và mảng.
- Đã dùng **Plotly** cho biểu đồ chia tập, so sánh chỉ số, ROC, ma trận nhầm lẫn, chi phí theo ngưỡng và đường học khi có log. Biểu đồ phân bố điểm riêng chưa triển khai. Matplotlib tạo hình tĩnh cho báo cáo.
- CSV xuất UTF-8 BOM; Excel `.xlsx` dùng `openpyxl`. Đã cài và khóa Streamlit `1.68.0`, Plotly `7.2.0`, openpyxl `3.1.5` trong `requirements-ui.txt`; toàn bộ môi trường giao diện ở `requirements-ui-lock.txt`. Pipeline giữ tệp khóa riêng.
- Phiên bản đầu đọc kết quả có sẵn; việc huấn luyện thực hiện qua pipeline. Không huấn luyện lại khi người dùng đổi màn hình hoặc bộ lọc.
- Chức năng nhập khách hàng mới và dự đoán trực tiếp chưa thuộc bản đầu vì chưa có mô hình huấn luyện bàn giao.

### 10.2. Câu lệnh chạy giao diện

Mở PowerShell tại thư mục gốc dự án, sau đó chạy lần lượt:

```powershell
# Tạo môi trường ảo nếu chưa có
python -m venv .venv

# Cài đầy đủ thư viện pipeline và giao diện
.\.venv\Scripts\python.exe -m pip install -r requirements-ui-lock.txt

# Tạo dữ liệu, EDA, baseline và các tệp kết quả
.\.venv\Scripts\python.exe run_all.py --seed 2033

# Khởi động ứng dụng Streamlit
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Trình duyệt tự mở hoặc truy cập `http://127.0.0.1:8501`. Nhấn `Ctrl+C` trong PowerShell để dừng ứng dụng.

Nếu đã chạy pipeline thành công và các thư viện giao diện đã được cài, chỉ cần câu lệnh cuối:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Không chạy lại `run_all.py` khi chỉ cần mở lại giao diện với dữ liệu đã có. Giao diện đọc baseline/EDA và các thí nghiệm hợp lệ; không huấn luyện lại mô hình, không đọc `test.csv` để tạo dự đoán hoặc chọn cấu hình trên Test.

### 10.3. Bố cục và luồng sử dụng

Thanh bên: tên đề tài, Nhóm 07, người phụ trách, điều hướng bốn màn hình. Màn hình kết quả có bộ chọn thí nghiệm và hiển thị tập đánh giá Val. Thông tin kỹ thuật chi tiết đặt trong phần mở rộng; vùng chính ưu tiên kết quả và giải thích.

| Màn hình                | Nội dung chính                                                                                 | Thao tác và trạng thái                                                                                             |
| ----------------------- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Tổng quan dữ liệu       | Quy mô, tỷ lệ vỡ nợ, bảng chia tập, nguồn dữ liệu và thời điểm chạy                            | Đọc số lượng cả ba tập từ bảng thống kê đã có; không tải dữ liệu Test                                              |
| Khám phá dữ liệu        | 5 hình EDA trên Train, nhận xét tương ứng, từ điển dữ liệu và kiểm tra chất lượng              | Chọn hình/bảng; thiếu đầu ra thì hiện tên đầu ra cần tạo và hướng dẫn chạy pipeline                                |
| Kết quả mô hình         | Mô hình, cấu hình, AUC/Gini/KS, ma trận nhầm lẫn, chi phí; log-loss/Brier cho mô hình xác suất | Chọn mô hình sẵn có; baseline ghi rõ “Xác suất hằng”; Logistic/PLA/MLP chưa bàn giao hiện trạng thái chưa sẵn sàng |
| So sánh và xuất báo cáo | Bảng so sánh các thí nghiệm cùng split/bộ chia, biểu đồ chỉ số, lựa chọn tệp xuất              | CSV cho từng bảng; Excel nhiều sheet; hình PNG từ Matplotlib; chỉ xuất dữ liệu đang được chọn và mô tả phạm vi     |

Luồng mặc định: Tổng quan → EDA → Kết quả baseline Val → Xuất báo cáo. Khi có mô hình mới, bổ sung vào danh sách thí nghiệm đã kiểm tra. Không đặt nút mở Test ở bản phát triển.

### 10.4. Ánh xạ đầu vào hiện có

Các đường dẫn tính từ thư mục gốc dự án, không phụ thuộc thư mục gọi lệnh.

| Nguồn                                                                | Cách sử dụng                                                                                                            |
| -------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `config.json`, `results/run_metadata.json`                           | Nhóm, seed, giai đoạn, thời điểm chạy, dấu vết nguồn và bộ chia                                                         |
| `results/tables/split_summary.csv`                                   | Cột `split,rows,non_default,default,default_rate` cho màn hình tổng quan                                                |
| `results/tables/data_dictionary.csv`, `train_quality.csv`            | Từ điển và chất lượng dữ liệu; cả hai nằm trong `results/tables/`                                                       |
| `results/figures/fig_1_*.png`, `results/tables/eda_observations.csv` | Ghép nhận xét với hình bằng cột `figure`; EDA có nhãn chỉ thuộc Train                                                   |
| `results/tables/baseline_val_metrics.csv`                            | Chỉ số baseline, ngưỡng, tên mô hình, split và seed                                                                     |
| `results/tables/baseline_val_predictions.csv`                        | Hiện có đúng `ID,y,pd`; bộ đọc bổ sung `threshold` từ bảng metrics và tính `predicted = (pd >= threshold)` trong bộ nhớ |
| `data/processed/split_manifest.csv`, `val.csv`                       | Kiểm tra ID/thứ tự Val và đối chiếu `y` với cột `default`; không dùng ID làm đặc trưng                                  |
| `config.json`, `data/processed/split_lock.json`                      | Bộ đọc hiện tại kiểm tra seed chính, hash nguồn và hash manifest với metadata; kiểm tra hash thực tế của manifest       |
| `data/processed/schema.json`                                         | Tài liệu schema cho bên cung cấp mô hình/đặc trưng; bộ đọc giao diện hiện chưa đọc trực tiếp tệp này                    |

Không ghi đè CSV baseline để ép khớp hợp đồng mới. Bộ đọc giao diện chuẩn hóa đầu ra cũ khi nạp và giữ nguyên nguồn.

### 10.5. Hợp đồng bàn giao mô hình và kết quả

Giữ nguyên giao diện mô hình và tên trường đã công bố trong README; các quy ước dưới đây bổ sung cho bộ đọc giao diện.

| Thành phần             | Hợp đồng                                                                                                                                                                                        |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Đầu vào mô hình        | `X` hai chiều, hữu hạn, đúng thứ tự đặc trưng; `y` một chiều 0/1. PLA tự chuyển nhãn nội bộ sang ±1                                                                                             |
| Mô hình tự cài đặt     | `fit(X, y)`, `predict(X)`; Logistic/MLP có `predict_proba(X)` trả PD lớp 1 dạng `(n,)`; PLA có `decision_function(X)` trả `(n,)`                                                                |
| Đối chứng scikit-learn | Adapter lấy cột xác suất ứng với lớp `1` trong `classes_`, không giả định mọi đầu ra `predict_proba` là vector                                                                                  |
| Định danh thí nghiệm   | `experiment_id` duy nhất, `model`, `algorithm`, `feature_set`, `split`, `seed`, `hyperparameters`, `environment`; bổ sung `source_sha256`, `split_manifest_sha256` để kiểm tra khả năng so sánh |
| Bảng chỉ số            | `metrics.csv` có đúng một dòng tại ngưỡng chính thức, gồm `experiment_id,model,split,seed` và toàn bộ trường của `binary_metrics`; dùng `experiment_id` để liên kết cấu hình và dự đoán         |
| Dự đoán Logistic/MLP   | Cột theo thứ tự `ID,y,pd,predicted,threshold`; PD hữu hạn trong [0,1]                                                                                                                           |
| Dự đoán PLA/Pocket     | Cột theo thứ tự `ID,y,decision,predicted,threshold`; điểm hữu hạn, ngưỡng mặc định 0; log-loss/Brier để trống và hiện “Không áp dụng”                                                           |
| Quy tắc quyết định     | `predicted = (score >= threshold)` trả 0/1; threshold là số hữu hạn. Cho phép ngưỡng lớn hơn 1 cho phương án không gắn cờ của bộ chọn ngưỡng xác suất                                           |
| Đường học              | CSV riêng: `experiment_id,epoch,train_loss,val_loss`; khi không có log thì hiện “Chưa có đường học”, không tạo dữ liệu giả                                                                      |
| Đặc trưng của Người 2  | Bàn giao phép biến đổi đã fit trên Train, danh sách/thứ tự tên cột, ID hàng và mã bộ đặc trưng; cùng phép biến đổi dùng cho Val                                                                 |

Mỗi thí nghiệm mới lưu tại `results/experiments/<experiment_id>/` gồm `metadata.json`, `metrics.csv`, `predictions.csv`, và `learning_curve.csv` nếu có. Bộ đọc đã hỗ trợ quy ước này nhưng chưa có thư mục/đầu ra mô hình mới để tích hợp thực tế. Baseline hiện tại vẫn đọc từ các đường dẫn ở mục 10.4. Bộ đọc chỉ chấp nhận kết quả Val với seed chính 2033; seed phụ được ghi riêng trong metadata.

Trước khi đưa một thí nghiệm vào danh sách sẵn sàng, bộ đọc phải kiểm tra:

1. Metadata và các tệp bắt buộc có đủ; seed chính, hash nguồn và hash bộ chia khớp dự án. Seed phụ nếu có được ghi riêng.
2. Đủ 6.000 ID Val duy nhất, đúng thứ tự manifest; nhãn khớp `val.csv`, điểm và ngưỡng hợp lệ; nhãn dự đoán khớp quy tắc quyết định.
3. Tính lại chỉ số bằng `src.evaluate.binary_metrics`; số đếm khớp chính xác, chỉ số thực khớp trong dung sai `1e-8`.
4. Không hiển thị thí nghiệm lỗi như kết quả hợp lệ; chỉ rõ tệp/trường cần sửa. Thiếu một mô hình không làm mất màn hình EDA hoặc baseline.

Đã có thao tác thử ngưỡng trên Val, ghi rõ “Ngưỡng thử trên Val”, tính lại bằng bộ đánh giá chung và không ghi đè ngưỡng chính thức. Với PLA, bộ đọc xử lý điểm quyết định và không tính log-loss/Brier; quy tắc này đã có kiểm thử nhưng chưa có đầu ra PLA thực tế.

### 10.6. Hợp đồng xuất báo cáo và nghiệm thu

- CSV: tải riêng bảng chỉ số hoặc dự đoán; kèm `experiment_id`, `model`, `split`, `seed`, `threshold` để truy vết.
- Excel: các sheet `Metrics`, `Predictions`, `Config`, `DataSummary`; cấu hình lồng nhau lưu dạng chuỗi JSON. Giá trị không áp dụng để trống, không thay bằng 0.
- Hình PNG so sánh hiện có tên thí nghiệm trên trục, chỉ số và tập Val trong tiêu đề, ghi sử dụng ngưỡng chính thức; giá trị ngưỡng cụ thể nằm trong bảng xuất. Không đưa loss của các mô hình có định nghĩa khác nhau lên cùng biểu đồ so sánh trực tiếp.
- Bộ lọc ID tại màn hình kết quả chỉ thay đổi phạm vi xem; chỉ số tổng thể tính trên toàn bộ Val. Màn hình xuất dùng toàn bộ Val của các thí nghiệm đang chọn và ngưỡng chính thức, không xuất ngưỡng thử hoặc tập con theo ID. Xuất tập con nếu bổ sung sau này phải ghi rõ phạm vi.
- Giao diện đọc kết quả, không sửa split, tệp nguồn hay mô hình; bảng thống kê Test có sẵn được phép hiển thị nhưng dự đoán/chỉ số Test chỉ xuất sau giai đoạn đánh giá cuối.

Đặc tả và bản giao diện baseline đã triển khai trước mốc 07/12; kiểm thử chức năng/xuất báo cáo và kiểm tra HTTP đã đạt. Còn kiểm tra trực quan, tích hợp mô hình thật, kiểm tra chéo thành viên và chạy máy khác theo mục 9; chưa đánh dấu nghiệm thu toàn bộ giao diện.

## 11. Triển khai giao diện theo đặc tả

- Đã xây dựng `streamlit_app.py` với bốn màn hình; cấu hình giao diện ở `.streamlit/config.toml`.
- `src/dashboard.py` đọc và kiểm tra kết quả, thích nghi định dạng baseline cũ trong bộ nhớ, xuất CSV/Excel/PNG. Không thay đổi bộ chia hoặc tệp dữ liệu nguồn.
- Màn hình mô hình có ROC, ma trận nhầm lẫn, chi phí theo ngưỡng, thử ngưỡng trên Val và tìm ID. Đường học chỉ xuất hiện khi có log thật.
- Màn hình so sánh nhận nhiều thí nghiệm hợp lệ cùng bộ chia; xuất kết quả ở ngưỡng chính thức. Cập nhật 05/12: đã nhận kết quả Logistic B3; PLA/MLP chưa bàn giao. Tệp CSV/Excel/PNG được tạo khi bấm tải để không chặn trang khi có nhiều thí nghiệm.
- Hướng dẫn chạy và môi trường riêng cho giao diện nằm trong README và `requirements-ui-lock.txt`.
- Kiểm chứng nền tại 02/12: 17 kiểm thử đạt, HTTP 200, health check OK. Kiểm chứng B3 bổ sung ngày 05/12 gồm thuật toán, chống rò rỉ dữ liệu, đọc lại tham số/kết quả và tích hợp giao diện; xem mục 8.3 và README mục 9.
- Kiểm tra chéo của thành viên khác và chạy trên máy khác vẫn là việc cần thực hiện; việc xây dựng giao diện không đánh dấu các mô hình hoặc báo cáo học thuật hoàn thành.
