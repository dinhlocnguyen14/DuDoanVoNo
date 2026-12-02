# Kế hoạch phát triển và phân công — Đề 2: Dự báo vỡ nợ và chấm điểm tín dụng

## 1. Phạm vi và tài liệu căn cứ

Kế hoạch này tổng hợp phần đối chiếu yêu cầu, phân công, quy trình phát triển và lịch bàn giao cho nhóm thực hiện Đề 2.

- Roadmap: [ROADMAP_DE2_DU_BAO_VO_NO.md](ROADMAP_DE2_DU_BAO_VO_NO.md).
- Đề bài: [BCCD_HMNC_004295_DeBai_5De.pdf](BCCD_HMNC_004295_DeBai_5De.pdf).
- Các phần PDF được dùng để đối chiếu: yêu cầu chung trang 2–9; Đề 2 trang 13–15; cấu trúc báo cáo, hồ sơ và kiểm tra trước khi nộp trang 22–30.
- Phương án phân công chính: **4 người**, có phương án điều chỉnh cho **3 người**.
- `T0`: ngày giảng viên công bố đề, không phải ngày tạo kế hoạch.
- `G`: mã nhóm do giảng viên cấp; `SEED = 2026 + G`.

Roadmap đã bao phủ B1–B10. Kế hoạch này bổ sung tiêu chí nghiệm thu, thứ tự phụ thuộc và trách nhiệm bàn giao. Các tên tệp, giao diện và cách tổ chức công việc dưới đây là đề xuất triển khai; yêu cầu chấm điểm căn cứ vào PDF.

## 2. Những điểm cần sửa hoặc làm rõ trong roadmap

| Nội dung | Đối chiếu với PDF | Cách đưa vào kế hoạch |
|---|---|---|
| Fit trên Train/Val | Cụm “fit trên Train hoặc Val” dễ gây hiểu nhầm. B1.4 và phần Đề 2 quy định phép biến đổi, ranh giới bin và WoE học trên Train. | Fit chuẩn hóa, mã hóa, WoE, PCA, LDA trên Train; dùng Val chọn cấu hình, ngưỡng và early stopping. Nếu dùng CV, fit lại trong từng fold huấn luyện. |
| PCA — B6.3 | Cần phương sai tích lũy, lý do chọn `k`, sai số tái tạo, diễn giải ít nhất 2 thành phần qua loadings. Sai số `10^-6` áp dụng cho đối chiếu trị riêng. | Thêm đủ bảng/hình; làm PCA riêng trên nhóm `BILL_AMT1…6` và nhóm `PAY_AMT1…6`. |
| Chọn đặc trưng — B6.4 | Yêu cầu chung là ít nhất 2 họ; bảng áp dụng Đề 2 còn liệt kê IV, SFS và L1. | Để bao phủ cả hai phần, lên kế hoạch IV + SFS + L1; giới hạn quy mô SFS để bảo đảm thời gian chạy. |
| So sánh đặc trưng — B6.5 | Cần khoảng tin cậy hoặc độ lệch chuẩn, ngoài bảng điểm trung bình. | Mỗi cấu hình có kết quả Val và độ bất định; giữ cùng split, chỉ số và quy trình chọn cấu hình. |
| Tính tay — B7 | Cần đủ trọng số khởi tạo MLP, BCE không L2 cho bước GD, quy ước dấu véc tơ riêng PCA và xử lý LDA suy biến. | Dùng checklist tại mục 5.6, đối chiếu trực tiếp trang 8–9 PDF. |
| Thẻ điểm — R1 | Cần WoE đơn điệu với biến thứ tự hoặc giải thích ngoại lệ; có bảng điểm thành phần. | Kiểm tra tổng điểm thành phần khớp điểm từ Logistic; điểm tăng khi odds tốt/xấu tăng. |
| Sorting Smoothing — R2 | `n = 50` nghĩa là cửa sổ 101 mẫu, bỏ 50 mẫu ở mỗi đầu sau khi sắp xếp PD. | Cố định cách tính trước đánh giá Test; hồi quy ở R2 phục vụ đánh giá, không dùng để sửa mô hình theo Test. |
| Chi phí — R3 | Phải báo cáo chi phí Test cho cả hai ngưỡng; ngưỡng `1/6` có ý nghĩa khi PD được hiệu chỉnh tốt. | Chốt ngưỡng thực nghiệm trên Val; liên hệ chênh lệch chi phí với R2. |
| Kết luận và hồ sơ | Cần ghi rõ 4 câu hỏi nghiên cứu, kiểm tra chạy trên môi trường mới và giới hạn phụ lục. | Gắn từng câu hỏi với bảng kết quả; phụ lục tổng không quá 15 trang, Phụ lục A tối đa 4 trang theo khung báo cáo. |

**Lưu ý về PLA:** không hội tụ sau số epoch hữu hạn là bằng chứng thực nghiệm; không gọi đó là chứng minh toán học dữ liệu không khả tách. Có thể dùng bài toán LP theo đề để đưa ra kết luận rõ hơn.

## 3. Phân công nhân sự

**Cập nhật ngày 02/12/2026:** Nguyễn Đình Lộc phụ trách giao diện mô hình bằng Streamlit, tích hợp kết quả và chức năng xuất báo cáo. Phân công này bổ sung trách nhiệm giao diện; chưa xác định Nguyễn Đình Lộc thuộc vai trò A–D bên dưới.

### 3.1. Phương án nhóm 4 người

Điền tên thật vào các vai trò A–D sau khi nhóm thống nhất. Mỗi người phụ trách cả mã, thực nghiệm, phân tích và phần báo cáo tương ứng.

| Vai trò | Thành viên | Phần chính | Tệp dự kiến | Trách nhiệm bàn giao |
|---|---|---|---|---|
| A — Dữ liệu và tích hợp | … | B1, khung đánh giá B9, khả năng tái lập B10 | `data/download_data.py`, `src/data_prep.py`, `src/evaluate.py`, `run_all.py` | Dữ liệu chuẩn, split chung, EDA, bộ chỉ số, tổng hợp kết quả và đóng gói |
| B — Mô hình tuyến tính | … | B3, B4, R3; phần Logistic và quy đổi điểm của R1 | `src/optim_linear.py`, `src/perceptron.py`, `src/scorecard.py` | Logistic, PLA/Pocket, thí nghiệm tối ưu, ngưỡng chi phí, thẻ điểm |
| C — Mạng neural | … | B5, R2; giải thích MLP ở R4 | `src/mlp.py`, `src/pd_analysis.py` | MLP NumPy, gradient check, đối chứng thư viện, phân tích chất lượng PD |
| D — Đặc trưng | … | B6; phân bin/WoE của R1; phối hợp R4 | `src/features.py`, `src/woe.py` | Đặc trưng mới, Fisher/IV, PCA/LDA, chọn đặc trưng, dữ liệu WoE |

### 3.2. Phân công các phần chung

| Phần | Phân công |
|---|---|
| B2 — Lý thuyết | Mỗi người viết lý thuyết phần mình; A thống nhất ký hiệu và trích dẫn. |
| B7 — Tính tay | B làm GD/PLA; C làm MLP; D làm PCA/LDA; A kiểm tra cách chọn 6 mẫu. Kết quả đối chiếu tập hợp trong `src/hand_calc.py`. |
| R4 — Công bằng | D chuẩn bị bộ đầu vào có/không thuộc tính nhạy cảm; B và C huấn luyện; A tổng hợp chỉ số theo giới tính. |
| B9 và kết luận | A ghép bảng; mỗi người giải thích kết quả thuộc phần mình. |
| B10 và hồ sơ | A kiểm tra cấu trúc; từng người cung cấp hướng dẫn chạy và truy vết kết quả của mình. |
| Slide và vấn đáp | Mỗi người trình bày phần phụ trách, đồng thời đọc và giải thích được các phần còn lại. |

Tỉ lệ đóng góp được ghi theo công việc thực tế, lịch sử commit và thống nhất của nhóm; tổng bằng 100%, có chữ ký khi nộp.

### 3.3. Phương án nhóm 3 người

| Thành viên | Phần chính |
|---|---|
| Người 1 | Dữ liệu + đặc trưng + PCA/LDA + phân bin/WoE |
| Người 2 | Logistic + PLA/Pocket + thẻ điểm + chi phí |
| Người 3 | MLP + R2 + giải thích MLP |

Chia việc đánh giá, báo cáo và tích hợp cho cả nhóm, tránh dồn toàn bộ việc tổng hợp vào người 1. Tính tay chia theo mô hình tương ứng; R4 và kiểm tra hồ sơ là phần chung.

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

### 4.2. Cấu trúc dự án dự kiến

```text
HMNC_BCCD_N<G>_De2/
├── README.md
├── requirements.txt
├── run_all.py
├── data/
│   └── download_data.py
├── src/
│   ├── data_prep.py
│   ├── features.py
│   ├── woe.py
│   ├── optim_linear.py
│   ├── perceptron.py
│   ├── mlp.py
│   ├── scorecard.py
│   ├── pd_analysis.py
│   ├── evaluate.py
│   └── hand_calc.py
├── notebooks/                 # Tùy chọn
└── results/
    ├── figures/
    └── tables/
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

### 5.1. Bước 1 — Chốt quy ước và giao diện chung

**Phụ trách:** cả nhóm; A tổng hợp.

**Công việc:**

- Điền tên thành viên, mã nhóm, ngày `T0` và các hạn nộp.
- Chốt các quy ước tại mục 4.
- Tạo cấu trúc dự án và môi trường dùng chung.
- Lập danh sách nhiệm vụ có người thực hiện, người kiểm tra và đầu ra.

**Bàn giao:** cấu trúc dự án, cấu hình chung, giao diện mô-đun và bảng phân công.

**Phụ thuộc:** chưa có; đây là điểm bắt đầu.

### 5.2. Bước 2 — Tạo dữ liệu chuẩn và khóa cách chia tập

**Phụ trách:** A; D kiểm tra.

**Công việc:**

1. Tạo script tải dữ liệu; ghi ngày tải, kích thước, SHA-256.
2. Đọc đúng hai dòng tiêu đề của `.xls`; kiểm tra cột `PAY_0`.
3. Kiểm tra ID, nhãn, kiểu dữ liệu, mã bất thường và giá trị thiếu.
4. Chia phân tầng 60/20/20; lưu ID và thứ tự mẫu của từng tập.
5. Làm EDA phục vụ thiết kế trên Train; lập từ điển dữ liệu đầy đủ và ít nhất 4 hình có nhận xét định lượng.
6. Chốt xử lý `EDUCATION`, `MARRIAGE`, `PAY_x`; kiểm chứng cách hiểu mã bất thường bằng dữ liệu liên quan.
7. Tạo pipeline mã hóa/chuẩn hóa fit trên Train; biến định danh không đưa trực tiếp dưới dạng số nguyên vào mô hình tuyến tính.

**Nghiệm thu:**

- [ ] Không trùng khách hàng giữa các tập.
- [ ] Mọi thành viên dùng cùng split và thứ tự mẫu.
- [ ] Có bảng kích thước và tỷ lệ nhãn từng tập.
- [ ] Phép biến đổi chỉ học trên Train.
- [ ] Test chưa được dùng để phát triển mô hình.

**Làm song song:** B và C cài thuật toán trên dữ liệu nhỏ tự tạo; D thiết kế công thức đặc trưng.

### 5.3. Bước 3 — Xây các mô-đun lõi song song

**Phụ thuộc:** giao diện ở bước 1; dùng dữ liệu chung khi bước 2 hoàn thành.

| Nhánh | Người | Công việc | Điều kiện bàn giao |
|---|---|---|---|
| Tuyến tính | B | Logistic + L2; GD, SGD, mini-batch, Momentum; PLA và Pocket | Gradient Logistic có sai số tương đối ≤ `10^-6` trên float64; đối chiếu thư viện; PLA đúng quy tắc `y*g <= 0` |
| MLP | C | Forward theo batch, BP1–BP4, mini-batch, Momentum, ít nhất 2 activation | Gradient check toàn bộ tham số trên ít nhất 2 kiến trúc, có mạng ≥ 2 tầng ẩn; sai số ≤ `10^-6`; bảng sai số theo ma trận trọng số |
| Đặc trưng | D | Fisher/IV, ≥ 5 đặc trưng mới, PCA/LDA, chọn đặc trưng, phân bin/WoE | Công thức và tên cột rõ; không NaN/Inf; PCA đối chiếu trị riêng ≤ `10^-6` |
| Đánh giá | A | ROC-AUC, Gini, KS, log-loss, Brier, chi phí; baseline; xuất bảng/hình | Cùng đầu vào cho cùng kết quả; hàm đánh giá không tự huấn luyện/chọn mô hình |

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

**Phụ trách:** A tích hợp; B/C/D sửa phần mình.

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

**Phụ trách:** B/C/D; A tổng hợp.

**Phụ thuộc:** mô-đun đã được kiểm chứng và tích hợp.

| Khối | Thực nghiệm bắt buộc |
|---|---|
| B3 | Ít nhất 4 learning rate theo thang log; có/không chuẩn hóa; GD/SGD/mini-batch/Momentum. GD và Momentum cùng khởi tạo, cùng learning rate; so theo số lần cập nhật và số lần cập nhật để đạt cùng mức loss. |
| B4 | PLA/Pocket; ít nhất 5 seed; thứ tự duyệt; chuẩn hóa; bất biến theo learning rate khi khởi tạo 0; kiểm tra khả tách; vùng quyết định 2D cho Perceptron và MLP. |
| B5 | Ít nhất 3 kiến trúc; ít nhất 2 activation; khởi tạo 0/hằng so với Xavier/He; SGD so với Momentum; L2; early stopping; learning curve; đối chứng thư viện cùng kiến trúc và siêu tham số. |
| B6 | Logistic và MLP trên 4 bộ: gốc, gốc + mới, PCA, sau chọn đặc trưng; learning curve và khoảng tin cậy/độ lệch chuẩn. |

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

- A chọn 6 mẫu đúng đoạn mã trang 8 PDF: 3 mẫu dương, 3 mẫu âm; dùng `np.random.default_rng(SEED)`; thứ tự xen kẽ `+, -, +, -, +, -`. Lưu ID và thứ tự mẫu.
- D chọn 2 đặc trưng có Fisher lớn nhất, chuẩn hóa z-score theo Train.
- B làm GD/PLA; C làm MLP; D làm PCA/LDA.
- Làm tròn theo yêu cầu 4 chữ số thập phân; đối chiếu với mã, sai khác không quá `10^-4`.

| Phần | Quy ước phải giữ |
|---|---|
| B7.1 — Logistic | 6 mẫu; 2 trọng số và bias khởi tạo 0; learning rate `0,1`; loss là trung bình BCE không chính quy hóa. Tính dự đoán, loss, gradient, tham số mới và loss sau cập nhật. |
| B7.1 — PLA | 1 epoch đúng thứ tự mẫu; trọng số mở rộng khởi tạo 0; ghi từng bước `g`, `y*g`, quyết định cập nhật và trọng số sau bước. |
| B7.2 — MLP | Mạng 2–2–1, sigmoid cả tầng ẩn và đầu ra, BCE; dùng mẫu đầu tiên. `W1` có hai hàng `(0,2; -0,3)` và `(0,4; 0,1)`; `b1 = (0; 0)`; `w2 = (0,5; -0,6)`; `b2 = 0`; learning rate `0,5`. Tính forward, backward, tham số mới và loss mới; kiểm chứng ít nhất một đạo hàm bằng sai phân hữu hạn. |
| B7.3 — PCA | Trên ma trận 6×2; tính trung bình, hiệp phương sai chia `n-1`, trị riêng, véc tơ riêng đơn vị, phương sai giải thích và tọa độ chiếu mẫu đầu. Chọn dấu để thành phần có trị tuyệt đối lớn nhất của véc tơ riêng là dương. |
| B7.3 — LDA | Tính trung bình hai lớp, `SW`, hướng `w` tỉ lệ với `SW^-1(m+ - m-)`, chuẩn hóa độ dài 1, chiếu 6 mẫu. Nếu `SW` suy biến, cộng `10^-3 * I` và nêu rõ. |

#### B. Chuẩn bị R1–R4

| Yêu cầu | Người | Công việc trước khi mở Test |
|---|---|---|
| R1 — Thẻ điểm | D + B | Phân nhóm ≥ 8 biến, gồm biến tự tạo; bin/WoE học trên Train; giải thích tính đơn điệu/ngoại lệ; Logistic WoE tự cài đặt; bảng điểm thành phần. |
| R2 — Chất lượng PD | C + A | Script sắp xếp PD, smoothing 101 mẫu, hồi quy, scatter plot, reliability diagram và Brier; kiểm tra luồng trên Val. |
| R3 — Chi phí | B | Chọn ngưỡng Val tối thiểu hóa `5 * FN + FP`; chuẩn bị so sánh với `1/6` và đường chiến lược. |
| R4 — Giải thích/công bằng | D + B + C + A | Huấn luyện trước các biến thể có/không `SEX`, `MARRIAGE`, `AGE`; chuẩn bị giải thích từ điểm thành phần và MLP; bảng theo giới tính. |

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

**Phụ trách:** A điều phối; cả nhóm kiểm tra trước khi chạy.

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

**Phụ trách:** mỗi người hoàn thiện phần mình; A ghép và kiểm tra hồ sơ.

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

| Thời gian | Kết quả phải đạt | Người điều phối |
|---|---|---|
| Tuần 1 | Đăng ký nhóm trước `T0 + 1 tuần`; chốt giao diện; dữ liệu và split chung | A, cả nhóm xác nhận |
| Tuần 2 | EDA; Logistic/PLA ban đầu; MLP và đặc trưng phát triển song song | A/B/C/D theo mô-đun |
| Tuần 3 | Nộp tiến độ trước `T0 + 3 tuần`; tích hợp phiên bản đầu; hoàn thành kiểm tra thuật toán | A tích hợp; B/C/D kiểm chứng |
| Tuần 4 | Ma trận thực nghiệm Train/Val; tính tay; WoE/thẻ điểm; chuẩn bị R2–R4 | B/C/D; A tổng hợp |
| Tuần 5 | Hoàn thành so sánh; khóa cấu hình; đánh giá Test; viết kết luận | Cả nhóm; A điều phối |
| Tuần 6 | Kiểm tra tái lập trên môi trường mới; hoàn thiện hồ sơ trước `T0 + 6 tuần`; luyện bảo vệ | Cả nhóm |
| Theo lịch thi | Trình bày và vấn đáp; mọi thành viên có mặt | Cả nhóm |

### Luồng phụ thuộc chính

```text
Quy ước chung
    ↓
Dữ liệu và split chung
    ↓
Các nhánh song song:
    A: bộ đánh giá và EDA
    B: Logistic và PLA/Pocket
    C: MLP
    D: đặc trưng, PCA/LDA, WoE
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

## 7. Công việc khởi động có thể giao ngay

| Người | Việc đầu tiên | Bàn giao cho |
|---|---|---|
| A | Tải/đọc dữ liệu, tạo split cố định, công bố schema và giao diện dữ liệu | B, C, D |
| B | Cài Logistic/PLA trên dữ liệu nhỏ; chốt loss, gradient, quy tắc cập nhật | A và C kiểm tra |
| C | Cài MLP trên dữ liệu nhỏ; thiết kế gradient check cho 2 kiến trúc | A và B kiểm tra |
| D | Lập danh sách đặc trưng, công thức, cách xử lý ngoại lệ; thiết kế PCA/LDA và WoE | A, B, C |

Ưu tiên hoàn thành yêu cầu bắt buộc và khả năng tái lập trước khi làm phần khuyến khích như Adam/Nesterov, kiểm định ghép cặp hoặc ứng dụng minh họa. Phần mở rộng chỉ thực hiện khi không ảnh hưởng các mốc nộp và ngân sách chạy lại.

## 8. Cập nhật triển khai phần A — 26/11/2026

- Người dùng xác nhận mã nhóm `G = 7`, nên `SEED = 2033`.
- Đã có script tải UCI, kiểm tra SHA-256, đọc/làm sạch và chia phân tầng 18.000/6.000/6.000 mẫu; lưu ID và thứ tự cố định.
- Đã có pipeline chỉ fit trên Train, ma trận baseline Train/Val 87 cột và bộ chỉ số dùng chung.
- Đã xuất 5 hình EDA trên Train, từ điển dữ liệu, bảng kiểm tra mã bất thường, nhận xét định lượng và truy vết đầu ra.
- Đã có baseline xác suất hằng trên Val; chưa triển khai mô hình của B/C/D, chưa dùng Test để đánh giá.
- Hướng dẫn chạy và bàn giao: [README.md](README.md).
- Phần A còn lại sau khi B/C/D bàn giao: tích hợp mô hình, báo cáo tiến độ có kết quả GD/PLA, đánh giá cuối, hồ sơ đầy đủ và xác nhận chạy trên máy khác/Colab mới.

## 9. Giao diện mô hình — Nguyễn Đình Lộc

### Công nghệ đã thống nhất

| Thành phần | Công nghệ |
|---|---|
| Giao diện | Streamlit |
| Xử lý dữ liệu | pandas, NumPy |
| Mô hình | scikit-learn hoặc mô hình tự cài đặt; các phần lõi bắt buộc của bài dùng mô hình NumPy tự cài đặt, scikit-learn dùng cho tiền xử lý và đối chứng |
| Biểu đồ tương tác | Plotly (chốt cho mốc 07/12; dùng một thư viện biểu đồ tương tác) |
| Xuất báo cáo | CSV, Excel; Matplotlib tạo hình tĩnh cho báo cáo |

### Phạm vi bàn giao

- Màn hình tổng quan dữ liệu, phân bố nhãn và các kết quả EDA đã có.
- Màn hình chọn mô hình đã được tích hợp, xem cấu hình, chỉ số Val và biểu đồ so sánh. Hiển thị rõ baseline xác suất hằng khi chưa có mô hình huấn luyện.
- Kết nối giao diện với bộ tiền xử lý và mô hình dùng chung; không fit lại tiền xử lý trên dữ liệu nhập hoặc tự chia lại dữ liệu.
- Xuất bảng kết quả CSV/Excel và hình Matplotlib; kèm tên mô hình, split, seed, cấu hình và ngưỡng nếu áp dụng.
- Hướng dẫn cài đặt, chạy giao diện và kiểm tra chức năng. Test chỉ được đưa vào báo cáo sau giai đoạn đánh giá cuối đã khóa cấu hình.

### Kế hoạch tuần 07–13/12/2026

| Thời gian | Công việc của Nguyễn Đình Lộc | Đầu ra nghiệm thu |
|---|---|---|
| 07/12 | Chốt bố cục và hợp đồng dữ liệu với A/B/C/D; chọn Altair hoặc Plotly | Danh sách màn hình, định dạng đầu vào và công nghệ biểu đồ |
| 08–09/12 | Dựng giao diện Streamlit, kết nối dữ liệu và EDA hiện có | Chạy được màn hình tổng quan và baseline Val |
| 10–11/12 | Tích hợp các mô hình đã bàn giao và bảng so sánh | Hiển thị đúng chỉ số từ bộ đánh giá chung; mô hình chưa bàn giao được ghi rõ trạng thái |
| 12/12 | Hoàn thiện xuất CSV/Excel và hình Matplotlib; kiểm tra chéo | Tệp xuất mở được, số liệu khớp giao diện và kết quả nguồn |
| 13/12 | Sửa lỗi, cập nhật hướng dẫn và bàn giao bản demo | Giao diện chạy lại được, có hướng dẫn và danh sách giới hạn còn lại |

Phụ thuộc: A cung cấp dữ liệu, EDA và bộ đánh giá; B/C cung cấp mô hình và đầu ra dự đoán; D cung cấp các phép biến đổi đặc trưng. Nếu mô hình chưa sẵn sàng, bàn giao giao diện với baseline hiện có và ghi rõ trạng thái, không dùng kết quả mô phỏng làm kết quả thực nghiệm.

## 10. Đặc tả bàn giao mốc 07/12/2026

Chuẩn bị ngày 02/12/2026 cho mốc 07/12. Người phụ trách giao diện: **Nguyễn Đình Lộc**. Trạng thái: đã xác định bố cục, công nghệ và hợp đồng tích hợp dựa trên mã/đầu ra hiện có; chưa triển khai Streamlit, chưa có xác nhận kiểm tra chéo của A/B/C/D. Đây là đặc tả triển khai, không phải kết quả mô hình mới.

### 10.1. Công nghệ và phạm vi phiên bản đầu

- Streamlit cho giao diện; pandas/NumPy xử lý bảng và mảng.
- Chọn **Plotly** cho biểu đồ tương tác: kế hoạch dùng chung cho so sánh chỉ số, ROC, phân bố điểm và đường học. Matplotlib tiếp tục tạo hình tĩnh cho báo cáo.
- CSV xuất UTF-8 BOM để thuận tiện mở trong Excel; Excel dùng `.xlsx`, dự kiến engine `openpyxl`. Phiên bản các thư viện giao diện sẽ được kiểm tra và khóa khi cài đặt ở mốc 08–09/12, chưa thay môi trường đã kiểm chứng của pipeline.
- Phiên bản đầu đọc kết quả có sẵn; việc huấn luyện thực hiện qua pipeline. Không huấn luyện lại khi người dùng đổi màn hình hoặc bộ lọc.
- Chức năng nhập khách hàng mới và dự đoán trực tiếp chưa thuộc bản đầu vì chưa có mô hình huấn luyện bàn giao.

### 10.2. Bố cục và luồng sử dụng

Thanh bên: tên đề tài, Nhóm 07, người phụ trách, điều hướng bốn màn hình. Màn hình kết quả có bộ chọn thí nghiệm và hiển thị tập đánh giá Val. Thông tin kỹ thuật chi tiết đặt trong phần mở rộng; vùng chính ưu tiên kết quả và giải thích.

| Màn hình | Nội dung chính | Thao tác và trạng thái |
|---|---|---|
| Tổng quan dữ liệu | Quy mô, tỷ lệ vỡ nợ, bảng chia tập, nguồn dữ liệu và thời điểm chạy | Đọc số lượng cả ba tập từ bảng thống kê đã có; không tải dữ liệu Test |
| Khám phá dữ liệu | 5 hình EDA trên Train, nhận xét tương ứng, từ điển dữ liệu và kiểm tra chất lượng | Chọn hình/bảng; thiếu đầu ra thì hiện tên đầu ra cần tạo và hướng dẫn chạy pipeline |
| Kết quả mô hình | Mô hình, cấu hình, AUC/Gini/KS, ma trận nhầm lẫn, chi phí; log-loss/Brier cho mô hình xác suất | Chọn mô hình sẵn có; baseline ghi rõ “Xác suất hằng”; Logistic/PLA/MLP chưa bàn giao hiện trạng thái chưa sẵn sàng |
| So sánh và xuất báo cáo | Bảng so sánh các thí nghiệm cùng split/bộ chia, biểu đồ chỉ số, lựa chọn tệp xuất | CSV cho từng bảng; Excel nhiều sheet; hình PNG từ Matplotlib; chỉ xuất dữ liệu đang được chọn và mô tả phạm vi |

Luồng mặc định: Tổng quan → EDA → Kết quả baseline Val → Xuất báo cáo. Khi có mô hình mới, bổ sung vào danh sách thí nghiệm đã kiểm tra. Không đặt nút mở Test ở bản phát triển.

### 10.3. Ánh xạ đầu vào hiện có

Các đường dẫn tính từ thư mục gốc dự án, không phụ thuộc thư mục gọi lệnh.

| Nguồn | Cách sử dụng |
|---|---|
| `config.json`, `results/run_metadata.json` | Nhóm, seed, giai đoạn, thời điểm chạy, dấu vết nguồn và bộ chia |
| `results/tables/split_summary.csv` | Cột `split,rows,non_default,default,default_rate` cho màn hình tổng quan |
| `results/tables/data_dictionary.csv`, `train_quality.csv` | Từ điển và chất lượng dữ liệu; cả hai nằm trong `results/tables/` |
| `results/figures/fig_1_*.png`, `results/tables/eda_observations.csv` | Ghép nhận xét với hình bằng cột `figure`; EDA có nhãn chỉ thuộc Train |
| `results/tables/baseline_val_metrics.csv` | Chỉ số baseline, ngưỡng, tên mô hình, split và seed |
| `results/tables/baseline_val_predictions.csv` | Hiện có đúng `ID,y,pd`; bộ đọc bổ sung `threshold` từ bảng metrics và tính `predicted = (pd >= threshold)` trong bộ nhớ |
| `data/processed/split_manifest.csv`, `val.csv` | Kiểm tra ID/thứ tự Val và đối chiếu `y` với cột `default`; không dùng ID làm đặc trưng |
| `data/processed/schema.json` | Kiểm tra schema, seed và dấu vết bộ chia |

Không ghi đè CSV baseline để ép khớp hợp đồng mới. Bộ đọc giao diện chuẩn hóa đầu ra cũ khi nạp và giữ nguyên nguồn.

### 10.4. Hợp đồng bàn giao mô hình và kết quả

Giữ nguyên giao diện mô hình và tên trường đã công bố trong README; các quy ước dưới đây bổ sung cho bộ đọc giao diện.

| Thành phần | Hợp đồng |
|---|---|
| Đầu vào mô hình | `X` hai chiều, hữu hạn, đúng thứ tự đặc trưng; `y` một chiều 0/1. PLA tự chuyển nhãn nội bộ sang ±1 |
| Mô hình tự cài đặt | `fit(X, y)`, `predict(X)`; Logistic/MLP có `predict_proba(X)` trả PD lớp 1 dạng `(n,)`; PLA có `decision_function(X)` trả `(n,)` |
| Đối chứng scikit-learn | Adapter lấy cột xác suất ứng với lớp `1` trong `classes_`, không giả định mọi đầu ra `predict_proba` là vector |
| Định danh thí nghiệm | `experiment_id` duy nhất, `model`, `algorithm`, `feature_set`, `split`, `seed`, `hyperparameters`, `environment`; bổ sung `source_sha256`, `split_manifest_sha256` để kiểm tra khả năng so sánh |
| Bảng chỉ số | Một dòng mỗi thí nghiệm/ngưỡng, tên chỉ số khớp `binary_metrics`; dùng `experiment_id` để liên kết cấu hình và dự đoán |
| Dự đoán Logistic/MLP | Cột theo thứ tự `ID,y,pd,predicted,threshold`; PD hữu hạn trong [0,1] |
| Dự đoán PLA/Pocket | Cột theo thứ tự `ID,y,decision,predicted,threshold`; điểm hữu hạn, ngưỡng mặc định 0; log-loss/Brier để trống và hiện “Không áp dụng” |
| Quy tắc quyết định | `predicted = (score >= threshold)` trả 0/1; threshold là số hữu hạn. Cho phép ngưỡng lớn hơn 1 cho phương án không gắn cờ của bộ chọn ngưỡng xác suất |
| Đường học | CSV riêng: `experiment_id,epoch,train_loss,val_loss`; khi không có log thì hiện “Chưa có đường học”, không tạo dữ liệu giả |
| Đặc trưng của D | Bàn giao phép biến đổi đã fit trên Train, danh sách/thứ tự tên cột, ID hàng và mã bộ đặc trưng; cùng phép biến đổi dùng cho Val |

Mỗi thí nghiệm mới dự kiến lưu tại `results/experiments/<experiment_id>/` gồm `metadata.json`, `metrics.csv`, `predictions.csv`, và `learning_curve.csv` nếu có. Thư mục này là quy ước cho bước triển khai tiếp theo, chưa có đầu ra thực nghiệm mới. Baseline hiện tại vẫn đọc từ các đường dẫn ở mục 10.3.

Trước khi đưa một thí nghiệm vào danh sách sẵn sàng, bộ đọc phải kiểm tra:

1. Metadata và các tệp bắt buộc có đủ; seed chính, hash nguồn và hash bộ chia khớp dự án. Seed phụ nếu có được ghi riêng.
2. Đủ 6.000 ID Val duy nhất, đúng thứ tự manifest; nhãn khớp `val.csv`, điểm và ngưỡng hợp lệ; nhãn dự đoán khớp quy tắc quyết định.
3. Tính lại chỉ số bằng `src.evaluate.binary_metrics`; số đếm khớp chính xác, chỉ số thực khớp trong dung sai `1e-8`.
4. Không hiển thị thí nghiệm lỗi như kết quả hợp lệ; chỉ rõ tệp/trường cần sửa. Thiếu một mô hình không làm mất màn hình EDA hoặc baseline.

Nếu có thao tác thử ngưỡng trên Val ở bước tích hợp, ghi rõ “Ngưỡng thử trên Val”, tính lại bằng bộ đánh giá chung và không ghi đè ngưỡng chính thức. Với PLA không hiển thị điểm quyết định như xác suất vỡ nợ.

### 10.5. Hợp đồng xuất báo cáo và nghiệm thu

- CSV: tải riêng bảng chỉ số hoặc dự đoán; kèm `experiment_id`, `model`, `split`, `seed`, `threshold` để truy vết.
- Excel: các sheet `Metrics`, `Predictions`, `Config`, `DataSummary`; cấu hình lồng nhau lưu dạng chuỗi JSON. Giá trị không áp dụng để trống, không thay bằng 0.
- Hình PNG: tiêu đề có mô hình, split và ngưỡng nếu liên quan; trục có nhãn; số liệu khớp bảng xuất. Không đưa loss của các mô hình có định nghĩa khác nhau lên cùng biểu đồ so sánh trực tiếp.
- Bộ lọc bảng dự đoán chỉ thay đổi phạm vi xem/xuất; các chỉ số tổng thể vẫn ghi rõ tính trên toàn bộ Val. Muốn xuất tập con phải ghi rõ phạm vi trong báo cáo.
- Giao diện đọc kết quả, không sửa split, tệp nguồn hay mô hình; bảng thống kê Test có sẵn được phép hiển thị nhưng dự đoán/chỉ số Test chỉ xuất sau giai đoạn đánh giá cuối.

Mốc 07/12 đã có đủ đặc tả màn hình, lựa chọn Plotly và định dạng bàn giao để bắt đầu lập trình. Nghiệm thu chạy ứng dụng, xuất Excel/CSV/PNG và kiểm tra chéo với các thành viên sẽ thực hiện ở các mốc 08–13/12; chưa đánh dấu các việc này hoàn thành.

## 11. Triển khai giao diện theo đặc tả

- Đã xây dựng `streamlit_app.py` với bốn màn hình; cấu hình giao diện ở `.streamlit/config.toml`.
- `src/dashboard.py` đọc và kiểm tra kết quả, thích nghi định dạng baseline cũ trong bộ nhớ, xuất CSV/Excel/PNG. Không thay đổi bộ chia hoặc tệp dữ liệu nguồn.
- Màn hình mô hình có ROC, ma trận nhầm lẫn, chi phí theo ngưỡng, thử ngưỡng trên Val và tìm ID. Đường học chỉ xuất hiện khi có log thật.
- Màn hình so sánh nhận nhiều thí nghiệm hợp lệ cùng bộ chia; xuất kết quả ở ngưỡng chính thức. Đã thiết lập vị trí nhận bàn giao Logistic/PLA/MLP nhưng chưa có mô hình mới.
- Hướng dẫn chạy và môi trường riêng cho giao diện nằm trong README và `requirements-ui-lock.txt`.
- Kiểm tra chéo của thành viên khác và chạy trên máy khác vẫn là việc cần thực hiện; việc xây dựng giao diện không đánh dấu các mô hình hoặc báo cáo học thuật hoàn thành.
