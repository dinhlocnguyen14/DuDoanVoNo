# Roadmap & Kế Hoạch Thực Hiện Báo Cáo Chuyên Đề: Đề 2 – Dự Báo Vỡ Nợ & Chấm Điểm Tín Dụng

> **Học phần:** Học máy nâng cao (`004295` – 3 tín chỉ) | **Tỷ trọng:** 70% điểm học phần  
> **Đề tài:** Đề 2 – Dự báo vỡ nợ và chấm điểm tín dụng khách hàng thẻ (Fintech)  
> **Quy ước chung:** Mọi phép ngẫu nhiên dùng `SEED = 2026 + G` (với `G` là mã nhóm).

---

## 1. Dữ Liệu Cần Thu Thập & Cách Tải

- **Tên bộ dữ liệu:** *Default of Credit Card Clients* – UCI Machine Learning Repository (Mã `350`).
- **Nguồn tải (không cần đăng nhập):**
  - Trực tiếp: [UCI Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) → tệp `default of credit card clients.xls` (`5,3 MB`).
  - Hoặc qua Python (`ucimlrepo`): `fetch_ucirepo(id=350)`.
- **Quy mô:** `30.000` chủ thẻ của một ngân hàng tại Đài Loan; `23` biến giải thích; không có giá trị thiếu.
- **Biến mục tiêu:** `default payment next month` (`1` = vỡ nợ, `0` = không vỡ nợ; tỷ lệ vỡ nợ ~`22%`, không vỡ nợ ~`78%`).
- **Trích dẫn bắt buộc:** Bài báo gốc Yeh & Lien (2009) `[5]` và bộ dữ liệu `[6]` (kèm 3 tài liệu đề cương `[1], [2], [3]`).
- **Lưu ý khi nộp:** Không nộp kèm dữ liệu gốc dung lượng lớn; chỉ nộp script tải (`data/download_data.py`) và ghi rõ đường dẫn, ngày tải, kích thước tệp / mã băm SHA-256 trong `README.md`.

---

## 2. Xử Lý Dữ Liệu & Chia Tập (Data Prep & Split)

### 2.1. Làm sạch & Lưu ý cấu trúc tệp
- **Cấu trúc tệp `.xls`:** Có **2 dòng tiêu đề** (dòng `X1...X23` và dòng tên biến). Cột trạng thái tháng 9 tên là `PAY_0` (không có `PAY_1`).
- **Làm sạch mã (Code Cleaning):**
  - `EDUCATION` có các giá trị `0, 5, 6` không có trong mô tả gốc.
  - `MARRIAGE` có giá trị `0` không có trong mô tả gốc.
  - `PAY_x` có các giá trị `-2` và `0` không có trong mô tả gốc → **Cần nêu rõ cách hiểu và kiểm chứng lại bằng `BILL_AMT` và `PAY_AMT`**.
- **Biến định danh (`SEX`, `EDUCATION`, `MARRIAGE`):** Tuyệt đối **không** đưa trực tiếp giá trị số nguyên vào mô hình tuyến tính (cần mã hóa phù hợp như One-Hot hoặc WoE).

### 2.2. Quy tắc chia dữ liệu (Chống rò rỉ dữ liệu)
- **Cách chia:** Ngẫu nhiên, **phân tầng theo nhãn** (`stratify=y`), tỷ lệ **60% Train / 20% Val / 20% Test** với `SEED = 2026 + G`.
- **Nguyên tắc vàng:**
  - Mọi phép biến đổi (chuẩn hóa z-score, mã hóa, ranh giới phân nhóm & giá trị WoE, PCA, LDA, chọn đặc trưng, chọn siêu tham số, chọn ngưỡng $\tau$) **chỉ được `fit` trên tập Train** (hoặc Val / **k-fold bên trong tập Train**).
  - *Lưu ý về k-fold:* Nếu dùng k-fold để chọn siêu tham số hoặc chọn đặc trưng (như SFS, L1), phải thực hiện **bên trong tập Train** (và mọi phép biến đổi như chuẩn hóa/WoE phải `fit` riêng trên từng fold huấn luyện để tránh rò rỉ dữ liệu).
  - **Tập Test chỉ dùng ĐÚNG 1 LẦN** ở cuối để báo cáo kết quả tổng hợp. Dùng Test để chọn mô hình/siêu tham số sẽ bị trừ `0,5 điểm` và hủy kết quả liên quan.

---

## 3. Lưu Ý Về Đặc Trưng (Feature Engineering & Selection)

### 3.1. Phân tích đặc trưng gốc (B6.1)
- Phân loại thang đo (định danh, thứ bậc, khoảng, tỉ lệ).
- Tính **tiêu chí Fisher** và **IV (Information Value)** cho từng đặc trưng; vẽ ma trận tương quan để phát hiện nhóm đặc trưng dư thừa (ví dụ: 6 tháng `BILL_AMT` hoặc `PAY_x`).
- Nhận xét ít nhất 3 đặc trưng mạnh/yếu dựa trên ý nghĩa nghiệp vụ.

### 3.2. Xây dựng ít nhất 5 đặc trưng mới (B6.2)
Gợi ý đặc trưng nghiệp vụ từ đề bài:
1. **Tỉ lệ sử dụng hạn mức:** `BILL_AMT1 / LIMIT_BAL` và trung bình 6 tháng.
2. **Tỉ lệ thanh toán:** `PAY_AMT_k / BILL_AMT_{k+1}` *(khoản trả trong tháng thường thanh toán cho sao kê tháng trước – nhóm cần kiểm chứng giả định này)*.
3. **Lịch sử chậm trả:** Số tháng chậm trả, mức chậm trả lớn nhất, số tháng chậm trả liên tiếp gần nhất.
4. **Xu hướng dư nợ:** Hệ số góc hồi quy tuyến tính của `BILL_AMT` qua 6 tháng.
- *Yêu cầu:* Lập bảng gồm: Tên, công thức, ý nghĩa, Fisher/IV trước và sau khi tạo.

### 3.3. Giảm chiều & Chọn đặc trưng (B6.3 – B6.5)
- **PCA (tự cài đặt bằng NumPy):** Thực hiện trên 6 cột `BILL_AMT` và 6 cột `PAY_AMT` (chuẩn hóa trước khi PCA, đối chiếu `sklearn.decomposition.PCA` đến `10^-6`). Trả lời câu hỏi: *Thành phần chính thứ nhất của 6 tháng dư nợ giữ bao nhiêu phương sai và mang ý nghĩa gì?*
- **LDA (tự cài đặt bằng NumPy):** Bài toán 2 lớp.
- **Chọn đặc trưng:** Thực hiện ít nhất 2 họ trong: Lọc (`IV`, `Fisher`, tương quan), Bọc (`SFS`), Nhúng (`L1`).
- **Trọng tâm ăn điểm – Vì sao nhiều đặc trưng chưa chắc đã tốt (Hiện tượng Hughes):**
  - Trong đề bài (mục **B6.5**), thầy yêu cầu so sánh cùng một mô hình (Logistic & MLP) trên 4 bộ đặc trưng: *(i) gốc $\rightarrow$ (ii) gốc + mới $\rightarrow$ (iii) k thành phần chính $\rightarrow$ (iv) sau chọn đặc trưng* và **nhận xét theo hiện tượng Hughes (Hughes phenomenon) & đường cong học**.
  - Khi số chiều tăng quá mức so với lượng mẫu (hoặc thêm đặc trưng nhiễu/dư thừa/đa cộng tuyến như `BILL_AMT1..6`), mô hình dễ bị **quá khớp (overfitting)**, tăng phương sai ước lượng và làm giảm hiệu năng trên tập Val/Test. Việc chọn lọc đặc trưng (IV/SFS/L1) hoặc giảm chiều (PCA/LDA) giúp loại bỏ nhiễu và cải thiện khả năng tổng quát hóa.

---

## 4. Lộ Trình Thực Hiện Theo Các Mốc Thời Gian

| Mốc | Thời hạn | Nội dung cần hoàn thành | Lưu ý |
| :--- | :--- | :--- | :--- |
| **Mốc 1** | `T0 + 1 tuần` | Đăng ký nhóm (3–4 SV), nhóm trưởng, chọn Đề 2 | Đúng hạn |
| **Mốc 2** | `T0 + 3 tuần` | Nộp **Báo cáo tiến độ (2–3 trang)**: EDA, cách chia dữ liệu, kết quả GD & Perceptron ban đầu, kế hoạch phần còn lại | Không nộp bị trừ `0,5 điểm` Phần I |
| **Mốc 3** | `T0 + 6 tuần` | Nộp **Hồ sơ cuối**: Báo cáo (`.docx` & `.pdf`), Mã nguồn (`.zip` / GitHub private), `README.md`, Slide (tối đa 15 trang) | Muộn trừ `1,0 điểm/ngày` |
| **Mốc 4** | Theo lịch thi | **Bảo vệ trực tiếp:** Trình bày (tối đa 12 phút) + Vấn đáp cá nhân (ít nhất 3 câu hỏi/người) | Mọi thành viên phải có mặt |

---

## 5. Checklist Các Khối Nội Dung Bắt Buộc (Thang 10 – Phần I)

### Khối B1: Bài toán, dữ liệu, EDA & Chia dữ liệu (`1,0 đ`)
- [ ] **B1.1:** Phát biểu bài toán nghiệp vụ (ai dùng, quyết định gì, chi phí sai lầm cụ thể). Chỉ số chính: **ROC-AUC** (kèm **Gini** = `2*AUC - 1`). Chỉ số phụ: **KS, log-loss, Brier, Chi phí (R3)**. Giải thích vì sao không dùng Accuracy (vì ~78% không vỡ nợ).
- [ ] **B1.2:** Mô tả nguồn, giấy phép (`CC BY 4.0`), trích dẫn `[5], [6]`, từ điển dữ liệu đầy đủ.
- [ ] **B1.3:** EDA với ít nhất **4 hình** có nhận xét định lượng; chỉ ra vấn đề dữ liệu (`0, 5, 6` ở `EDUCATION`, `-2, 0` ở `PAY_x`) và cách xử lý.
- [ ] **B1.4:** Chia 60/20/20 phân tầng với `SEED = 2026 + G`, bảng kích thước & tỷ lệ nhãn.

### Khối B2: Cơ sở lý thuyết & Trích dẫn (`0,75 đ`)
- [ ] **B2.1:** Trình bày ngắn gọn, thống nhất ký hiệu, bám sát `[1], [2], [3]` (có trích dẫn số trang/chương, không chép nguyên văn quá 3 dòng).
- [ ] **B2.2:** Tự suy dẫn từng bước ít nhất 1 công thức (ví dụ: $\partial J / \partial z = \hat{y} - y$ với sigmoid + BCE, hoặc nghiệm LDA 2 lớp).

### Khối B3: Tối ưu Gradient Descent – Chương 1 (1,25 điểm)

Tên khối theo [đề bài, trang 6](BCCD_HMNC_004295_DeBai_5De.pdf#page=6). Với Đề 2, áp dụng cho hồi quy logistic trên đặc trưng đã chuẩn hóa và đặc trưng WoE (trang 13); bắt buộc tự cài đặt NumPy.

- [x] **B3.1:** Tự cài đặt GD theo lô, SGD, mini-batch cho **Hồi quy Logistic (+ L2)** trên đặc trưng chuẩn hóa và đặc trưng WoE.
- [x] **B3.2:** Tự cài đặt **Momentum** (khuyến khích thêm *Adam* hoặc *Nesterov* để lấy `+0,25đ` khuyến khích), so sánh số lần cập nhật với GD thường.
- [x] **B3.3:** Thí nghiệm ít nhất 4 giá trị $\eta$ theo thang log (`10^-3, 10^-2, 10^-1, 1`); ảnh hưởng của chuẩn hóa z-score (giải thích bằng số điều kiện / độ cong).
- [x] **B3.4:** Kiểm tra gradient bằng sai phân hữu hạn (sai số tương đối $\le 10^{-6}$ trên `float64`); đối chiếu `scikit-learn` cùng hệ số L2 (chênh chỉ số Val $\le 0,005$).

**Bằng chứng kỹ thuật B3 — 05/12/2026:** 45 thí nghiệm NumPy, 2 đối chứng scikit-learn và 4 kiểm tra gradient; xem README mục 9 và `results/tables/b3_*.csv`. Dấu hoàn thành ở đây xác nhận triển khai/thực nghiệm, còn kiểm tra chéo và đưa diễn giải vào báo cáo học thuật. WoE là bộ bin nền học trên Train, chưa phải thẻ điểm R1.

### Khối B4: Perceptron & Pocket – Chương 2 (`1,0 đ`) *(Bắt buộc tự cài đặt NumPy)*
- [x] **B4.1:** PLA/Pocket NumPy trong `src/perceptron.py`; nhãn `+1` = vỡ nợ, `-1` = không vỡ nợ; $\tilde{x} = (x, 1)$, $\tilde{w} = 0$, cập nhật khi $y \cdot g \le 0$. Pocket mặc định kiểm tra cuối epoch; có chế độ sau từng cập nhật.
- [x] **B4.2:** Đã dùng `scipy.optimize.linprog` xác nhận cặp mẫu Train cùng đặc trưng nhưng trái nhãn làm bài toán không khả thi. Bằng chứng ở `results/b4_separability.json`; không suy diễn chứng minh toán học chỉ từ việc PLA hết epoch.
- [x] **B4.3:** Đã chạy 5 seed `2033…2037`, chuẩn hóa/chưa chuẩn hóa, thứ tự xáo trộn/cố định; có đường lỗi, trung bình ± độ lệch chuẩn và 12 kiểm chứng bất biến theo $\eta$ khi $\tilde{w}_0 = 0$.
- [ ] **B4.4:** So sánh Perceptron với Logistic (B3) và MLP (B5) trên Val; vẽ vùng quyết định 2D.

**Bằng chứng kỹ thuật B4 — 10/12/2026:** `run_b4.py --seed 2033` chạy 24 thí nghiệm chính và 2 mô hình PCA(2), mặc định 100 epoch. Có bảng so sánh Logistic trên cùng Val và vùng quyết định PLA/Pocket; B4.4 còn thiếu MLP. Xem README mục 10, `results/tables/b4_*.csv` và `results/figures/b4_*.png`. Dấu hoàn thành xác nhận triển khai/thực nghiệm, còn cần ghép phân tích vào báo cáo và kiểm tra chéo thành viên. Chưa dùng Test.

### Khối B5: Mạng Neural Nhiều Lớp (MLP) – Chương 3 (`2,0 đ`) *(Bắt buộc tự cài đặt NumPy)*
- [ ] **B5.1:** Tự cài đặt MLP (lan truyền thuận dạng lô, lan truyền ngược BP1–BP4, cập nhật mini-batch), tầng ra `sigmoid + BCE`, ít nhất 2 hàm kích hoạt ẩn (`sigmoid, tanh, ReLU`).
- [ ] **B5.2:** Kiểm tra gradient bằng sai phân hữu hạn trên ít nhất 2 kiến trúc (có 1 kiến trúc $\ge 2$ tầng ẩn), sai số $\le 10^{-6}$.
- [ ] **B5.3:** Thực nghiệm ít nhất 3 cấu hình độ rộng/sâu; so sánh khởi tạo `0`/hằng số với `Xavier/He`.
- [ ] **B5.4:** So sánh SGD mini-batch vs Momentum; chính quy hóa L2 & Early Stopping (khuyến khích Dropout); vẽ learning curve (Train–Val).
- [ ] **B5.5:** Đối chứng với `MLPClassifier` (`scikit-learn`) hoặc `PyTorch`.

### Khối B6: Đặc trưng & Giảm chiều – Chương 4 (`1,5 đ`)
- [ ] Hoàn thành các mục ở **Phần 3** (B6.1–B6.4).
- [ ] **B6.5:** Bảng so sánh cùng mô hình (Logistic & MLP) trên 4 bộ đặc trưng: *(i) gốc, (ii) gốc + mới, (iii) k thành phần chính, (iv) sau chọn đặc trưng*. Nhận xét theo hiện tượng Hughes.

### Khối B7: Tính tay đối chiếu – Phụ lục A (`0,75 đ`)
- [ ] Chọn đúng 6 mẫu từ tập Train (`3` mẫu `+1`, `3` mẫu `-1`, duyệt xen kẽ) bằng đoạn mã `np.random.default_rng(SEED)` quy định ở mục B7, dùng 2 đặc trưng có Fisher lớn nhất (đã z-score). Làm tròn 4 chữ số thập phân, sai khác với mã $\le 10^{-4}$:
  - **B7.1:** 1 bước GD theo lô Logistic ($\eta=0,1$) + 1 epoch PLA.
  - **B7.2:** 1 bước forward & backward mạng `2-2-1` (sigmoid, BCE, $\eta=0,5$) trên mẫu đầu tiên + kiểm chứng 1 đạo hàm bằng sai phân hữu hạn.
  - **B7.3:** PCA trên `6x2` + LDA 2 lớp trên `6x2`.

### Khối B8: Yêu cầu riêng của Đề 2 (`1,0 đ` – mỗi ý `0,25 đ`)
- [ ] **R1 (WoE/IV & Thẻ điểm):** Phân nhóm $\ge 8$ biến (gồm biến tự tạo); bảng WoE/IV; huấn luyện Logistic trên WoE bằng GD tự viết; quy đổi điểm (`PDO = 20`, `600` điểm tại odds `50:1` $\rightarrow$ `Factor ≈ 28,854`, `Offset ≈ 487,12`). Chấm minh họa 3 khách hàng tập Test.
- [ ] **R2 (Độ chính xác xác suất PD):** Áp dụng *Sorting Smoothing Method* của `[5]` ($n=50$) trên tập Test; hồi quy tuyến tính $P_i$ theo PD dự báo (báo cáo $R^2, A, B$ cho Logistic & MLP); vẽ đồ thị phân tán, biểu đồ độ tin cậy (reliability diagram) và điểm Brier. So sánh với kết luận của `[5]` ($R^2 \approx 0,965, A \approx 0, B \approx 1$).
- [ ] **R3 (Chính sách can thiệp theo chi phí):** Chi phí bỏ sót vỡ nợ = `5`, can thiệp nhầm = `1`. So sánh ngưỡng lý thuyết $\tau^* = 1/6$ với ngưỡng tối ưu thực nghiệm trên Val; vẽ đường chiến lược (*tỉ lệ bị can thiệp – tỉ lệ vỡ nợ bị bỏ sót*); báo cáo chi phí trên Test.
- [ ] **R4 (Giải thích & Công bằng):**
  - *(a)* Với 5 khách hàng rủi ro cao nhất tập Test: nêu 3 lý do hàng đầu từ thẻ điểm và so với giải thích từ MLP (gradient $\times$ đầu vào hoặc hoán vị).
  - *(b)* So sánh mô hình có và không dùng `SEX, MARRIAGE, AGE` (AUC, tỉ lệ gắn cờ, tỉ lệ bỏ sót theo nhóm giới tính); thảo luận tính công bằng.

### Khối B9: Đánh giá tổng hợp & Kết luận (`0,5 đ`)
- [ ] **B9.1:** Bảng tổng hợp mọi mô hình trên Test (kèm mô hình cơ sở), khoảng tin cậy 95% bằng **bootstrap ($\ge 1.000$ lần lặp)**.
- [ ] **B9.2:** Phân tích lỗi ($\ge 10$ mẫu dự đoán sai), hạn chế, khuyến nghị triển khai/giám sát (trôi dữ liệu). **Trả lời đủ 4 câu hỏi nghiên cứu** của Đề 2 trong Kết luận.

### Khối B10: Hình thức, Mã nguồn & Tái lập (`0,25 đ`)
- [ ] Báo cáo phần thân `25–35 trang` (khuyến nghị ~30 trang), đúng quy định lề/font/đánh số/dấu phẩy thập phân.
- [ ] Đủ 4 phụ lục: **A** (Tính tay), **B** (Phân công có chữ ký), **C** (Khai báo AI), **D** (Bảng truy vết số liệu).
- [ ] Mã nguồn chạy lại toàn bộ bằng 1 lệnh (`python run_all.py --seed <SEED>`) không quá 60 phút.
