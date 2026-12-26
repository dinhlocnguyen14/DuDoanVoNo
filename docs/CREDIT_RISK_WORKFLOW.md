<!-- Công dụng: hướng dẫn chạy và kiểm chứng luồng đánh giá rủi ro tín dụng.
Hoạt động: mô tả các khối, lệnh chạy, đầu ra và điều kiện chốt mô hình trước Test. -->
# Quy trình thực nghiệm rủi ro tín dụng — Nhóm 07, Đề 2

Cập nhật ngày 16/12/2026. Nền đối chiếu: `main` tại `016c319`. PLA/Pocket được
tích hợp từ nhánh của Lộc `PLA/Pocket`, commit `2dc803f`; giữ giao diện
mô hình trên main; mô-đun thí nghiệm hiện dùng tên theo chức năng.
MLP/đặc trưng/phân tích PD tái sử dụng phần của Hiếu.

## Phạm vi đã triển khai

| Khối | Bàn giao | Đường dẫn |
|---|---|---|
| B1/B3 | Giữ dữ liệu/EDA, split khóa và Logistic NumPy; tích hợp vào lệnh chung | `run_all.py`, `src/logistic_experiments.py` |
| B4 | PLA/Pocket, 5 seed, chuẩn hóa/thứ tự, kiểm tra bất biến learning rate, khả tách; so sánh Logistic/MLP và vùng quyết định cùng PCA(2) | `src/perceptron.py`, `src/perceptron_experiments.py` |
| B6.5 tuyến tính | Logistic trên đúng 4 ma trận như MLP; CI AUC 1.000 bootstrap và đường học Train/Val | `src/linear_features.py`, `tables/b65_all_models.csv` |
| B7.1 | 6 mẫu xen kẽ, 2 biến Fisher lớn nhất; một bước GD và một epoch PLA; đối chiếu mã | `src/hand_calc.py`, `b7_1_verification.json` |
| R1 | Logistic GD trên 10 biến WoE; ghép bin số theo Train để WoE đơn điệu; bảng điểm và đối chiếu tổng điểm | `src/scorecard.py`, `tables/r1_scorecard_points.csv` |
| R2 phối hợp | Dùng module Người 2 đánh giá PD cho Logistic/scorecard/MLP | `tables/r2_pd_val.csv`, `figures/r2_pd_val.png` |
| R3 | Chọn ngưỡng tối ưu Val, so với 1/6; đường chiến lược, chi phí, lưu ngưỡng để đánh giá cuối | `tables/r3_costs_val.csv` |
| R4 | Logistic và MLP có/không SEX/MARRIAGE/AGE; AUC, gắn cờ, bỏ sót theo SEX; giải thích cùng 5 khách hàng | `tables/r4_groups_val.csv`, `tables/r4_*reasons_val.csv` |
| B9 | Bảng so sánh, baseline, CI và chênh lệch AUC bootstrap ghép cặp; 10 lỗi/mô hình khi đủ mẫu | `tables/model_comparison_val.csv`, `tables/error_analysis_val.csv` |
| B10 | Lệnh chạy chung, mô hình/tiền xử lý được lưu, hash cấu hình/mã, bảng truy vết và báo cáo HTML | `credit_risk_freeze.json`, `credit_risk_report_val.html` |

Các đường dẫn kết quả trong bảng nằm dưới `results/`. `results/final/` chỉ xuất
hiện khi chủ động thực hiện bước Test. Kết quả Val không thay kết quả Test được đề
yêu cầu ở R1–R4/B9. Báo cáo HTML là tài liệu kỹ thuật để kiểm tra và ghép bài;
không phải báo cáo học thuật cuối 25–35 trang.

`results/credit_risk_progress.pdf` là bản tiến độ kỹ thuật 3 trang, có số liệu dữ liệu,
GD/PLA/MLP và việc còn lại; nhóm cần đọc và biên soạn trước khi nộp. Các báo cáo
sinh tự động được bỏ qua bởi Git, giống bảng/hình và mô hình; tạo lại bằng lệnh chung.

## Chạy lại

Môi trường Python và phiên bản thư viện theo `requirements-lock.txt`. Nếu dùng giao
diện hoặc chạy toàn bộ kiểm thử, cài thêm `requirements-ui-lock.txt`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-ui-lock.txt
.\.venv\Scripts\python.exe run_all.py --seed 2033 --full-experiments
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Lệnh chung chạy dữ liệu/EDA → B3 → B5/B6.5 → B4 → bàn giao Người 1. Không đọc Test
để huấn luyện, chọn mô hình hoặc chọn ngưỡng. Bước chuẩn bị ban đầu tạo/lưu Test
đúng quy tắc chia tập. Thời gian chạy không gồm tải dữ liệu được ghi trong metadata.

Khi đã có dữ liệu và đầu ra B3, có thể chạy các bước bổ sung:

```powershell
.\.venv\Scripts\python.exe run_mlp.py --seed 2033
.\.venv\Scripts\python.exe run_perceptron.py --seed 2033
.\.venv\Scripts\python.exe run_credit_risk.py --seed 2033
```

`run_credit_risk` cần B4 và B5 đã chạy; kiểm tra ID/thứ tự mẫu, danh tính bộ chia,
dự đoán từ trọng số và parity của bốn bộ đặc trưng trước khi tổng hợp.

## Quy ước và giới hạn cần diễn giải

- Logistic B6.5 dùng cùng cấu hình Momentum, learning rate 0,1, L2 0,001, 500 epoch
  trên cả bốn bộ. Đây là so sánh biểu diễn cố định, không phải tìm siêu tham số tốt
  nhất riêng cho mỗi bộ. Ma trận đầu vào được đối chiếu trực tiếp với runner MLP.
- Scorecard dùng GD, learning rate 0,1, L2 0,001, 1.000 epoch. `max_epochs` không
  đồng nghĩa hội tụ. Đường học và gradient có trong thí nghiệm `CREDIT_scorecard`.
- Bin số được ghép liền kề theo số đếm Train cho đến khi WoE đơn điệu. Thử hai
  chiều, giữ chiều còn nhiều bin hơn; hòa chọn tăng. Không dùng Val để chọn bin.
  EDUCATION là định danh. PAY giữ riêng các mã vì ý nghĩa -2/0 chưa được xác nhận;
  ngoại lệ thứ tự được ghi rõ trong `r1_bin_checks.csv`, không gán nghĩa tùy ý.
- Điểm gốc chứa toàn bộ offset/intercept; mỗi biến đóng góp `-Factor*w_j*WoE_j`.
  Bin chưa thấy nhận WoE=0 (đóng góp 0). Báo cáo dùng điểm thực chưa làm tròn để
  kiểm tra đẳng thức; chỉ làm tròn ở phần trình bày.
- Pocket mặc định giữ nghiệm tốt nhất tại cuối mỗi epoch, không phải sau từng
  cập nhật. Có `--pocket-check update` để kiểm tra từng cập nhật, chi phí cao hơn.
- Vùng quyết định là mô hình huấn luyện riêng trên PCA(2) học từ toàn Train;
  không phải lát cắt của mô hình 87 chiều. Chỉ các điểm hiển thị được lấy mẫu.
- R4 dùng cùng cấu hình cho cặp có/không biến nhạy cảm. Ngưỡng chung 1/6 giúp
  so sánh ở cùng chính sách; ngưỡng riêng tối ưu Val được báo cáo tách biệt.
  Nhóm giới tính chỉ là các mã của dữ liệu; bỏ biến nhạy cảm không loại bỏ proxy.
- Top 5 lấy theo PD scorecard; giải thích MLP dùng đúng các ID ấy. Các thành phần
  MLP được xếp theo độ lớn tuyệt đối và có dấu tăng/giảm rủi ro. Đây là đóng góp
  mô hình, không phải quan hệ nhân quả.
- Bootstrap phân tầng giữ số mẫu từng lớp. CI điều kiện theo mô hình/bộ chia;
  CI cho chênh lệch dùng cùng mẫu bootstrap. Với Val đã dùng chọn mô hình, chưa
  nên gọi đây là kết luận tổng quát cuối hay kiểm định khẳng định.
- Phân nhóm lỗi dựa vào nhãn dự đoán sai và trạng thái PAY quan sát được; cần
  người viết báo cáo xem từng trường hợp, không coi nhãn nhóm là nguyên nhân.

## B2 — cơ sở toán cho phần Người 1

Với `z_i = x_iᵀw+b`, `p_i = sigmoid(z_i)`, loss trung bình:

`J = mean(log(1+exp(z_i)) - y_i*z_i) + λ||w||²/2`.

Từ `d log(1+exp(z))/dz = exp(z)/(1+exp(z)) = p`, suy ra
`dℓ_i/dz_i = p_i-y_i`. Theo quy tắc dây chuyền:

`∇wJ = Xᵀ(p-y)/n + λw`, `∂J/∂b = mean(p-y)`.

Không phạt bias. GD dùng toàn bộ Train; SGD dùng một mẫu; mini-batch dùng một lô
kể cả lô cuối thiếu mẫu. Momentum: `v_t=βv_(t-1)+g_t`,
`θ_(t+1)=θ_t-ηv_t`. Cùng η/khởi tạo/ngân sách cập nhật mới so sánh hội tụ trực tiếp.
Ma trận Hessian Logistic là `X̃ᵀdiag(p(1-p))X̃/n` cộng L2 cho các trọng số;
chuẩn hóa thay đổi độ cong và giúp các hướng cập nhật bớt chênh lệch.

PLA dùng nhãn ±1 và `x̃=(x,1)`. Khi `y*x̃ᵀw̃<=0`, cập nhật
`w̃←w̃+η*y*x̃`. Nếu khởi tạo 0 và giữ cùng thứ tự, η>0 chỉ nhân toàn bộ trọng số
bởi η, nên đường cập nhật và dấu dự đoán không đổi trong số học chính xác.
Không hội tụ sau số epoch hữu hạn không tự chứng minh dữ liệu không khả tách;
runner dùng chứng cứ cặp đầu vào trùng/nhãn trái dấu hoặc bài toán LP và ghi rõ
khi solver chưa kết luận. Pocket giảm phụ thuộc vào nghiệm cuối trên dữ liệu
không khả tách bằng cách giữ nghiệm có ít lỗi Train nhất.

WoE dùng `ln(p_good_bin/p_bad_bin)` với smoothing 0,5. IV cộng
`(p_good_bin-p_bad_bin)*WoE_bin`. Mô hình dự đoán PD có
`ln(odds_good/bad)=-z`, nên:

`Factor=20/ln(2)`, `Offset=600-Factor*ln(50)`,
`Score=Offset-Factor*(b+Σw_j*WoE_j)`.

Chi phí kỳ vọng nếu can thiệp là `1*(1-p)`; nếu không can thiệp là `5*p`.
Chọn can thiệp khi `1-p<=5*p`, tức `p>=1/6`. Kết quả này giả định p là xác suất
được hiệu chỉnh tốt. Ngưỡng thực nghiệm tối thiểu hóa `5FN+FP` chỉ trên Val;
hòa chọn ít can thiệp hơn. Không chọn lại ngưỡng bằng nhãn Test.

Tính tay B7.1 dùng BCE không L2, w/b=0, η=0,1 và đúng 6 mẫu theo đề;
PLA η=1, không xáo trộn. JSON lưu số chính xác; phụ lục trình bày 4 chữ số thập phân.

## Trích dẫn, kiểm tra chéo và việc nhóm cần chốt

Căn cứ yêu cầu: đề bài PDF trang 6–9, 13–15; danh mục tài liệu ở trang 25.
Các công thức trên được suy dẫn và đối chiếu mã. Nhóm cần bổ sung chương/trang
đã thực sự đọc ở [1] Đinh Mạnh Tường (2015), [2] Fukunaga (1990), [3] Boyd &
Vandenberghe (2004); không ghi giả số trang hoặc xác nhận đã đọc.
Mốc R²≈0,965 của [5] Yeh & Lien (2009) được lấy từ đề, chưa phải tái lập bài báo.

Phần ký tên phân công, khai báo AI, xác nhận kiểm tra chéo, lịch bảo vệ và ngày T0
phải do nhóm cung cấp/xác nhận. Lần bổ sung này có AI hỗ trợ tích hợp mã, công thức,
kiểm thử và tài liệu kỹ thuật; cần ghi vào Phụ lục C và từng người tự kiểm chứng,
giải thích được phần phụ trách. Không dùng tài liệu này để thay xác nhận cá nhân.

## Bước Test sau khi cả nhóm chốt

Kiểm tra `credit_risk_report_val.html` và `credit_risk_freeze.json`, đặc biệt danh sách
mô hình, cấu hình, ngưỡng và phần ngoại lệ WoE. Nếu thay mã/mô hình, chạy lại
Train/Val trước khi mở Test. Khi cả nhóm đã chốt:

```powershell
.\.venv\Scripts\python.exe run_final_evaluation.py --confirm-frozen
```

Bước này kiểm tra hash mã, bundle và bộ chia; không gọi fit hay chọn ngưỡng.
Nó tạo marker độc quyền trong `data/processed/final_test_evaluation.json` và xuất
R1 ba khách hàng Test, R2, R3 cả hai ngưỡng, R4, B9, báo cáo vào `results/final/`.
Nếu lỗi sau khi mở Test, marker được giữ để tránh vô tình xem Test rồi chọn lại
mô hình; cần kiểm tra nguyên nhân và khôi phục đánh giá của chính bundle đã khóa.
Các runner bàn giao từ chối huấn luyện lại khi marker đã tồn tại.

Chưa thực hiện bước Test chỉ để hoàn thành bàn giao Người 1. Nghiệm thu cuối còn
cần nhóm kiểm tra chéo, báo cáo học thuật chung, phụ lục có chữ ký, slide và chạy
trên môi trường độc lập.

## Kết quả kiểm chứng ngày 16/12/2026

- **84/84 kiểm thử đạt, không bỏ qua.** Bao gồm kiểm tra gradient, PLA/Pocket,
  thẻ điểm, tính tay, các đầu ra thực nghiệm, giao diện/xuất báo cáo, chống thay
  đổi mô hình/ngưỡng và chống đánh giá Test lặp lại. Bằng chứng:
  `results/credit_risk_test_results.json`.
- Luồng đầy đủ `run_all.py --seed 2033 --full-experiments` chạy trong **533,84 giây**,
  khoảng 8,9 phút, không gồm tải dữ liệu. Sau đó đã sửa hai lỗi hợp đồng xuất dữ
  liệu (trùng tệp baseline và thiếu Val loss của scorecard), chạy lại riêng phần
  Người 1 trong **82,42 giây**, rồi chạy toàn bộ kiểm thử thành công.
- Giao diện đọc đủ **81 thí nghiệm**; tệp baseline gốc được giữ nguyên. Log đọc
  CSV xác nhận không đọc `test.csv` trong pipeline phát triển.
- Chỉ số của **11 mô hình** khớp giữa các lần chạy ở sai số tuyệt đối `1e-12`;
  **482 mục truy vết** đều tồn tại, không trùng đường dẫn. Hash mã/bundle đã kiểm
  tra lại. Xem `results/credit_risk_reproducibility_check.json` và
  `results/credit_risk_read_audit.json`.
- PDF tiến độ đủ 3 trang, đã đọc lại và kiểm tra bố cục. Đây là kiểm chứng trên
  cùng máy, chưa thay xác nhận chạy trên máy khác/Colab của nhóm.
