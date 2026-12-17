# Công dụng: Tạo báo cáo tiến độ PDF ba trang.
# Hoạt động: Ghép thống kê, kết quả mô hình và giới hạn từ các đầu ra thực nghiệm.

"""Three-page technical progress PDF assembled only from computed artifacts."""

from pathlib import Path
import textwrap

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import pandas as pd


def write_progress_pdf(output, tables, hand):
    output = Path(output)
    summary = pd.read_csv(output / "tables/split_summary.csv")
    metrics = tables["model_comparison"]
    b4 = pd.read_csv(output / "tables/b4_experiments.csv")
    path = output / "credit_risk_progress.pdf"

    def page(title, paragraphs):
        fig = Figure(figsize=(8.27, 11.69))
        fig.text(.09, .94, title, fontsize=16, weight="bold")
        ypos = .89
        for paragraph in paragraphs:
            lines = textwrap.wrap(paragraph, width=91) or [""]
            fig.text(.09, ypos, "\n".join(lines), fontsize=10, va="top", linespacing=1.5)
            ypos -= .025 * len(lines) + .025
        return fig, ypos

    with PdfPages(path) as pdf:
        fig, ypos = page("Tiến độ kỹ thuật — Nhóm 07, Đề 2", [
            "Bản bàn giao Người 1, ngày 16/12/2026. Dùng để nhóm kiểm tra và biên soạn báo cáo tiến độ; chưa phải xác nhận nộp bài hay nghiệm thu cuối.",
            "Bài toán: dự báo vỡ nợ tháng kế tiếp và chấm điểm tín dụng. Nguồn: UCI Default of Credit Card Clients, 30.000 khách hàng, 23 biến. Seed=2033; chia phân tầng 60/20/20; giữ ID/thứ tự mẫu và hash bộ chia.",
            "Chỉ số chính ROC-AUC/Gini; bổ sung KS, log-loss, Brier. Chi phí quyết định là 5FN+FP. Test dành cho đánh giá cuối, chưa được dùng trong các bảng này.",
            "Dữ liệu: EDUCATION 0/5/6 gộp thành mã chưa mô tả; MARRIAGE=0 giữ riêng; PAY -2/0 chưa tự gán nghĩa. Biến định danh mã hóa one-hot hoặc WoE. Mọi tham số chuẩn hóa, bin và chọn biến chỉ học trên Train.",
            "EDA đã có biểu đồ phân phối nhãn, biến tiền tệ, trạng thái trả nợ và tương quan; xem results/figures cùng bảng eda_observations.csv. Những quan sát là liên hệ thống kê, không phải nguyên nhân vỡ nợ.",
        ])
        ax = fig.add_axes([.09, max(.12, ypos-.19), .82, .18])
        ax.axis("off")
        table = ax.table(cellText=summary.round(4).astype(str).values, colLabels=summary.columns, loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.6)
        fig.text(.09, .06, "1/3 — Phạm vi: Train/Val; các kết luận Test đang chờ bước khóa chung.", fontsize=9)
        pdf.savefig(fig)

        fig, ypos = page("Kết quả GD, PLA/Pocket và tích hợp", [
            "B3: Logistic NumPy + L2, GD/SGD/mini-batch/Momentum, 45 lần chạy và 2 đối chứng thư viện. B4: "
            f"{len(b4)} lần chạy, 5 seed huấn luyện trên cùng bộ chia, so sánh thứ tự và chuẩn hóa. Pocket lưu nghiệm ít lỗi Train nhất tại ranh giới epoch.",
            "Bảng dưới là Val: cấu hình mô hình và ngưỡng còn chịu ảnh hưởng chọn trên Val. Không dùng bảng này để tuyên bố chất lượng triển khai cuối.",
            f"B7.1: mẫu chọn theo đúng seed, hai biến PAY_0/PAY_2. Một bước GD không L2 làm BCE từ {hand['gd']['loss_before']:.4f} "
            f"xuống {hand['gd']['loss_after']:.4f}; toàn bộ trọng số và từng bước PLA đã đối chiếu trực tiếp với mã mô hình.",
            "Scorecard: PDO=20, 600 điểm tại odds tốt/xấu=50. Tổng offset/intercept và điểm của 10 biến khớp điểm từ logit. "
            "R3 so sánh ngưỡng 1/6 với ngưỡng tối ưu Val; R4 giữ cùng cấu hình cho cặp có/không thuộc tính nhạy cảm.",
        ])
        displayed = metrics[metrics.model.isin(["baseline", "logistic_original", "scorecard", "pla", "pocket", "mlp"])][["model", "roc_auc", "log_loss", "brier"]]
        ax = fig.add_axes([.09, max(.12, ypos-.27), .82, .26])
        ax.axis("off")
        table = ax.table(cellText=displayed.round(4).fillna("—").astype(str).values,
                         colLabels=displayed.columns, loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.7)
        fig.text(.09, .06, "2/3 — PLA/Pocket không xuất Brier/log-loss vì decision score không phải PD.", fontsize=9)
        pdf.savefig(fig)

        fig, _ = page("Bàn giao, giới hạn và việc tiếp theo", [
            "Người 1: đã bổ sung tích hợp PLA/Pocket, Logistic trên bốn bộ đặc trưng, scorecard, chi phí, GD/PLA tính tay, "
            "so sánh công bằng và các bảng tổng hợp. Người 2: tái sử dụng MLP, đặc trưng, PCA/LDA và công cụ phân tích PD hiện có trên main.",
            "Chạy chung: python run_all.py --seed 2033 --full-experiments. Mô hình, tiền xử lý, ngưỡng và hash nằm trong credit_risk_freeze.json / "
            "artifacts/credit_risk_bundle.joblib. Báo cáo chi tiết: credit_risk_report_val.html. Truy vết: tables/artifact_trace.csv.",
            "B6.5 so sánh cùng mô hình trên gốc, gốc+mới, PCA, sau chọn IV; có CI bootstrap và đường học. Thêm đặc trưng không bảo đảm "
            "tăng AUC. Chênh lệch AUC dùng bootstrap ghép cặp, không kết luận chỉ từ CI riêng lẻ.",
            "Cần cả nhóm đọc phần ngoại lệ PAY, kiểm tra chéo kết quả và chốt mô hình/ngưỡng trước khi chạy Test đúng một giai đoạn. "
            "Luồng run_final_evaluation.py chỉ đánh giá bundle đã khóa; không fit/chọn ngưỡng trên Test.",
            "Còn hồ sơ chung: đối chiếu chương/trang tài liệu đã đọc, biên soạn báo cáo học thuật 25–35 trang, phụ lục tính tay, "
            "phân công có chữ ký, khai báo AI, truy vết số liệu và slide. Ngày T0 chưa được xác nhận nên chưa đánh giá đúng/chậm hạn.",
            "Giới hạn: dữ liệu một ngân hàng tại Đài Loan năm 2005; CI điều kiện theo bộ chia; liên hệ đặc trưng không phải nhân quả. "
            "Cần kiểm chứng môi trường độc lập và thảo luận giám sát dữ liệu/hiệu chỉnh xác suất/công bằng trước triển khai.",
            "AI hỗ trợ tích hợp, kiểm thử và soạn tài liệu kỹ thuật trong lần cập nhật này. Thành viên phải đọc, kiểm chứng và tự giải thích; "
            "không dùng bản PDF này thay xác nhận cá nhân hoặc khai báo Phụ lục C.",
        ])
        fig.text(.09, .06, "3/3 — Bản tiến độ kỹ thuật; chưa thực hiện đánh giá Test.", fontsize=9)
        pdf.savefig(fig)
    return path
