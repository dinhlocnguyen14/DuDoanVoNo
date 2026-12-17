# Công dụng: Chạy thí nghiệm hồi quy Logistic thuộc B3.
# Hoạt động: Đọc tham số dòng lệnh và gọi runner so sánh tối ưu, chuẩn hóa và WoE.

"""Run B3 using existing locked data: python run_logistic.py --seed 2033."""

from src.logistic_experiments import main


if __name__ == "__main__":
    main()
