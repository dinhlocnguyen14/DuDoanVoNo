# Công dụng: Chạy thí nghiệm MLP và so sánh đặc trưng.
# Hoạt động: Gọi runner kiểm tra gradient, kiến trúc, khởi tạo, tối ưu và đối chứng.

"""Chạy toàn bộ thí nghiệm B5 (MLP) và B6.5 trên bộ chia đã khóa: python run_mlp.py --seed 2033."""

from src.mlp_experiments import main


if __name__ == "__main__":
    main()
