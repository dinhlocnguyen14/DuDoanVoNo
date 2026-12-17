# Công dụng: Đánh giá cuối trên Test bằng mô hình đã khóa.
# Hoạt động: Gọi bộ kiểm tra hash và đánh giá một lần, không huấn luyện lại.

"""Evaluate Test once, only after reviewing the frozen Train/Val models."""
from src.final_evaluation import main

if __name__ == "__main__":
    main()
