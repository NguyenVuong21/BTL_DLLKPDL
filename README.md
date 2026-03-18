# Dự án Khai phá dữ liệu: Phát hiện gian lận thẻ tín dụng

## 1. Cấu trúc thư mục
Tuân thủ cấu trúc chuẩn (Data, Src, Configs, Notebooks, Outputs).
- `data/`: Chứa dữ liệu gốc và dữ liệu sau xử lý.
- `src/`: Mã nguồn các module xử lý, khai phá và mô hình.
- `notebooks/`: Các file báo cáo phân tích theo trình tự 01 -> 05.
- `scripts/`: Chứa file thực thi pipeline tự động và báo cáo papermill.

## 2. Hướng dẫn cài đặt & Chạy lại (Reproducibility)
1. **Cài đặt thư viện:** `pip install -r requirements.txt`
2. **Chuẩn bị dữ liệu:**
   - Tải dữ liệu tại: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
   - Đặt file `creditcard.csv` vào thư mục `data/raw/`
3. **Chạy toàn bộ luồng xử lý (Script):** `python scripts/run_pipeline.py`
4. **Chạy xuất báo cáo tự động (Papermill):**
   `python scripts/run_papermill.py`
5. **Xem báo cáo chi tiết tại:** `notebooks/01_main_pipeline.ipynb` (hoặc các file tương ứng trong `outputs/reports/`)

## 3. Thành phần chính
- **Data Mining:** Clustering (K-Means) & Association Rules (FP-Growth).
- **Models:** XGBoost & Self-Training (Semi-supervised).
- **Interpretability:** Giải thích mô hình bằng SHAP values.
- **Optimization:** Chọn ngưỡng cắt (Threshold) tối ưu dựa trên bài toán chi phí rủi ro ngân hàng.