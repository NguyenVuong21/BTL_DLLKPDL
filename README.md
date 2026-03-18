# Dự án Khai phá dữ liệu: Phát hiện gian lận thẻ tín dụng

## 1. Cấu trúc thư mục
Tuân thủ cấu trúc chuẩn (Data, Src, Configs, Notebooks, Outputs).

## 2. Hướng dẫn cài đặt & Chạy lại (Reproducibility)
1. Cài đặt thư viện: `pip install -r requirements.txt`
2. Đặt dữ liệu `creditcard.csv` vào thư mục `data/raw/`
3. Chạy toàn bộ luồng xử lý: `python scripts/run_pipeline.py`
4. Xem báo cáo chi tiết tại: `notebooks/05_evaluation_report.ipynb`

## 3. Thành phần chính
- **Data Mining:** Clustering (K-Means) & Association Rules (FP-Growth).
- **Models:** XGBoost & Self-Training (Semi-supervised).
- **Optimization:** Chọn ngưỡng dựa trên chi phí rủi ro ngân hàng.