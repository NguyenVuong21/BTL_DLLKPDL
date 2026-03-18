import sys
import os
import yaml

# 1. Giúp script nhìn thấy thư mục gốc để import src
sys.path.append(os.path.abspath('.'))

from src.data.loader import load_data
from src.data.cleaner import clean_data
from src.features.builder import preprocess_pipeline
from src.models.supervised import train_xgb, explain_with_shap, save_confusion_matrix
from src.models.semi_supervised import compare_semi_vs_supervised
from src.visualization.plots import plot_eda_all # QUAN TRỌNG: Thêm dòng này

def main():
    # 2. Đọc cấu hình từ configs/params.yaml
    with open('configs/params.yaml', 'r') as f:
        config = yaml.safe_load(f)

    print(" BẮT ĐẦU CHẠY PIPELINE TỰ ĐỘNG...")

    # 3. Load và Làm sạch dữ liệu
    print("- Bước 1: Đang tải và làm sạch dữ liệu...")
    df = load_data(config['paths']['raw_path'])
    df = clean_data(df)

    # --- BỔ SUNG: XUẤT BIỂU ĐỒ EDA TỔNG HỢP ---
    print("- Bước 1b: Đang xuất biểu đồ EDA tổng hợp...")
    plot_eda_all(df, output_path="outputs/figures/eda_plots.png")

    # 4. Tiền xử lý và Chia tập dữ liệu
    print("- Bước 2: Đang thực hiện Feature Engineering...")
    X_train, X_test, y_train, y_test = preprocess_pipeline(df)

    # Bước 3: Huấn luyện và Lưu ảnh mô hình
    print("- Bước 3: Đang huấn luyện mô hình và xuất biểu đồ đánh giá...")
    model = train_xgb(X_train, y_train)
    
    # Lưu SHAP Summary
    explain_with_shap(model, X_test, output_path="outputs/figures/shap_summary.png")
    
    # Lưu Ma trận nhầm lẫn
    save_confusion_matrix(model, X_test, y_test, "outputs/figures/confusion_matrix.png")

    # 6. Chạy Bán giám sát (Nếu cần đánh giá nhanh)
    print("- Bước 4: Đang kiểm tra Học bán giám sát...")
    ratios = config['semi_supervised']['ratios']
    compare_semi_vs_supervised(X_train, y_train, X_test, y_test, ratios)

    print("\n PIPELINE HOÀN THÀNH THÀNH CÔNG!")
    print("Kết quả chi tiết vui lòng xem tại các Notebook hoặc thư mục 'outputs/figures/'.")

if __name__ == "__main__":
    main()