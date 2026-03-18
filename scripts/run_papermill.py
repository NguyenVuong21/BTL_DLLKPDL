import papermill as pm
import os

# 1. Tạo thư mục chứa báo cáo đầu ra nếu chưa có
output_dir = 'outputs/reports'
os.makedirs(output_dir, exist_ok=True)

# 2. Cấu hình file vào và file ra
input_nb = 'notebooks/01_main_pipeline.ipynb'
output_nb = os.path.join(output_dir, 'executed_report.ipynb')

print(f" Đang thực thi Notebook: {input_nb} ...")

try:
    # 3. Chạy Notebook
    pm.execute_notebook(
        input_nb,
        output_nb,
        parameters=None # Bạn có thể truyền params từ yaml vào đây nếu muốn
    )
    print(f" Đã xuất báo cáo thực thi tại: {output_nb}")
    print(" Kiểm tra thư mục 'outputs/figures' để xem các biểu đồ vừa sinh ra.")
except Exception as e:
    print(f" Lỗi khi thực thi Papermill: {e}")