import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def plot_eda_all(df, output_path=None):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1. Phân phối Class
    sns.countplot(x='Class', data=df, palette='Set2', ax=axes[0, 0])
    axes[0, 0].set_title('1. Phân phối Class (Imbalance cực đoan)')

    # 2. Phân phối Thời gian (KDE Plot)
    df['Hour'] = (df['Time'] // 3600) % 24
    sns.kdeplot(data=df[df['Class']==0], x='Hour', label='Legit', fill=True, color='blue', ax=axes[0, 1])
    sns.kdeplot(data=df[df['Class']==1], x='Hour', label='Fraud', fill=True, color='red', ax=axes[0, 1])
    axes[0, 1].set_title('2. Mật độ giao dịch theo Giờ')
    axes[0, 1].legend()

    # 3. Boxplot Số tiền (Log Scale)
    df['Amount_Log'] = np.log1p(df['Amount'])
    sns.boxplot(x='Class', y='Amount_Log', data=df, palette='Set1', ax=axes[1, 0])
    axes[1, 0].set_title('3. Phân phối Số tiền (Log Scale)')

    # 4. Ma trận tương quan
    cols = ['Time', 'Amount', 'Class']
    sns.heatmap(df[cols].corr(), annot=True, cmap='coolwarm', ax=axes[1, 1])
    axes[1, 1].set_title('4. Ma trận tương quan cơ bản')

    plt.tight_layout()

    # --- PHẦN QUAN TRỌNG NHẤT ĐỂ RA FILE ẢNH ---
    if output_path:
        # Tạo thư mục outputs/figures nếu nó chưa tồn tại
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        # Lưu ảnh với chất lượng cao (dpi=300)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"--- Đã lưu biểu đồ EDA tổng hợp vào {output_path}")
    
    # Nếu chạy trên Script thì nên đóng plot để tránh tốn RAM
    plt.close(fig)

    # Xoá cột tạm để không làm bẩn dữ liệu gốc
    df.drop(columns=['Amount_Log', 'Hour'], inplace=True, errors='ignore')