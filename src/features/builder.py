from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import pandas as pd

def preprocess_pipeline(df, test_size=0.2, random_seed=42):
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Chia tập Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_seed
    )
    
    # Chuẩn hóa (Scaling)
    scaler = RobustScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    return X_train_scaled, X_test_scaled, y_train, y_test

def create_bins_for_mining(X_train_input, y_train_input):
    # Tạo bản sao từ X_train (đã chia) thay vì dùng df gốc
    df_bins = X_train_input.copy()
    
    # Tính toán giờ từ cột Time
    df_bins['Hour'] = (df_bins['Time'] // 3600) % 24
    
    # Chia nhóm thời gian
    df_bins['Time_Bin'] = pd.cut(df_bins['Hour'], bins=[-1, 6, 12, 18, 24], 
                                 labels=['Night', 'Morning', 'Afternoon', 'Evening'])
    
    # Chia nhóm số tiền
    df_bins['Amount_Bin'] = pd.qcut(df_bins['Amount'], q=5, 
                                    labels=['V_Low', 'Low', 'Med', 'High', 'V_High'], 
                                    duplicates='drop')
    
    # Gán nhãn y_train (Lúc này độ dài sẽ khớp hoàn toàn: 226,980 dòng)
    df_bins['Is_Fraud'] = y_train_input.values
    
    return df_bins[['Time_Bin', 'Amount_Bin', 'Is_Fraud']]