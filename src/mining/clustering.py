from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import davies_bouldin_score
import pandas as pd
import numpy as np

def run_clustering(X_scaled, n_clusters=2):
    # Sử dụng MiniBatchKMeans cho dữ liệu lớn
    model = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=2048, n_init='auto')
    clusters = model.fit_predict(X_scaled)
    
    # Tính DBI trên mẫu 10,000 dòng
    sample_idx = np.random.choice(X_scaled.shape[0], 10000, replace=False)
    X_sample = X_scaled.iloc[sample_idx]
    labels_sample = clusters[sample_idx]
    
    # KIỂM TRA: Chỉ tính DBI nếu có từ 2 cụm trở lên trong mẫu
    if len(np.unique(labels_sample)) > 1:
        dbi = davies_bouldin_score(X_sample, labels_sample)
        print(f"Hoàn thành phân cụm. Davies-Bouldin Index: {dbi:.3f}")
    else:
        dbi = 0.0 # Hoặc np.nan
        print("Cảnh báo: Mẫu chỉ chứa 1 cụm. Không thể tính Davies-Bouldin Index.")
    
    return clusters, dbi