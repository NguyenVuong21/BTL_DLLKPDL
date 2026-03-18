from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import davies_bouldin_score
import pandas as pd
import numpy as np

def run_clustering(X_scaled, n_clusters=2):
    model = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=2048)
    clusters = model.fit_predict(X_scaled)
    
    # Tính DBI trên mẫu 10,000 dòng để nhanh
    sample_idx = np.random.choice(X_scaled.shape[0], 10000, replace=False)
    dbi = davies_bouldin_score(X_scaled.iloc[sample_idx], clusters[sample_idx])
    
    print(f"Hoàn thành phân cụm. Davies-Bouldin Index: {dbi:.3f}")
    return clusters, dbi