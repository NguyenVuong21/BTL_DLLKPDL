import numpy as np
from sklearn.semi_supervised import SelfTrainingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score

def compare_semi_vs_supervised(X_train, y_train, X_test, y_test, ratios, random_seed=42):
    base_clf = XGBClassifier(scale_pos_weight=50, eval_metric='aucpr', random_state=random_seed)
    self_training_clf = SelfTrainingClassifier(base_clf, threshold=0.9, max_iter=10)
    
    results = {'supervised': [], 'semi': []}
    
    for ratio in ratios:
        y_masked = np.copy(y_train)
        # Sử dụng Generator mới của Numpy để tránh lỗi member
        rng = np.random.default_rng(random_seed)
        unlabeled_mask = rng.random(len(y_train)) > ratio
        y_masked[unlabeled_mask] = -1
        
        # 1. Supervised
        mask_labeled = (y_masked != -1)
        base_clf.fit(X_train[mask_labeled], y_masked[mask_labeled])
        y_proba_sup = base_clf.predict_proba(X_test)[:, 1]
        results['supervised'].append(average_precision_score(y_test, y_proba_sup))
        
        # 2. Semi-supervised
        self_training_clf.fit(X_train, y_masked)
        y_proba_semi = self_training_clf.predict_proba(X_test)[:, 1]
        results['semi'].append(average_precision_score(y_test, y_proba_semi))
        
        print(f"Đã tính toán xong mốc {int(ratio*100)}% nhãn...")
        
    return results