from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score, confusion_matrix
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import os

def train_xgb(X_train, y_train):
    scale_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])
    model = XGBClassifier(scale_pos_weight=scale_weight, eval_metric='aucpr', random_state=42)
    model.fit(X_train, y_train)
    return model

def explain_with_shap(model, X_test, output_path=None):
    explainer = shap.TreeExplainer(model)
    # Lấy mẫu để tính toán nhanh hơn
    X_sample = X_test.iloc[:500] if hasattr(X_test, 'iloc') else X_test[:500]
    shap_values = explainer.shap_values(X_sample)
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, bbox_inches='tight')
        print(f"--- Đã lưu biểu đồ SHAP vào {output_path}")
    plt.close()

def save_confusion_matrix(model, X_test, y_test, output_path):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix - XGBoost')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"--- Đã lưu Ma trận nhầm lẫn vào {output_path}")