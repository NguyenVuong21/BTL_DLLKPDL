from mlxtend.frequent_patterns import fpgrowth, association_rules
import pandas as pd

def find_association_rules(df_binned, target_col='Is_Fraud'):
    # 1. Chuyển đổi sang One-hot
    df_input = pd.get_dummies(df_binned).astype(bool)
    
    # 2. Hạ min_support xuống 0.0001 để "vét" thêm các luật hiếm
    freq_items = fpgrowth(df_input, min_support=0.0001, use_colnames=True)
    
    # 3. Giảm min_threshold (Lift) xuống 1.0 (Bất cứ sự liên quan nào cũng lấy)
    rules = association_rules(freq_items, metric="lift", min_threshold=1.0)
    
    # 4. Lọc các luật dẫn đến gian lận
    fraud_rules = rules[rules['consequents'].apply(lambda x: target_col in str(x))]
    
    # 5. Nếu vẫn ít luật, hãy lấy thêm các luật có Confidence cao nhất
    return fraud_rules.sort_values('lift', ascending=False)