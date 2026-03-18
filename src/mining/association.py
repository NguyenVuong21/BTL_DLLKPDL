from mlxtend.frequent_patterns import fpgrowth, association_rules
import pandas as pd

def find_association_rules(df_binned, target_col='Is_Fraud'):
    # Chuyển đổi sang dạng One-hot cho FP-Growth
    df_input = pd.get_dummies(df_binned).astype(bool)
    
    freq_items = fpgrowth(df_input, min_support=0.0005, use_colnames=True)
    rules = association_rules(freq_items, metric="lift", min_threshold=1.5)
    
    # Lọc các luật dẫn đến gian lận
    fraud_rules = rules[rules['consequents'].apply(lambda x: target_col in str(x))]
    return fraud_rules.sort_values('lift', ascending=False)