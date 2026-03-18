import pandas as pd

def load_data(path):
    print(f"Đang tải dữ liệu từ: {path}")
    df = pd.read_csv(path)
    return df