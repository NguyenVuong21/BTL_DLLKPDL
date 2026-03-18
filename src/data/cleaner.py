def clean_data(df):
    # Loại bỏ trùng lặp
    initial_shape = df.shape
    df = df.drop_duplicates()
    print(f"Đã xóa {initial_shape[0] - df.shape[0]} dòng trùng lặp.")
    return df