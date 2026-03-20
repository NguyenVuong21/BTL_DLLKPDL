import streamlit as st
import pandas as pd
import joblib
import os
import time

# --- CẤU HÌNH GIAO DIỆN MỞ RỘNG ---
st.set_page_config(page_title="Hệ thống Cảnh báo Gian lận", page_icon="🛡️", layout="wide")

# Custom CSS cho app nhìn "Pro" hơn
st.markdown("""
    <style>
    .main {background-color: #f4f6f9;}
    h1 {color: #1e3d59;}
    .stMetric {background-color: white; padding: 15px; border-radius: 10px; box-shadow: 2px 2px 10px rgba(0,0,0,0.05);}
    </style>
""", unsafe_allow_html=True)

# --- THANH ĐIỀU HƯỚNG BÊN TRÁI (SIDEBAR) ---
st.sidebar.title(" Bảng Điều Khiển")
st.sidebar.markdown("Tải lên dữ liệu và cấu hình hệ thống AI.")

model_path = os.path.join("outputs", "models", "xgb_fraud_model.pkl")

@st.cache_resource
def load_model():
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

if model is None:
    st.sidebar.error(" Chưa nạp được mô hình.")
    st.error("Chưa tìm thấy mô hình! Hãy quay lại Notebook Bước 5.5 và lưu mô hình.")
else:
    st.sidebar.success(" Mô hình AI đã sẵn sàng")
    
    # 🌟 Tính năng mới: Thanh trượt thay đổi ngưỡng
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Cấu hình AI:**")
    threshold = st.sidebar.slider("Ngưỡng cảnh báo rủi ro", min_value=0.1, max_value=0.9, value=0.5, step=0.1, help="Ngưỡng càng thấp, AI bắt càng gắt (có thể bắt nhầm). Ngưỡng càng cao, AI chỉ bắt khi cực kỳ chắc chắn.")
    
    # Upload file
    st.sidebar.markdown("---")
    uploaded_file = st.sidebar.file_uploader("📂 Tải lên file giao dịch (.csv)", type=["csv"])

    # --- KHU VỰC CHÍNH (MAIN DASHBOARD) ---
    st.title(" Trung Tâm Giám Sát Gian Lận Thẻ Tín Dụng")
    st.markdown("Hệ thống phân tích tự động dựa trên công nghệ **Machine Learning (XGBoost)**.")
    st.divider()

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        X_test = df.drop(columns=['Class']) if 'Class' in df.columns else df.copy()
            
        with st.spinner(' AI đang quét chuyên sâu các luồng giao dịch...'):
            time.sleep(1) # Tạo cảm giác AI đang xử lý
            
            # Dự đoán
            probs = model.predict_proba(X_test)[:, 1]
            # Áp dụng ngưỡng tùy chỉnh từ thanh trượt
            predictions = (probs >= threshold).astype(int)
            
            # Gắn kết quả
            df_show = df.copy()
            df_show['Xác suất (%)'] = (probs * 100).round(2)
            df_show['Cảnh báo'] = ["🚨 GIAN LẬN" if p == 1 else "✅ Hợp lệ" for p in predictions]
            
            total_count = len(df)
            fraud_count = sum(predictions)
            fraud_rate = (fraud_count / total_count) * 100

            #  Tính năng mới: Các thẻ chỉ số thống kê
            col1, col2, col3 = st.columns(3)
            col1.metric("Tổng số giao dịch", f"{total_count:,}")
            col2.metric("Phát hiện Gian lận", f"{fraud_count:,} vụ", delta="Nguy hiểm" if fraud_count > 0 else "An toàn", delta_color="inverse")
            col3.metric("Tỷ lệ rủi ro", f"{fraud_rate:.2f}%")
            
            st.markdown("---")

            if fraud_count > 0:
                st.error(f"⚠️ CẢNH BÁO ĐỎ: Phát hiện {fraud_count} giao dịch có dấu hiệu tội phạm tài chính!")
                
                # Sắp xếp để các ca nguy hiểm nhất lên đầu
                fraud_cases = df_show[df_show['Cảnh báo'] == "🚨 GIAN LẬN"].sort_values(by='Xác suất (%)', ascending=False)
                
                col_btn, col_text = st.columns([1, 4])
                with col_btn:
                    #  Tính năng mới: Nút xuất file báo cáo
                    csv_data = fraud_cases.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Tải Báo cáo (CSV)", data=csv_data, file_name='canh_bao_gian_lan.csv', mime='text/csv')
                
                with col_text:
                    st.markdown("*(Hiển thị tối đa 100 giao dịch rủi ro cao nhất để tránh quá tải trình duyệt)*")
                
                st.dataframe(
                    fraud_cases.head(100).style.map(
                        lambda x: 'background-color: #ffcccc; color: #cc0000; font-weight: bold;' if x == '🚨 GIAN LẬN' else '', 
                        subset=['Cảnh báo']
                    ), 
                    use_container_width=True
                )
            else:
                st.success("🎉 Tình trạng mạng lưới an toàn! Không có giao dịch nào vượt qua ngưỡng rủi ro.")
                st.dataframe(df_show.head(100), use_container_width=True)
    else:
        st.info(" Hãy sử dụng thanh điều khiển bên trái để tải lên dữ liệu giao dịch cần kiểm tra.")