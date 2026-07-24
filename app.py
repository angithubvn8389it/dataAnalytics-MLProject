import streamlit as st
import pandas as pd
import os
import sys
from PIL import Image

# Ensure src is in the path so we can import our modules
base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.append(base_dir)

from src.recommendation import predict_and_recommend

st.set_page_config(page_title="Dashboard Phân khúc khách hàng ngân hàng", page_icon="🏦", layout="wide")

# Inject Custom CSS for Demo Polish
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    h1, h2, h3 {
        color: #1f2937;
    }
    .stButton>button {
        background-color: #3b82f6;
        color: white;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #2563eb;
    }
    .metric-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Hero Section
st.title("🏦 Dashboard Phân khúc khách hàng ngân hàng và Khuyến nghị dịch vụ tài chính")
st.markdown("""
Chào mừng bạn đến với dashboard phân khúc khách hàng tương tác. Công cụ này cung cấp cái nhìn tổng quan về phân tích dữ liệu khám phá, kết quả phân cụm, hiệu suất mô hình phân loại và **Công cụ đề xuất cá nhân hóa** do AI thúc đẩy.
***
""")

# Helper to load images safely
def load_image(img_path):
    if os.path.exists(img_path):
        return Image.open(img_path)
    return None

# Tabs with modern icons
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Tổng quan dữ liệu", 
    "🔍 Phân tích khám phá dữ liệu", 
    "🧩 Kết quả phân cụm", 
    "🤖 Mô hình phân loại", 
    "💡 Công cụ đề xuất"
])

with tab1:
    st.header("📊 Tổng quan tập dữ liệu")
    data_path = os.path.join(base_dir, 'data', 'raw_data', 'creditcardDataset.csv')
    
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        
        # Display high-level metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric(label="Tổng khách hàng", value=f"{df.shape[0]:,}")
        with col2:
            st.metric(label="Đặc trưng thô (cột)", value=df.shape[1])
        with col3:
            st.metric(label="Đặc trưng huấn luyện", value=20, delta="3 đặc trưng bổ sung")
        with col4:
            st.metric(label="Giá trị thiếu", value=df.isnull().sum().sum())
            
        st.markdown("### Xem trước dữ liệu thô")
        st.dataframe(df.head(10), use_container_width=True)
        
        with st.expander("Xem tóm tắt thống kê"):
            st.write(df.describe())
    else:
        st.warning("Không tìm thấy tập dữ liệu. Vui lòng chạy pipeline chính trước.")

with tab2:
    st.header("🔍 Phân tích khám phá dữ liệu")
    
    st.subheader("Phân phối đặc trưng")
    with st.expander("Tại sao cần xem xét phân phối?", expanded=False):
        st.write("Hiểu được sự phân phối của từng đặc trưng giúp chúng ta xác định độ lệch, ngoại lệ và nhu cầu chuẩn hóa dữ liệu trước khi đưa vào mô hình học máy.")
    img_dist = load_image(os.path.join(base_dir, 'figures', 'distributions.png'))
    if img_dist:
        st.image(img_dist, use_container_width=True)

    st.subheader("Biểu đồ hộp các đặc trưng")
    with st.expander("Tại sao cần xem biểu đồ hộp?", expanded=False):
        st.write("Biểu đồ hộp giúp nhận diện trực quan các ngoại lệ và hiểu sự phân tán, các tứ phân vị, và trung vị của dữ liệu, điều này rất quan trọng để phát hiện bất thường.")
    img_box_before = load_image(os.path.join(base_dir, 'figures', 'top5_features_boxplots_before_prep.png'))
    if img_box_before:
        st.image(img_box_before, caption="Biểu đồ hộp đặc trưng (Trước tiền xử lý)", use_container_width=True)
        
    img_box_after = load_image(os.path.join(base_dir, 'figures', 'top5_features_boxplots_after_prep.png'))
    if img_box_after:
        st.image(img_box_after, caption="Biểu đồ hộp đặc trưng (Sau tiền xử lý)", use_container_width=True)
        
    st.subheader("Khối lượng dữ liệu trước và sau tiền xử lý")
    # Explicitly show the dataset counts
    col_num1, col_num2, col_num3 = st.columns(3)
    with col_num1:
        st.metric(label="Dòng trước tiền xử lý", value="8,950")
    with col_num2:
        st.metric(label="Dòng sau tiền xử lý", value="8,950", delta="0 dòng bị bỏ (Đã được điền thay thế)")
    img_data_amt = load_image(os.path.join(base_dir, 'figures', 'data_amount_preprocessing.png'))
    if img_data_amt:
        st.image(img_data_amt, caption="Khối lượng dữ liệu (trước vs sau)", use_container_width=True)
    
    st.subheader("Bản đồ nhiệt tương quan")
    img_corr = load_image(os.path.join(base_dir, 'figures', 'correlation_heatmap.png'))
    if img_corr:
        st.image(img_corr, use_container_width=True)

with tab3:
    st.header("🧩 Kết quả phân cụm (Autoencoder + K-Means)")
    st.markdown("Chúng tôi đã sử dụng **Autoencoder** Học Sâu để nén dữ liệu tài chính đa chiều vào một không gian tiềm ẩn phong phú, sau đó là **phân cụm K-Means**.")
    
    st.subheader("Đánh giá k tối ưu")
    with st.expander("Chúng tôi đã chọn k=4 như thế nào?"):
        st.markdown("Để chứng minh việc chọn `k=4` cụm, chúng tôi đã đánh giá quán tính K-Means (Phương Pháp Khuỷu Tay) và Điểm Silhouette cho k từ 2 đến 10. Bạn có thể thấy 'khuỷu tay' hình thành quanh mức 4, cân bằng sự gắn kết cụm với độ phức tạp.")
    
    col_eval1, col_eval2 = st.columns(2)
    with col_eval1:
        img_elbow = load_image(os.path.join(base_dir, 'figures', 'elbow_method.png'))
        if img_elbow:
            st.image(img_elbow, caption="Phương pháp khuỷu tay (quán tính)", use_container_width=True)
    with col_eval2:
        img_sil_k = load_image(os.path.join(base_dir, 'figures', 'silhouette_vs_k.png'))
        if img_sil_k:
            st.image(img_sil_k, caption="Điểm Silhouette vs k", use_container_width=True)
            
    st.subheader("Phân khúc cuối cùng (k=4)")
    
    st.info("""
    **Hồ sơ cụm doanh nghiệp:**
    - 🟢 **Cụm 0: Khách hàng tiết kiệm** (Chi tiêu vừa phải, nợ thấp)
    - 🔵 **Cụm 1: Khách hàng cao cấp** (Hạn mức cao, mua sắm cực lớn, thanh toán nhiều)
    - 🔴 **Cụm 2: Khách hàng rủi ro cao** (Mua sắm ít, nhưng mang nợ tạm ứng tiền mặt khổng lồ)
    - 🟡 **Cụm 3: Khách hàng thường xuyên** (Số dư gần $0, nhưng thanh toán tích cực)
    """)
    
    col_pca, col_tsne = st.columns(2)
    with col_pca:
        img_pca = load_image(os.path.join(base_dir, 'outputs', 'customer_segments_pca.png'))
        if img_pca:
            st.image(img_pca, caption="2D PCA cụm khách hàng", use_container_width=True)
    with col_tsne:
        img_tsne = load_image(os.path.join(base_dir, 'outputs', 'customer_segments_tsne.png'))
        if img_tsne:
            st.image(img_tsne, caption="2D t-SNE (phân tách tốt hơn)", use_container_width=True)
            

with tab4:
    st.header("🤖 Mô hình phân loại")
    st.markdown("Chúng tôi đã huấn luyện **Rừng Ngẫu Nhiên (Random Forest)** và **Mạng Nơ-ron Sâu (Deep Neural Network)** để phân loại khách hàng mới vào các cụm.")
    
    st.subheader("Đường cong ROC")
    with st.expander("Tại sao AUC lại chính xác là 1.00?"):
        st.info("Các nhãn được sử dụng để huấn luyện các bộ phân loại này được tạo ra bởi thuật toán K-Means trên không gian tiềm ẩn của autoencoder. Vì cả Random Forest và DNN đều là những mô hình có khả năng biểu diễn cao, chúng có thể học hoàn hảo các ranh giới quyết định khác biệt được thiết lập bởi K-Means. Điều này dẫn đến phân loại gần như hoàn hảo (AUC = 1.00) trên tập kiểm tra.")
    
    col1, col2 = st.columns(2)
    with col1:
        img_roc_rf = load_image(os.path.join(base_dir, 'figures', 'roc_curve_rf.png'))
        if img_roc_rf:
            st.image(img_roc_rf, caption="Đường cong ROC Random Forest", use_container_width=True)
    with col2:
        img_roc_dnn = load_image(os.path.join(base_dir, 'figures', 'roc_curve_dnn.png'))
        if img_roc_dnn:
            st.image(img_roc_dnn, caption="Đường cong ROC Deep Neural Network", use_container_width=True)
            
    st.subheader("Ma trận nhầm lẫn")
    st.markdown("Các bản đồ nhiệt này cho thấy chính xác số lượng mẫu kiểm tra được dự đoán đúng so với số lượng bị nhầm với lớp khác.")
    col3, col4 = st.columns(2)
    with col3:
        img_cm_rf = load_image(os.path.join(base_dir, 'figures', 'cm_rf.png'))
        if img_cm_rf:
            st.image(img_cm_rf, caption="Ma trận nhầm lẫn Random Forest", use_container_width=True)
    with col4:
        img_cm_dnn = load_image(os.path.join(base_dir, 'figures', 'cm_dnn.png'))
        if img_cm_dnn:
            st.image(img_cm_dnn, caption="Ma trận nhầm lẫn Deep Neural Network", use_container_width=True)

    img_f1 = load_image(os.path.join(base_dir, 'figures', 'model_vs_f1_score.png'))
    if img_f1:
        st.image(img_f1, caption="So sánh điểm F1", use_container_width=True)
            
    st.subheader("Tầm quan trọng của đặc trưng")
    with st.expander("Đọc thêm về tầm quan trọng của đặc trưng"):
        st.markdown("Bởi vì các mô hình chính của chúng tôi được huấn luyện trên không gian tiềm ẩn đã nén của Autoencoder, nên không dễ giải thích trực tiếp tầm quan trọng của các đặc trưng. Để giải thích đặc trưng ban đầu nào thúc đẩy phân khúc khách hàng, chúng tôi đã huấn luyện một mô hình Random Forest phụ trực tiếp trên các đặc trưng ban đầu đã được chuẩn hóa.")
    
    img_feat_imp = load_image(os.path.join(base_dir, 'figures', 'feature_importances.png'))
    if img_feat_imp:
        st.image(img_feat_imp, caption="Tầm quan trọng của đặc trưng (qua mô hình phụ)", use_container_width=True)
            
    st.subheader("Lịch sử huấn luyện DNN")
    col5, col6 = st.columns(2)
    with col5:
        img_acc = load_image(os.path.join(base_dir, 'figures', 'epoch_vs_accuracy.png'))
        if img_acc:
            st.image(img_acc, caption="Epoch vs độ chính xác", use_container_width=True)
    with col6:
        img_loss = load_image(os.path.join(base_dir, 'figures', 'epoch_vs_loss.png'))
        if img_loss:
            st.image(img_loss, caption="Epoch vs tổn thất (Loss)", use_container_width=True)

with tab5:
    st.header("💡 Công cụ đề xuất dịch vụ tài chính cá nhân hóa")
    st.markdown("Nhập các số liệu tài chính của khách hàng dưới đây để phân loại hồ sơ của họ và nhận các đề xuất dịch vụ ngân hàng phù hợp theo thời gian thực.")
    
    with st.form("recommendation_form"):
        st.subheader("Dữ liệu tài chính của khách hàng")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            balance = st.number_input("Số dư ($)", min_value=0.0, value=1500.0)
            purchases = st.number_input("Mua sắm ($)", min_value=0.0, value=500.0)
            cash_advance = st.number_input("Tạm ứng tiền mặt ($)", min_value=0.0, value=0.0)
        with col_b:
            credit_limit = st.number_input("Hạn mức tín dụng ($)", min_value=0.0, value=5000.0)
            payments = st.number_input("Thanh toán ($)", min_value=0.0, value=1000.0)
            min_payments = st.number_input("Thanh toán tối thiểu ($)", min_value=0.0, value=200.0)
        with col_c:
            tenure = st.number_input("Kỳ hạn (tháng)", min_value=1, max_value=12, value=12)
            prc_full_payment = st.number_input("Tỷ lệ thanh toán đầy đủ (0-1)", min_value=0.0, max_value=1.0, value=0.1)
            
        submitted = st.form_submit_button("Dự đoán hồ sơ & nhận đề xuất", use_container_width=True)
        
    if submitted:
        # Build dictionary of inputs
        input_dict = {
            'BALANCE': balance,
            'PURCHASES': purchases,
            'CASH_ADVANCE': cash_advance,
            'CREDIT_LIMIT': credit_limit,
            'PAYMENTS': payments,
            'MINIMUM_PAYMENTS': min_payments,
            'TENURE': tenure,
            'PRC_FULL_PAYMENT': prc_full_payment
        }
        
        with st.spinner("Đang phân tích dữ liệu khách hàng qua Mạng Nơ-ron Sâu..."):
            try:
                cluster_id, recs = predict_and_recommend(input_dict, base_dir)
                
                # Map ID to name
                cluster_names = {
                    0: "Khách hàng tiềm năng",
                    1: "Khách hàng trung thành",
                    2: "Khách hàng rủi ro cao",
                    3: "Khách hàng VIP"
                }
                
                profile_name = cluster_names.get(cluster_id)
                st.markdown("---")
                st.markdown(f"<h3 style='text-align: center; color: #1E88E5;'>🎉 Hồ sơ dự đoán: {profile_name}</h3>", unsafe_allow_html=True)
                st.markdown(f"<p style='text-align: center; font-size: 1.1em;'>Dựa trên các số liệu được cung cấp, khách hàng này thuộc về <b>Cụm khách hàng số {cluster_id}</b>.</p>", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Separate product and service
                prod_rec = [r for r in recs if "Sản phẩm" in r]
                serv_rec = [r for r in recs if "Dịch vụ" in r]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.info(f"#### 💳 Sản phẩm tài chính được đề xuất bởi ngân hàng\n\n**{prod_rec[0].split('** ')[-1]}**" if prod_rec else "#### 💳 Sản phẩm tài chính được đề xuất\n\nN/A")
                
                with col2:
                    st.success(f"#### 🏦 Dịch vụ tài chính được đề xuất bởi ngân hàng\n\n**{serv_rec[0].split('** ')[-1]}**" if serv_rec else "#### 🏦 Dịch vụ tài chính được đề xuất\n\nN/A")
                    
            except Exception as e:
                st.error(f"Đã xảy ra lỗi: {e}. Vui lòng đảm bảo các mô hình đã được huấn luyện bằng cách chạy `main.py` trước.")
