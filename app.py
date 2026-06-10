import streamlit as st
from exercises import bai1, bai2, bai3, bai4, bai5, bai6, bai7, bai8, bai9, bai10, bai11, bai12

st.set_page_config(page_title="AIDEOM-VN Dashboard", layout="wide")

# CSS for custom theme colors #A4BFDF and #FDD2DB with premium UI/UX
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #A4BFDF 0%, #8BAACF 100%);
        box-shadow: 4px 0 15px rgba(0,0,0,0.05);
    }
    
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }

    /* Target the text inside sidebar */
    [data-testid="stSidebar"] .stMarkdown p {
        color: #f0f4f8 !important;
    }

    /* Hide Streamlit's default radio circles */
    div[role="radiogroup"] > label > div:first-child {
        display: none;
    }

    /* Style the radio labels as beautiful interactive buttons */
    div[role="radiogroup"] > label {
        background: rgba(253, 210, 219, 0.75) !important; /* Hồng dịu hơn (translucent) */
        border-radius: 10px;
        padding: 10px 16px;
        margin-bottom: 10px;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        cursor: pointer;
        border: 1px solid rgba(255,255,255,0.3);
        width: 100%;
        min-height: 56px; /* Để tất cả ô có chiều cao bằng nhau */
        display: flex;
        align-items: center;
        box-sizing: border-box;
    }

    div[role="radiogroup"] > label:hover {
        background: #FDD2DB !important; /* Trở lại hồng đậm hơn một chút khi hover */
        transform: translateX(6px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }

    div[role="radiogroup"] > label p {
        color: #2C3E50 !important; /* Chữ màu đậm để nổi bật trên nền hồng */
        font-weight: 600;
        margin: 0;
        font-size: 15px;
        line-height: 1.3;
    }

    /* Active radio styling */
    div[role="radiogroup"] > label[data-checked="true"] {
        background: #ffffff !important;
        border: 2px solid #FDD2DB;
        box-shadow: 0 6px 20px rgba(0,0,0,0.15);
        transform: scale(1.02);
    }

    div[role="radiogroup"] > label[data-checked="true"] p {
        color: #C2185B !important; /* Chữ hồng đậm thanh lịch khi đang chọn */
        font-weight: 800;
    }

    /* Main content styling */
    .stApp {
        background-color: #F8FAFC;
    }

    h1, h2, h3 {
        color: #2C3E50;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    h1 {
        padding-bottom: 15px;
        border-bottom: 2px solid #edf2f7;
        margin-bottom: 30px;
    }

    /* Policy Info Box */
    div.stInfo {
        background: linear-gradient(135deg, #FDD2DB 0%, #FCE2E8 100%);
        border: none;
        border-left: 6px solid #F6A3B7;
        box-shadow: 0 6px 20px rgba(253,210,219,0.3);
        border-radius: 10px;
        padding: 20px;
    }

    div.stInfo > div {
        color: #2C3E50 !important;
        font-size: 16px;
        line-height: 1.6;
    }
    
    /* Nhan xet Box Styling */
    .nhan-xet-box {
        background: linear-gradient(135deg, #F0F5FA 0%, #E1EAF4 100%);
        border-left: 6px solid #A4BFDF;
        padding: 16px 20px;
        border-radius: 8px;
        margin-top: 15px;
        margin-bottom: 25px;
        color: #2C3E50;
        font-size: 15px;
        box-shadow: 0 4px 15px rgba(164,191,223,0.2);
    }
    
    /* Enhance Dataframes */
    [data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 12px rgba(0,0,0,0.03);
        border: 1px solid #edf2f7;
    }
    </style>
""", unsafe_allow_html=True)

st.sidebar.title("Mô hình AIDEOM-VN")
st.sidebar.markdown("### Bài tập thực hành")

pages = {
    "Bài 1: Hàm sản xuất Cobb-Douglas": bai1,
    "Bài 2: Phân bổ ngân sách LP": bai2,
    "Bài 3: Chỉ số ưu tiên TOPSIS": bai3,
    "Bài 4: Quy hoạch LP Vùng": bai4,
    "Bài 5: Lựa chọn dự án MIP": bai5,
    "Bài 6: Xếp hạng AI TOPSIS": bai6,
    "Bài 7: Tối ưu Pareto NSGA-II": bai7,
    "Bài 8: Tối ưu động": bai8,
    "Bài 9: Mô phỏng lao động": bai9,
    "Bài 10: Quy hoạch ngẫu nhiên": bai10,
    "Bài 11: Q-learning": bai11,
    "Bài 12: Dashboard Tích hợp": bai12
}

selection = st.sidebar.radio("Chọn một bài:", list(pages.keys()))


page_module = pages[selection]
page_module.run()
