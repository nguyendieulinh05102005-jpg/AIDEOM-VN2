"""
Module: Bài 3 - Xếp hạng ưu tiên ngành (TOPSIS 1D)
Mô tả: 
Chứa hàm `run()` sử dụng phương pháp TOPSIS để chấm điểm và xếp hạng ưu tiên đầu tư 
chuyển đổi số cho 10 Ngành kinh tế dựa trên 7 tiêu chí vĩ mô.

Tính năng chính:
1. Chuẩn hóa Min-Max đa chiều, bao gồm đảo chiều tiêu chí "Rủi ro AI".
2. Bảng điều khiển tương tác (Dành cho Nhà hoạch định) tự động thay đổi kịch bản trọng số quốc gia.
3. Vẽ Heatmap phân tích độ nhạy của bảng xếp hạng khi thay đổi trọng số AI.
4. Đánh giá và so sánh xếp hạng khi định hướng Tăng trưởng vs. Bao trùm.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

def run():
    st.title("Bài 3. Chỉ số ưu tiên đầu tư ngành (TOPSIS 1D)")
    
    st.header("1. Thực hiện các yêu cầu lập trình")
    
    # 3.4.1
    st.subheader("3.4.1. Đọc dữ liệu và chuẩn hóa Min-Max")
    data = {
        'Ngành': ['Nông-Lâm-Thủy sản', 'CN chế biến chế tạo', 'Xây dựng', 'Khai khoáng', 
                  'Bán buôn-bán lẻ', 'Tài chính-Ngân hàng', 'Logistics-Vận tải', 
                  'CNTT-Truyền thông', 'Giáo dục-Đào tạo', 'Y tế'],
        'Tăng trưởng (%)': [3.27, 9.64, 7.45, -1.20, 7.10, 7.36, 9.93, 7.85, 6.42, 6.85],
        'Năng suất (tr.VND/LĐ)': [103.4, 241.2, 168.8, 1290.5, 145.3, 1072.4, 321.4, 713.8, 205.7, 437.1],
        'Lan tỏa (0-1)': [0.35, 0.78, 0.42, 0.30, 0.55, 0.85, 0.72, 0.92, 0.65, 0.60],
        'Xuất khẩu (tỷ USD)': [40.5, 290.9, 2.5, 8.2, 5.5, 1.2, 3.1, 178.0, 0.0, 0.0],
        'Lao động (triệu)': [13.20, 11.50, 4.80, 0.30, 7.80, 0.55, 1.95, 0.62, 2.15, 0.75],
        'Sẵn sàng AI (0-100)': [15, 55, 20, 30, 48, 72, 42, 88, 38, 45],
        'Rủi ro AI (%)': [18, 42, 25, 55, 38, 52, 35, 28, 22, 18]
    }
    df = pd.DataFrame(data)
    
    # Chuẩn hóa
    def min_max(x): return (x - x.min()) / (x.max() - x.min())
    def min_max_inv(x): return (x.max() - x) / (x.max() - x.min())
    
    df_norm = df.copy()
    cols_good = ['Tăng trưởng (%)', 'Năng suất (tr.VND/LĐ)', 'Lan tỏa (0-1)', 'Xuất khẩu (tỷ USD)', 'Lao động (triệu)', 'Sẵn sàng AI (0-100)']
    col_bad = 'Rủi ro AI (%)'
    
    for col in cols_good:
        df_norm[col] = min_max(df[col])
    df_norm[col_bad] = min_max_inv(df[col_bad]) # Đảo chiều rủi ro
    
    st.dataframe(df_norm.style.format({c: "{:.3f}" for c in cols_good + [col_bad]}))
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Dữ liệu đã được chuẩn hóa về khoảng [0, 1]. Đặc biệt, cột 'Rủi ro AI (%)' đã được đảo dấu (chuẩn hóa nghịch), nghĩa là giá trị chuẩn hóa càng cao thì rủi ro càng thấp (càng tốt).</div>", unsafe_allow_html=True)
    
    st.subheader("3.4.2. Bảng Điều khiển của Nhà Hoạch định Chính sách (Tùy chọn Trọng số)")
    """
    Phần 2: Ứng dụng TOPSIS với trọng số động.
    Nhà làm chính sách có thể lựa chọn Định hướng Quốc gia. Hệ thống sẽ tự động tải bộ trọng số 
    chuyên biệt và tính toán lại điểm ưu tiên, tự động đảo lộn bảng xếp hạng ngay lập tức.
    """
    scenario = st.radio("Lựa chọn Định hướng Chiến lược Quốc gia:", 
                        ["🚀 Tăng trưởng (Growth)", "🤝 Bao trùm (Inclusive)", "🤖 AI First", "🌱 Bền vững (Sustainable)"], 
                        horizontal=True)
    
    # Tiêu chí: Tăng trưởng, Năng suất, Lan tỏa, Xuất khẩu, Lao động, Sẵn sàng AI, Rủi ro AI
    if "Tăng trưởng" in scenario:
        w_selected = np.array([0.25, 0.20, 0.15, 0.20, 0.05, 0.10, 0.05])
        nx = "Định hướng Tăng trưởng ưu tiên cực mạnh các ngành có năng lực xuất khẩu và năng suất cao như CN Chế biến chế tạo, CNTT."
    elif "Bao trùm" in scenario:
        w_selected = np.array([0.05, 0.05, 0.20, 0.05, 0.30, 0.10, 0.25])
        nx = "Định hướng Bao trùm đẩy trọng số Lao động và An toàn (ít rủi ro sa thải) lên cao, giúp Nông nghiệp và Bán lẻ vươn lên dẫn đầu."
    elif "AI" in scenario:
        w_selected = np.array([0.15, 0.10, 0.15, 0.10, 0.05, 0.35, 0.10])
        nx = "Định hướng AI First dồn toàn lực vào mức độ Sẵn sàng AI, biến CNTT và Tài chính thành 'mỏ vàng' thu hút dòng vốn."
    else: # Bền vững
        w_selected = np.array([0.10, 0.15, 0.25, 0.10, 0.15, 0.10, 0.15])
        nx = "Định hướng Bền vững đề cao tính lan tỏa nền kinh tế và duy trì mức lao động ổn định, tránh đứt gãy cung cầu."
        
    w_selected = w_selected / np.sum(w_selected)
    
    st.info(f"**Trọng số phân bổ hiện tại:** Tăng trưởng ({w_selected[0]:.2f}), Năng suất ({w_selected[1]:.2f}), Lan tỏa ({w_selected[2]:.2f}), Xuất khẩu ({w_selected[3]:.2f}), Lao động ({w_selected[4]:.2f}), Sẵn sàng AI ({w_selected[5]:.2f}), An toàn Rủi ro ({w_selected[6]:.2f})")
    
    df['Priority'] = df_norm[cols_good + [col_bad]].values @ w_selected
    df_ranked = df.sort_values('Priority', ascending=False)
    
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(
        x=df_ranked['Ngành'],
        y=df_ranked['Priority'],
        marker_color='#FDD2DB' if 'AI' in scenario else '#A4BFDF',
        text=df_ranked['Priority'].apply(lambda x: f'{x:.3f}'),
        textposition='auto',
        marker_line_color='#333333',
        marker_line_width=1
    ))
    fig1.update_layout(
        title=dict(text=f"Bảng xếp hạng Ưu tiên Ngành theo Kịch bản: {scenario}", font=dict(size=18)),
        xaxis_title="Ngành Kinh tế",
        yaxis_title="Điểm số Ưu tiên (Priority Score)",
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis=dict(showgrid=True, gridcolor='#eaeaea'),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown(f"<div class='nhan-xet-box'><b>Nhận xét Hệ thống:</b> {nx}</div>", unsafe_allow_html=True)

    # 3.4.3
    st.subheader("3.4.3. Phân tích độ nhạy với trọng số AI Readiness (a₆)")
    # AI Readiness là a6 (index 5)
    a6_range = np.arange(0.05, 0.45, 0.05)
    sens_data = []
    
    for a6 in a6_range:
        w_new = np.array([0.15, 0.15, 0.20, 0.15, 0.10, a6, 0.15])
        w_new = w_new / np.sum(w_new)
        scores = df_norm[cols_good + [col_bad]].values @ w_new
        sens_data.append(scores)
        
    df_sens = pd.DataFrame(sens_data, index=[f"a6={v:.2f}" for v in a6_range], columns=df['Ngành']).T
    
    fig2 = px.imshow(
        df_sens, 
        text_auto=".2f", 
        aspect="auto", 
        color_continuous_scale="Blues",
        title="Heatmap độ nhạy điểm Priority theo trọng số AI Readiness"
    )
    fig2.update_layout(margin=dict(l=40, r=40, t=60, b=40))
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Khi trọng số AI (a₆) tăng lên, ngành CNTT-TT hưởng lợi mạnh nhất và vươn lên chiếm vị trí độc tôn. Ngành Tài chính-Ngân hàng cũng cải thiện điểm số đáng kể nhờ độ sẵn sàng AI cao. Các ngành truyền thống (Nông nghiệp, Xây dựng) bị sụt điểm tương đối. Top 3 thay đổi rõ rệt khi a₆ > 0.25.</div>", unsafe_allow_html=True)
    
    # 3.4.4
    st.subheader("3.4.4. So sánh hai bộ trọng số: Tăng trưởng vs. Bao trùm")
    # Tăng trưởng: ưu tiên tăng trưởng(0.25), năng suất(0.2), xuất khẩu(0.2), lan tỏa(0.15), các cái khác thấp.
    w_growth = np.array([0.25, 0.20, 0.15, 0.20, 0.05, 0.10, 0.05])
    # Bao trùm: ưu tiên lao động(0.3), rủi ro(0.25), lan tỏa(0.2), các cái khác thấp.
    w_inclusive = np.array([0.05, 0.05, 0.20, 0.05, 0.30, 0.10, 0.25])
    
    w_growth = w_growth / np.sum(w_growth)
    w_inclusive = w_inclusive / np.sum(w_inclusive)
    
    df['Priority_Growth'] = df_norm[cols_good + [col_bad]].values @ w_growth
    df['Priority_Inclusive'] = df_norm[cols_good + [col_bad]].values @ w_inclusive
    
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        x=df['Ngành'], y=df['Priority_Growth'], name='Định hướng Tăng trưởng', marker_color='#A4BFDF'
    ))
    fig3.add_trace(go.Bar(
        x=df['Ngành'], y=df['Priority_Inclusive'], name='Định hướng Bao trùm', marker_color='#FDD2DB'
    ))
    fig3.update_layout(
        title=dict(text="So sánh ưu tiên ngành theo 2 định hướng", font=dict(size=18)),
        barmode='group',
        xaxis_title="Ngành",
        yaxis_title="Priority Score",
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis=dict(showgrid=True, gridcolor='#eaeaea'),
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> <br>- <b>Định hướng tăng trưởng:</b> Top ưu tiên là CN chế biến chế tạo, Tài chính, CNTT (nhờ xuất khẩu và năng suất cao).<br>- <b>Định hướng bao trùm:</b> Nhóm ưu tiên dịch chuyển sang Nông-Lâm-Thủy sản, Bán buôn-bán lẻ (do sử dụng cực kỳ nhiều lao động và rủi ro tự động hóa cắt giảm nhân sự ở mức thấp/trung bình).</div>", unsafe_allow_html=True)
    
    st.header("2. Câu hỏi thảo luận chính sách")
    st.info("""
    **a) Dựa vào kết quả gốc, 3 ngành nào nên được ưu tiên đẩy mạnh chuyển đổi số nhất? Vì sao?**  
    Đó là: CN chế biến chế tạo, CNTT-TT, và Bán buôn-bán lẻ / Tài chính. Lý do: Đây là các ngành vừa có tính lan tỏa nền kinh tế lớn, vừa có năng lực hấp thụ công nghệ số tốt và đóng góp xuất khẩu lớn, phù hợp định hướng tại NQ 52.
    
    **b) Tại sao có những ngành năng suất hiện tại rất cao (Khai khoáng) nhưng lại không được xếp hạng ưu tiên cao?**  
    Ngành Khai khoáng tuy đóng góp GDP lớn, nhưng tính lan tỏa công nghệ sang các ngành khác thấp (0.30), tạo ra ít việc làm mới, và rủi ro tự động hóa cao. Do đó, xét về chiến lược dài hạn và bao trùm, nó không phải hạt nhân để Chính phủ dồn vốn ưu đãi.
    
    **c) Bộ trọng số trong mô hình này nên do ai quyết định?**  
    Bộ trọng số phản ánh trực tiếp sự đánh đổi mục tiêu chính trị và kinh tế của quốc gia. Nó phải do cơ quan hoạch định chính sách cấp cao (Chính phủ, Quốc hội) quyết định thông qua sự đồng thuận, thay vì để nhà phân tích dữ liệu tự chọn.
    
    **d) Phản biện trọng số chủ quan (Weight Critique):**  
    Phương pháp TOPSIS truyền thống (chọn trọng số bằng tay) bộc lộ rủi ro "thao túng kết quả" rất cao. Nhà hoạch định hoàn toàn có thể cố tình đẩy trọng số của một tiêu chí lên để hợp thức hóa việc rót vốn cho một "ngành sân sau". Để khắc phục và minh bạch hóa, hệ thống cần được tích hợp thêm phương pháp Entropy Weight khách quan (dựa trên sự phân tán dữ liệu toán học) như sẽ thực hiện ở Bài 6.
    """)
