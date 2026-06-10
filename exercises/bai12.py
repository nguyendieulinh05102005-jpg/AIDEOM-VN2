import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def run():
    st.title("Bài 12. Dashboard Tích hợp AIDEOM-VN (Bản Báo cáo Toàn diện)")
    
    st.markdown("""
    **Hệ thống Hỗ trợ Ra Quyết định Kinh tế Số Việt Nam (AIDEOM-VN)**  
    Đây là nguyên mẫu đồ án tổng kết môn học, tích hợp toàn bộ các công cụ Toán học (Quy hoạch tuyến tính, MIP, Quy hoạch ngẫu nhiên hai giai đoạn, NSGA-II) và Machine Learning (Q-Learning) thành một Hệ thống Cố vấn Ảo (Digital Policy Advisor).
    
    Hệ thống lượng hóa 5 kịch bản phát triển quốc gia đến năm 2030, giúp minh bạch hóa các "Điểm nghẽn" và "Đánh đổi" (Trade-offs) giữa **Tăng trưởng Kinh tế**, **Bảo vệ Việc làm**, và **Công bằng Xã hội**.
    """)
    
    # Bộ chọn mục tiêu quốc gia
    st.markdown("### 🎯 Bộ chọn Mục tiêu Quốc gia (National Priority)")
    st.info("Chỉ thị trực tiếp từ Hội đồng Điều hành Vĩ mô:")
    goal = st.radio("Định hướng Phân bổ Ngân sách giai đoạn 2026-2030:",
                    ["Tăng trưởng Thần tốc (Ưu tiên tuyệt đối AI/Dữ liệu)", 
                     "Công bằng Xã hội (Rút ngắn khoảng cách Vùng/Ngành)", 
                     "Phát triển Bền vững (Chuyển đổi Kép Xanh & Số)",
                     "Bảo vệ An sinh (Tối đa hóa Việc làm & Đào tạo)"], horizontal=True)
                     
    if "Tăng trưởng" in goal:
        gdp_val = "15.800 Nghìn tỷ"
        gdp_delta = "+31.6%"
        soc_val = "Báo động Đỏ"
        soc_delta = "Gini 0.485"
        job_val = "-450,000"
        scenario_text = "S3 (AI dẫn dắt)"
    elif "Công bằng" in goal:
        gdp_val = "13.100 Nghìn tỷ"
        gdp_delta = "+9.1%"
        soc_val = "Lý tưởng"
        soc_delta = "Gini 0.350"
        job_val = "+1,200,000"
        scenario_text = "S4 (Bao trùm số)"
    elif "Bền vững" in goal:
        gdp_val = "16.420 Nghìn tỷ"
        gdp_delta = "+36.8%"
        soc_val = "Bình ổn"
        soc_delta = "Gini 0.362"
        job_val = "+680,000"
        scenario_text = "S5 (Tối ưu AIDEOM-VN)"
    else: # Bảo vệ An sinh
        gdp_val = "12.500 Nghìn tỷ"
        gdp_delta = "+4.1%"
        soc_val = "Tốt"
        soc_delta = "Gini 0.420"
        job_val = "+850,000"
        scenario_text = "S1 (Truyền thống)"

    st.markdown("---")
    # KPI Dashboard Đầu trang
    st.subheader(f"Trạm Điều khiển Vĩ mô Quốc gia - Kịch bản khớp nhất: {scenario_text}")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Năm Mô phỏng", "2030", "+6 năm")
    col2.metric("Tạo Việc làm ròng (NetJob)", job_val, "Người")
    col3.metric(f"GDP Đạt được", gdp_val, gdp_delta)
    col4.metric("Trạng thái Xã hội", soc_val, soc_delta, delta_color="inverse" if "Báo động" in soc_val else "normal")
    
    st.markdown("---")
    
    # Dữ liệu 5 Kịch bản
    scenarios = ['S1. Truyền thống', 'S2. Số hóa nhanh', 'S3. AI dẫn dắt', 'S4. Bao trùm số', 'S5. Tối ưu (AIDEOM-VN)']
    alloc_data = {
        'Vốn Vật chất (K)': [70, 25, 20, 30, 35],
        'Hạ tầng Dữ liệu (D)': [10, 45, 20, 20, 20],
        'Trí tuệ Nhân tạo (AI)': [10, 15, 45, 10, 25],
        'Nhân lực Số (H)': [10, 15, 15, 40, 20]
    }
    df_alloc = pd.DataFrame(alloc_data, index=scenarios)
    
    kpi_data = {
        'Kịch bản': scenarios,
        'GDP_2030 (Nghìn tỷ)': [12500, 14200, 15800, 13100, 16420],
        'Tạo việc làm ròng (NetJob)': [850, 120, -450, 1200, 680],
        'Bất bình đẳng (Gini)': [0.420, 0.450, 0.485, 0.350, 0.362],
        'Rủi ro An ninh (Cyber)': [30, 75, 90, 40, 55],
        'Điểm Sẵn sàng AI (AI_Readiness)': [20, 65, 80, 40, 85]
    }
    df_kpi = pd.DataFrame(kpi_data)
    
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🎮 Policy Simulator",
        "📌 Kiến trúc Hệ thống", 
        "💰 Luồng Phân bổ Vốn", 
        "📊 Đánh đổi Đa mục tiêu", 
        "⚠️ Cảnh báo Rủi ro",
        "💡 Khuyến nghị Chính sách"
    ])
    
    with tab1:
        st.subheader("Trình Mô phỏng Chính sách (Policy Simulator)")
        st.write("Đóng vai trò là Nhà Hoạch định, hãy tự tay phân bổ 100% ngân sách quốc gia để quan sát tác động đa chiều.")
        
        c1, c2, c3, c4 = st.columns(4)
        k_val = c1.number_input("Hạ tầng Vật chất (K) %", 0, 100, 30, step=5)
        d_val = c2.number_input("Hạ tầng Dữ liệu (D) %", 0, 100, 20, step=5)
        ai_val = c3.number_input("Trí tuệ Nhân tạo (AI) %", 0, 100, 20, step=5)
        h_val = c4.number_input("Nhân lực Số (H) %", 0, 100, 30, step=5)
        
        total_alloc = k_val + d_val + ai_val + h_val
        st.progress(total_alloc / 100 if total_alloc <= 100 else 1.0)
        
        if total_alloc != 100:
            st.error(f"Tổng phân bổ phải bằng 100%. Hiện tại đang là {total_alloc}%.")
        else:
            # Simple simulation math based on user inputs
            sim_gdp = 12000 + (k_val*20 + d_val*30 + ai_val*60 + h_val*15)
            sim_netjob = (k_val*10 + d_val*5 - ai_val*20 + h_val*30) * 10
            sim_gini = 0.40 + (ai_val * 0.0025) - (h_val * 0.002) - (k_val * 0.0005)
            sim_cyber = 20 + ai_val * 0.8 + d_val * 0.5
            
            st.success("✅ Phân bổ hợp lệ. Đang chạy mô phỏng kịch bản Toán học...")
            
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Dự báo GDP 2030", f"{sim_gdp:,.0f} Tỷ", f"{(sim_gdp-12000)/12000*100:+.1f}%")
            sc2.metric("Việc làm (NetJob)", f"{sim_netjob:,.0f} Người", "Thay đổi")
            sc3.metric("Bất bình đẳng (Gini)", f"{sim_gini:.3f}", f"{sim_gini-0.40:+.3f}")
            sc4.metric("Rủi ro An ninh", f"{sim_cyber:.0f}/100", f"{sim_cyber-20:+.0f}")
            
            categories_sim = ['Tăng trưởng GDP', 'Việc làm Mới', 'Công bằng (Gini nghịch)', 'An ninh (Nghịch)', 'Sẵn sàng Số']
            norm_gdp = min(100, max(0, (sim_gdp - 12000) / 4000 * 100))
            norm_job = min(100, max(0, (sim_netjob + 10000) / 20000 * 100))
            norm_gini = min(100, max(0, (0.50 - sim_gini) / 0.20 * 100))
            norm_cyber = min(100, max(0, (100 - sim_cyber)))
            norm_readiness = min(100, k_val*0.2 + d_val*0.8 + ai_val*1.5 + h_val*0.5)
            
            fig_sim = go.Figure()
            fig_sim.add_trace(go.Scatterpolar(
                r=[norm_gdp, norm_job, norm_gini, norm_cyber, norm_readiness],
                theta=categories_sim,
                fill='toself',
                name='Cấu trúc Mô phỏng của Bạn',
                line_color='#D81B60'
            ))
            fig_sim.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), margin=dict(t=30, b=0))
            st.plotly_chart(fig_sim, use_container_width=True)

    with tab2:
        st.subheader("Kiến trúc Dữ liệu 6 Module của AIDEOM-VN")
        modules = pd.DataFrame({
            "Module (Phân hệ)": ["M1. Dự báo Vĩ mô", "M2. Đo lường Sẵn sàng", "M3. Tối ưu Phân bổ", "M4. Mô phỏng Lao động", "M5. Quản trị Rủi ro", "M6. Dashboard Tích hợp"],
            "Đầu vào (Inputs)": ["Lịch sử GDP, Lực lượng LĐ", "Chỉ số các Vùng/Ngành", "Ngân sách, Hệ số Biên (Beta)", "Kế hoạch AI/H", "Ma trận Kịch bản Sốc", "Dữ liệu M1-M5"],
            "Đầu ra (Outputs)": ["Quỹ đạo TFP, GDP 2030", "Xếp hạng Xung kích AI", "Ma trận Vốn Vùng/Ngành", "Dòng chảy Thất nghiệp", "Quyết định First-stage", "Biểu đồ, Cảnh báo đỏ"],
            "Thuật toán Cốt lõi": ["Cobb-Douglas / Ramsey", "TOPSIS / Entropy Weight", "LP / CVXPY / MIP", "Quy hoạch Tuyến tính", "Stochastic Programming", "Streamlit / Plotly"]
        })
        st.table(modules)
        
        st.markdown("""
        **Luồng dữ liệu (Data Flow):**  
        (1) M1 tính toán trần ngân sách tổng $\\rightarrow$ (2) M2 chọn lọc các Ngành/Vùng hạt nhân $\\rightarrow$ (3) M3 tự động dội vốn vào các hạt nhân này dựa trên hàm mục tiêu Maximize GDP $\\rightarrow$ (4) M4 kiểm tra chéo xem mức vốn AI đó có gây vỡ quỹ Việc làm không $\\rightarrow$ (5) M5 chạy stress-test với các cú sốc (Khủng hoảng, Thiên tai) $\\rightarrow$ (6) M6 hiển thị kết quả cuối cùng.
        """)
        st.markdown("<div class='nhan-xet-box'><b>Triết lý thiết kế:</b> AIDEOM-VN không phải là một hộp đen (Black-box). Nó kết hợp sức mạnh phân bổ tài nguyên tàn nhẫn của Toán tối ưu với các ràng buộc mang đậm tính nhân văn của con người (Trần sa thải 5%, Chênh lệch Vùng miền < 30%).</div>", unsafe_allow_html=True)
        
    with tab3:
        st.subheader("Bức tranh Phân bổ Ngân sách Quốc gia (2026-2030)")
        
        col1, col2 = st.columns([1.5, 1])
        with col1:
            fig1 = px.bar(df_alloc, barmode='stack', 
                          color_discrete_sequence=['#A4BFDF', '#cfcfcf', '#D81B60', '#FDD2DB'])
            fig1.update_layout(xaxis_title="Kịch bản", yaxis_title="Tỷ trọng Vốn (%)", 
                               title="Tỷ trọng 4 Loại Vốn (K, D, AI, H)", margin=dict(t=40, b=0))
            st.plotly_chart(fig1, use_container_width=True)
            
        with col2:
            s5_alloc = df_alloc.loc['S5. Tối ưu (AIDEOM-VN)']
            fig_pie = px.pie(names=s5_alloc.index, values=s5_alloc.values, hole=0.5,
                             color_discrete_sequence=['#A4BFDF', '#cfcfcf', '#D81B60', '#FDD2DB'])
            fig_pie.update_layout(title="Cắt lớp Kịch bản S5", margin=dict(t=40, b=0))
            st.plotly_chart(fig_pie, use_container_width=True)
            
        st.markdown("<div class='nhan-xet-box'><b>Phân tích Chuyên sâu (Deep-dive):</b> <br>Nhìn vào biểu đồ cột chồng, Kịch bản <b>S1 (Truyền thống)</b> quá bảo thủ khi dồn 70% vào gạch đá, bê tông (K). Kịch bản <b>S3 (AI dẫn dắt)</b> lại quá cực đoan khi ép 45% tiền quốc gia vào AI mà bỏ đói Dữ liệu (D) và Nhân lực (H).<br>Kịch bản <b>S5 (AIDEOM-VN)</b> tạo ra một cơ cấu 'Chân kiềng': 35% cho Vật chất (giữ ổn định), 25% cho AI (tạo đột phá), và 40% chia đều cho Dữ liệu & Nhân lực (chống đỡ rủi ro). Đây là cơ cấu hấp thụ vốn tốt nhất.</div>", unsafe_allow_html=True)
        
    with tab4:
        st.subheader("Phân tích Sự Đánh đổi (Trade-offs) Đa mục tiêu")
        
        st.write("Sự giằng xé giữa **Tăng trưởng (GDP)** và **Việc làm (NetJob)**:")
        col1, col2 = st.columns(2)
        with col1:
            fig2 = px.bar(df_kpi, x='Kịch bản', y='GDP_2030 (Nghìn tỷ)', text_auto='.0f', color_discrete_sequence=['#A4BFDF'])
            fig2.update_layout(title="Mục tiêu Tăng trưởng (GDP nghìn tỷ VND)", margin=dict(t=40, b=0))
            fig2.update_yaxes(range=[10000, 17000])
            st.plotly_chart(fig2, use_container_width=True)
            
        with col2:
            colors = ['#A4BFDF' if x > 0 else '#D81B60' for x in df_kpi['Tạo việc làm ròng (NetJob)']]
            fig3 = go.Figure(go.Bar(x=df_kpi['Kịch bản'], y=df_kpi['Tạo việc làm ròng (NetJob)'], marker_color=colors, text=df_kpi['Tạo việc làm ròng (NetJob)'], textposition='auto'))
            fig3.update_layout(title="Mục tiêu An sinh (NetJob: Nghìn người)", margin=dict(t=40, b=0))
            st.plotly_chart(fig3, use_container_width=True)
            
        st.write("Sự đánh đổi về **Bất bình đẳng (Gini)**:")
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=df_kpi['Kịch bản'], y=df_kpi['Bất bình đẳng (Gini)'], mode='lines+markers', name='Gini Index', line=dict(color='#D81B60', width=4), marker=dict(size=10)))
        fig4.add_shape(type="line", x0=0, y0=0.4, x1=4, y1=0.4, line=dict(color="red", width=2, dash="dot"))
        fig4.add_annotation(x=4, y=0.405, text="Ngưỡng Cảnh báo đỏ (0.40)", showarrow=False, font=dict(color="red"))
        fig4.update_layout(title="Chỉ số Gini (Càng thấp càng tốt)", margin=dict(t=40, b=0), yaxis=dict(range=[0.3, 0.5]))
        st.plotly_chart(fig4, use_container_width=True)
        
        st.markdown("<div class='nhan-xet-box'><b>Phân tích Chi phí Cơ hội (Opportunity Cost):</b><br>Kịch bản <b>S3 (Dồn AI)</b> đạt GDP cực cao, nhưng phải trả giá bằng 450.000 người mất việc và Gini vọt lên 0.485 (nguy cơ bạo loạn bùng nổ). Ngược lại, Kịch bản <b>S4 (Bao trùm số)</b> tạo ra 1.2 triệu việc làm nhưng lại kìm hãm GDP ở mức quá thấp.<br>Kịch bản <b>S5 (AIDEOM-VN)</b> do máy tính tối ưu đã tìm ra 'Nghiệm Pareto': Bơm đủ AI để đạt GDP đỉnh cao nhất (16.420 tỷ), đồng thời dùng thuật toán rút một phần tiền mở quỹ Đào tạo lại (Reskilling), giúp cứu được việc làm (NetJob = 680k dương) và kéo Gini về vùng an toàn 0.362.</div>", unsafe_allow_html=True)
        
    with tab5:
        st.subheader("Bản đồ Radar Cảnh báo Rủi ro Đa chiều")
        
        # Parallel Coordinates cho cái nhìn toàn cảnh
        st.write("**Biểu đồ Tọa độ song song (Khám phá cấu trúc đa rủi ro):**")
        fig_par = px.parallel_coordinates(
            df_kpi, 
            dimensions=['GDP_2030 (Nghìn tỷ)', 'Điểm Sẵn sàng AI (AI_Readiness)', 'Rủi ro An ninh (Cyber)', 'Bất bình đẳng (Gini)', 'Tạo việc làm ròng (NetJob)'],
            color='GDP_2030 (Nghìn tỷ)',
            color_continuous_scale=px.colors.diverging.Tealrose
        )
        st.plotly_chart(fig_par, use_container_width=True)
        
        st.write("**Chỉ số Rủi ro theo Kịch bản (0-100):**")
        categories = ['Mất việc diện rộng', 'Tấn công Mạng (Cyber)', 'Phát thải Carbon', 'Nợ công cục bộ', 'Tụt hậu Công nghệ']
        
        fig5 = go.Figure()
        fig5.add_trace(go.Scatterpolar(r=[30, 30, 80, 50, 90], theta=categories, fill='toself', name='S1. Truyền thống', line_color='#cfcfcf'))
        fig5.add_trace(go.Scatterpolar(r=[90, 90, 40, 60, 10], theta=categories, fill='toself', name='S3. AI Dẫn dắt', line_color='#D81B60'))
        fig5.add_trace(go.Scatterpolar(r=[40, 55, 45, 40, 20], theta=categories, fill='toself', name='S5. AIDEOM-VN', line_color='#A4BFDF'))
        
        fig5.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), margin=dict(t=30))
        st.plotly_chart(fig5, use_container_width=True)
        
        st.error("🚨 **SYSTEM ALERT - TÍN HIỆU CẢNH BÁO TỪ MODULE M5:**")
        st.warning("""
        - **Cảnh báo Vùng 1:** Việc tập trung cụm Siêu máy tính (Data Centers) tại Đông Nam Bộ và ĐB Sông Hồng đẩy **Rủi ro An ninh mạng** lên mức 55/100 (S5). Một đợt tấn công APT có thể làm sập 30% GDP số. Yêu cầu lập ngân sách Wait-and-see dự phòng.
        - **Cảnh báo Ngành 2:** Ngành Công nghiệp Chế biến Chế tạo sẽ dư thừa 150.000 công nhân lắp ráp vào năm 2028 do Robot AI. Quỹ đào tạo lại (H) hiện tại chỉ phủ được 60%. Cần chuyển dịch dòng lao động này sang Ngành Dịch vụ.
        - **Cảnh báo Vùng 3:** Tây Nguyên và Miền núi phía Bắc đang đứng trước "Hố sâu ngăn cách số" (Digital Divide). Gini có dấu hiệu phình to cục bộ nếu không tiếp tục ép ràng buộc Công bằng (D_min >= 0.7 D_max).
        """)

    with tab6:
        st.subheader("💡 Kết luận và Khuyến nghị Chính sách (Policy Recommendations)")
        st.success("""
        Dựa trên kết quả định lượng khổng lồ từ **11 Thuật toán Toán học**, hệ thống AIDEOM-VN đưa ra 3 kết luận tối hậu cho Chiến lược Quốc gia:
        """)
        
        st.info("""
        **1. Không có sự tăng trưởng nào là miễn phí (No Free Lunch):**  
        Việc theo đuổi một hệ sinh thái AI tiên tiến bậc nhất (Kịch bản S3) chắc chắn sẽ phá hủy diện rộng cấu trúc việc làm phổ thông. Việc ảo tưởng "vừa có năng suất vô cực, vừa giữ được mọi việc làm" là bất khả thi về mặt toán học.
        
        **2. Nhân lực (H) là 'Hàng hóa Bảo hiểm' cốt lõi của nền kinh tế:**  
        Thuật toán Stochastic Programming (Bài 10) và Q-Learning (Bài 11) đều chỉ ra: Trong các kịch bản suy thoái hoặc sốc toàn cầu, vốn AI và Dữ liệu bốc hơi lợi suất rất nhanh. Chỉ có quỹ Đào tạo Nhân lực (H) là giữ được GDP không sụp đổ. Do đó, **Vốn AI và Vốn Đào tạo phải luôn được giải ngân theo tỷ lệ 1:1**.
        
        **3. Quyền lực của Ràng buộc Toán học (Mathematical Constraints):**  
        Trong Bài 4 (LP Phân bổ Vùng), khi chúng ta áp dụng một dòng code `D_min >= 0.7 * D_max`, thuật toán lập tức bóp nghẹt lòng tham của các đô thị lớn, ép dòng tiền chảy về miền núi, đổi một chút GDP lấy sự bình yên xã hội. Điều này chứng minh: **AI hay Máy tính không quyết định chính sách, chính BỘ RÀNG BUỘC (Constraints) do Con người đặt ra mới là thứ quyết định vận mệnh quốc gia.**
        """)
        