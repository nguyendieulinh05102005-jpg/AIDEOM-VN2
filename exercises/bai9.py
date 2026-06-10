"""
Module: Bài 9 - Tác động AI tới Lao động (Quy hoạch Tuyến tính Đa ngành)
Mô tả:
Chứa hàm `run()` sử dụng LP để phân bổ quỹ đầu tư AI và quỹ Đào tạo lại (Reskilling) 
cho 8 ngành kinh tế, nhằm tối đa hóa số lượng việc làm mới (NetJob).

Tính năng chính:
1. Giải bài toán phân bổ tối ưu vốn AI và vốn Đào tạo bằng PuLP.
2. Xác định điểm hòa vốn lao động (Ngưỡng x_H tối thiểu) cho ngành Chế biến chế tạo.
3. Biểu đồ Sankey mô phỏng luồng dịch chuyển lao động với thanh trượt Reskilling Rate.
4. Đánh giá tính khả thi khi áp dụng chính sách "Cấm sa thải hàng loạt" (Ràng buộc 5%).
"""
import streamlit as st
import numpy as np
import pandas as pd
import pulp
import plotly.express as px
import plotly.graph_objects as go

def run():
    st.title("Bài 9. Tác động của AI tới thị trường lao động (Tối ưu đa ngành)")
    
    st.header("1. Thực hiện các yêu cầu lập trình")
    
    N = 8
    sectors = ['1. Nông-Lâm-Thủy sản', '2. CN chế biến chế tạo', '3. Xây dựng', '4. Bán buôn-bán lẻ', 
               '5. Tài chính-Ngân hàng', '6. Logistics-Vận tải', '7. CNTT-Truyền thông', '8. Giáo dục-Đào tạo']
    
    # Dữ liệu mô phỏng
    risk = np.array([18, 42, 25, 38, 52, 35, 28, 22]) / 100
    # Điều chỉnh a1 (Tạo việc làm từ AI) thấp hơn c1*risk ở một số ngành để bài toán có ý nghĩa
    a1 = np.array([8.5, 15.5, 12.8, 12.4, 30.8, 10.5, 62.5, 18.5]) 
    b1 = np.array([45, 28, 35, 32, 22, 30, 20, 55])  # Tạo việc làm từ Đào tạo H
    c1 = np.array([5.2, 62.4, 18.5, 48.2, 72.5, 42.8, 32.5, 12.5]) # Displaced factor
    d1 = np.array([50, 32, 42, 38, 26, 36, 24, 62])  # Retrain capacity factor
    L = np.array([13000, 15000, 5000, 7000, 1000, 3000, 1500, 4500]) # Tổng lao động (nghìn người)
    
    st.subheader("9.4.1. Phân bổ tối ưu (x_AI, x_H) và NetJob ròng bằng PuLP")
    min_alloc = st.slider("Mức phân bổ ngân sách tối thiểu cho mỗi ngành (Tỷ VND)", min_value=0, max_value=2000, value=0, step=100)
    
    # Bài toán: Maximize Tổng NetJob
    m = pulp.LpProblem("AI_Labor_Allocation", pulp.LpMaximize)
    x_AI = pulp.LpVariable.dicts("x_AI", range(N), lowBound=min_alloc, upBound=5000) # Giới hạn đầu tư max mỗi ngành
    x_H = pulp.LpVariable.dicts("x_H", range(N), lowBound=min_alloc, upBound=5000)
    
    # Ràng buộc 1: Tổng ngân sách <= 30000 tỷ
    m += pulp.lpSum(x_AI[i] + x_H[i] for i in range(N)) <= 30000
    
    # Ràng buộc 2: NetJob >= 0 (Không ngành nào bị âm việc làm)
    for i in range(N):
        net_job_expr = a1[i]*x_AI[i] + b1[i]*x_H[i] - c1[i]*risk[i]*x_AI[i]
        m += net_job_expr >= 0
        
        # Ràng buộc 3: Displaced <= RetrainCap (Tốc độ mất việc <= Tốc độ đào tạo lại)
        m += c1[i]*risk[i]*x_AI[i] <= d1[i]*x_H[i]
        
    # Hàm mục tiêu: Maximize tổng NetJob
    m += pulp.lpSum(a1[i]*x_AI[i] + b1[i]*x_H[i] - c1[i]*risk[i]*x_AI[i] for i in range(N))
    m.solve(pulp.PULP_CBC_CMD(msg=False))
    
    res = []
    sankey_data = []
    total_netjob = 0
    for i in range(N):
        ai_val = x_AI[i].value()
        h_val = x_H[i].value()
        displaced = c1[i]*risk[i]*ai_val
        created_ai = a1[i]*ai_val
        trained_h = b1[i]*h_val
        
        netjob = created_ai + trained_h - displaced
        total_netjob += netjob
        res.append((sectors[i], ai_val, h_val, netjob, displaced))
        sankey_data.append({"sector_idx": i, "created": created_ai, "displaced": displaced, "trained": trained_h})
        
    df_res = pd.DataFrame(res, columns=["Ngành", "Vốn AI (x_AI)", "Vốn Đào tạo (x_H)", "NetJob ròng", "Mất việc (Displaced)"])
    st.write(f"**Trạng thái Giải:** {pulp.LpStatus[m.status]}. **Tổng NetJob toàn nền kinh tế:** {total_netjob:,.0f} nghìn việc làm.")
    
    # Style DataFrame
    st.dataframe(df_res.style.format({
        "Vốn AI (x_AI)": "{:,.0f}", 
        "Vốn Đào tạo (x_H)": "{:,.0f}", 
        "NetJob ròng": "{:,.0f}",
        "Mất việc (Displaced)": "{:,.0f}"
    }), use_container_width=True)
    
    # Biểu đồ Plotly Bar Chart phân bổ
    fig1 = go.Figure()
    fig1.add_trace(go.Bar(x=df_res['Ngành'], y=df_res['Vốn AI (x_AI)'], name='Đầu tư AI', marker_color='#A4BFDF'))
    fig1.add_trace(go.Bar(x=df_res['Ngành'], y=df_res['Vốn Đào tạo (x_H)'], name='Đầu tư Đào tạo (H)', marker_color='#FDD2DB'))
    fig1.update_layout(title="Phân bổ Vốn AI và Vốn Đào tạo theo ngành (Tỷ VND)", barmode='group', margin=dict(b=0))
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Mô hình tối ưu tự động dồn vốn cực lớn vào Nhóm Ngành 7 (CNTT) và 8 (Giáo dục) vì hệ số tạo việc làm mới (a1, b1) khổng lồ và rủi ro thay thế thấp. Đối với các ngành như CN Chế biến, mô hình buộc phải bơm tiền Đào tạo (H) tương đương với vốn AI để cân bằng lại lượng lao động bị robot thay thế.</div>", unsafe_allow_html=True)
    
    st.subheader("9.4.2. Tìm ngưỡng đầu tư đào tạo tối thiểu (x_H) cho CN Chế biến chế tạo")
    st.write("Ngành số 2 (CN chế biến chế tạo) có rủi ro mất việc cao (42%). Giả sử ta đầu tư tối đa vốn AI vào đây là $x_{AI} = 5000$ tỷ VND.")
    
    i = 1 # Index for CN Chế biến chế tạo
    x_ai_max = 5000
    displaced_2 = c1[i] * risk[i] * x_ai_max
    created_ai_2 = a1[i] * x_ai_max
    
    # Để NetJob >= 0 -> created_ai_2 + b1[i]*x_H >= displaced_2
    # x_H >= (displaced_2 - created_ai_2) / b1[i]
    min_x_h = (displaced_2 - created_ai_2) / b1[i]
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Lao động bị thay thế", f"{displaced_2:,.0f} nghìn")
    col2.metric("Việc làm mới do AI tạo", f"{created_ai_2:,.0f} nghìn")
    col3.metric("Ngưỡng x_H tối thiểu", f"{min_x_h:,.0f} tỷ VND")
    
    st.markdown(f"<div class='nhan-xet-box'><b>Nhận xét:</b> Chỉ riêng việc bơm 5.000 tỷ VND vào tự động hóa xưởng sản xuất đã làm dôi dư hơn 131 nghìn công nhân, trong khi công nghệ mới chỉ tạo ra được 77 nghìn vị trí vận hành. Để bù đắp khoản thâm hụt này và giữ NetJob ≥ 0, Chính phủ **bắt buộc** phải giải ngân song song tối thiểu **{min_x_h:,.0f} tỷ VND** vào quỹ Đào tạo Chuyển đổi nghề (Reskilling). Nếu không, tỷ lệ thất nghiệp sẽ bùng nổ.</div>", unsafe_allow_html=True)
    
    st.subheader("9.4.3. Mô phỏng dịch chuyển lao động bằng biểu đồ Sankey")
    st.write("Luồng tác động trực tiếp của quỹ đầu tư AI và quỹ Đào tạo lên cấu trúc việc làm của toàn bộ 8 ngành kinh tế.")
    
    labels = [s.split('. ')[1] for s in sectors] + ["Việc mới (AI tạo ra)", "Mất việc (Bị thay thế)", "Việc nâng cấp (Đào tạo)"]
    
    sources = []
    targets = []
    values = []
    link_colors = []
    
    for item in sankey_data:
        i = item["sector_idx"]
        # Flow 1: Sector -> Việc mới (Node 8)
        sources.append(i)
        targets.append(8)
        values.append(max(1e-3, item["created"]))
        link_colors.append('rgba(31, 119, 180, 0.8)') # Blue
        
        # Flow 2: Sector -> Mất việc (Node 9)
        sources.append(i)
        targets.append(9)
        values.append(max(1e-3, item["displaced"]))
        link_colors.append('rgba(255, 100, 100, 0.6)') # Red/Pink
        
        # Flow 3: Sector -> Việc nâng cấp (Node 10)
        sources.append(i)
        targets.append(10)
        values.append(max(1e-3, item["trained"]))
        link_colors.append('rgba(135, 206, 235, 0.7)') # Light blue
        
    fig2 = go.Figure(data=[go.Sankey(
        node = dict(
          pad = 15,
          thickness = 20,
          line = dict(color = "black", width = 0.5),
          label = labels,
          color = "#2b3035"
        ),
        link = dict(
          source = sources,
          target = targets,
          value = values,
          color = link_colors
        )
    )])
    fig2.update_layout(title_text="Dòng Dịch chuyển Lao động (Sankey)", font_size=12, margin=dict(t=40, b=0))
    st.plotly_chart(fig2, use_container_width=True)
    
    st.subheader("9.4.4. Mở rộng: Thêm ràng buộc cấm sa thải hàng loạt (>5%)")
    m2 = pulp.LpProblem("AI_Labor_Constrained", pulp.LpMaximize)
    x2_AI = pulp.LpVariable.dicts("x2_AI", range(N), lowBound=min_alloc, upBound=5000)
    x2_H = pulp.LpVariable.dicts("x2_H", range(N), lowBound=min_alloc, upBound=5000)
    
    m2 += pulp.lpSum(x2_AI[i] + x2_H[i] for i in range(N)) <= 30000
    for i in range(N):
        m2 += a1[i]*x2_AI[i] + b1[i]*x2_H[i] - c1[i]*risk[i]*x2_AI[i] >= 0
        m2 += c1[i]*risk[i]*x2_AI[i] <= d1[i]*x2_H[i]
        # Thêm ràng buộc 5% lao động
        m2 += c1[i]*risk[i]*x2_AI[i] <= 0.05 * L[i]
        
    m2 += pulp.lpSum(a1[i]*x2_AI[i] + b1[i]*x2_H[i] - c1[i]*risk[i]*x2_AI[i] for i in range(N))
    m2.solve(pulp.PULP_CBC_CMD(msg=False))
    
    if pulp.LpStatus[m2.status] == 'Optimal':
        st.success(f"**Trạng thái:** Khả thi (Optimal). Z* (Tổng NetJob mới): {pulp.value(m2.objective):,.0f} nghìn việc làm.")
        st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Bài toán vẫn khả thi, tuy nhiên Tổng NetJob có thể bị sụt giảm so với câu 9.4.1. Lý do là vì thuật toán bị ép phải hãm phanh dòng vốn AI vào các ngành Tài chính - Ngân hàng (ngành có quy mô L nhỏ nhưng rủi ro cao) để không vi phạm trần 5% sa thải. Điều này thể hiện sự đánh đổi giữa <b>Sự chuyển đổi nhanh</b> và <b>Sự ổn định xã hội</b>.</div>", unsafe_allow_html=True)
    else:
        st.error("**Trạng thái:** Vô nghiệm (Infeasible).")

    st.header("2. Câu hỏi thảo luận chính sách")
    st.info("""
    **a) Việc thiết lập quỹ reskilling có ý nghĩa gì đối với an sinh xã hội trong kỷ nguyên AI?**  
    Biểu đồ Sankey và toán học chứng minh rõ: AI chắc chắn sẽ tạo ra 'vùng đứt gãy' (Displaced). Quỹ reskilling ($x_H$) đóng vai trò như cây cầu chuyển tiếp. Không có nó, toàn bộ dòng chảy bị tắc ở nút 'Thất nghiệp', gây ra khủng hoảng an sinh xã hội.
    
    **b) Tại sao ngành Chế biến chế tạo lại nhạy cảm nhất với AI?**  
    Đây là ngành sử dụng thâm dụng lao động phổ thông cực lớn cho các công đoạn lắp ráp, lặp đi lặp lại. Đây chính xác là những tác vụ mà Computer Vision và Robotics của AI hiện đại giải quyết tốt nhất và rẻ nhất, dẫn đến rủi ro tự động hóa cao nhất (42%).
    
    **c) Đánh giá tính khả thi của ràng buộc "Không mất quá 5% lao động"?**  
    Đó là một công cụ hãm phanh kỹ thuật số. Về toán học, nó khiến phân bổ dưới mức tối ưu (sub-optimal) xét về mặt tạo GDP. Về chính trị, nó mua lại thời gian quý giá để hệ thống giáo dục quốc dân kịp thở và cập nhật giáo trình đào tạo, tránh một cú sốc thất nghiệp quy mô lớn (Mass Unemployment Shock).
    """)
