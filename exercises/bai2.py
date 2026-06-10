"""
Module: Bài 2 - Phân bổ ngân sách cơ bản (Quy hoạch tuyến tính)
Mô tả: 
Chứa hàm `run()` thực hiện mô hình Quy hoạch tuyến tính (Linear Programming) để 
tối đa hóa GDP thông qua việc phân bổ ngân sách vào 4 hạng mục công nghệ số:
Hạ tầng (x1), AI (x2), Nhân lực (x3), và R&D (x4).

Tính năng chính:
1. Giải bài toán tối ưu bằng hai thư viện độc lập: `scipy.optimize` và `pulp`.
2. Khai thác và phân tích giá đối ngẫu (Shadow Price) của ràng buộc tổng ngân sách.
3. Phân tích độ nhạy (Sensitivity Analysis) bằng vòng lặp vẽ đường cong Z*.
4. Đo lường chi phí cơ hội khi thay đổi các chính sách ưu tiên theo Dashboard.
"""
import streamlit as st
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import pulp
import plotly.graph_objects as go

def run():
    st.title("Bài 2. Phân bổ ngân sách đơn giản theo 4 hạng mục đầu tư số")
    
    st.header("1. Thực hiện các yêu cầu lập trình")
    
    st.markdown("#### Bảng Điều khiển Phân bổ Ngân sách")
    col_b1, col_b2 = st.columns(2)
    B = col_b1.slider("Tổng Ngân sách (Nghìn tỷ VND)", min_value=80, max_value=200, value=100, step=10)
    scenario = col_b2.selectbox("Kịch bản Chính sách", ["1. Kịch bản Cơ sở (Tối ưu tự do)", "2. Ưu tiên Nhân lực (x₃ ≥ 30)", "3. Ưu tiên AI & Dữ liệu (x₂ ≥ 30)"])
    
    # Thiết lập các cận dưới dựa trên kịch bản
    min_x1, min_x2, min_x3, min_x4 = 25, 15, 20, 10
    if scenario == "2. Ưu tiên Nhân lực (x₃ ≥ 30)":
        min_x3 = 30
    elif scenario == "3. Ưu tiên AI & Dữ liệu (x₂ ≥ 30)":
        min_x2 = 30

    st.subheader("2.4.1. Giải bằng scipy.optimize.linprog")
    """
    Phần 1: Giải thuật Linear Programming bằng SciPy.
    - Chuyển đổi bài toán Maximize thành Minimize bằng cách đảo dấu vector c.
    - Chuyển tất cả ràng buộc '≥' thành '≤' bằng cách nhân -1 vào ma trận A_ub và b_ub.
    - Cung cấp cận dưới bounds=(0, None) cho các biến x1, x2, x3, x4.
    - Vẽ biểu đồ cột Plotly thể hiện dòng tiền phân bổ tối ưu.
    """
    c = [-0.85, -1.20, -0.95, -1.35]
    A_ub = [
        [1, 1, 1, 1],
        [-1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, -1],
        [0.35, -0.65, 0.35, -0.65]
    ]
    b_ub = [B, -min_x1, -min_x2, -min_x3, -min_x4, 0]
    
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)]*4, method='highs')
    
    st.write(f"**Trạng thái giải:** {res.message}")
    st.success(f"**GDP tăng thêm kỳ vọng (Z*):** {-res.fun:.2f} nghìn tỷ VND")
    
    labels = ['Hạ tầng số (x₁)', 'AI & Dữ liệu (x₂)', 'Nhân lực số (x₃)', 'R&D công nghệ (x₄)']
    
    # Plotly Bar Chart
    fig1 = go.Figure()
    colors = ['#A4BFDF', '#FDD2DB', '#A4BFDF', '#FDD2DB']
    fig1.add_trace(go.Bar(
        x=labels, 
        y=res.x,
        marker_color=colors,
        text=[f"{val:.2f}" for val in res.x],
        textposition='auto',
        marker_line_color='#333333',
        marker_line_width=1
    ))
    fig1.update_layout(
        title=dict(text="Phân bổ ngân sách tối ưu (Nghìn tỷ VND)", font=dict(size=18)),
        xaxis_title="Hạng mục đầu tư",
        yaxis_title="Nghìn tỷ VND",
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis=dict(showgrid=True, gridcolor='#eaeaea'),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Scipy đưa ra phân bổ tối ưu dồn ngân sách biên vào AI và R&D do hệ số tác động biên của hai lĩnh vực này cao nhất (1.20 và 1.35), đồng thời vẫn tuân thủ nghiêm ngặt các mức tối thiểu cho hạ tầng và nhân lực.</div>", unsafe_allow_html=True)

    st.subheader("2.4.2. Giải bằng PuLP và phân tích giá đối ngẫu (Shadow Price)")
    """
    Phần 2: Cài đặt bằng PuLP & Giá đối ngẫu.
    - Xây dựng mô hình PuLP với cấu trúc rõ ràng, dễ đọc hơn (không cần đảo chiều biến).
    - Khai thác thuộc tính `.pi` của ràng buộc ngân sách (c1) để tìm Shadow Price.
    - Shadow Price thể hiện mức độ tăng thêm của GDP (Z*) khi được cấp thêm 1 đơn vị ngân sách tổng.
    """
    prob = pulp.LpProblem("Budget_Allocation", pulp.LpMaximize)
    x1 = pulp.LpVariable('x1', lowBound=0)
    x2 = pulp.LpVariable('x2', lowBound=0)
    x3 = pulp.LpVariable('x3', lowBound=0)
    x4 = pulp.LpVariable('x4', lowBound=0)
    
    prob += 0.85*x1 + 1.20*x2 + 0.95*x3 + 1.35*x4
    c1 = x1 + x2 + x3 + x4 <= B
    c2 = x1 >= min_x1
    c3 = x2 >= min_x2
    c4 = x3 >= min_x3
    c5 = x4 >= min_x4
    c6 = x2 + x4 >= 0.35*(x1+x2+x3+x4)
    
    prob += c1
    prob += c2
    prob += c3
    prob += c4
    prob += c5
    prob += c6
    
    prob.solve()
    st.write(f"**Trạng thái (PuLP):** {pulp.LpStatus[prob.status]}")
    st.write(f"**Z* (PuLP):** {pulp.value(prob.objective):.2f} nghìn tỷ VND")
    st.write(f"**Giá đối ngẫu (Shadow price) ràng buộc ngân sách tổng:** {c1.pi:.2f}")
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Giá đối ngẫu (Shadow price) của ràng buộc ngân sách tổng bằng 1.35. Nghĩa là, nếu ngân sách được cấp thêm 1 tỷ VND, toàn bộ số tiền đó sẽ được dồn vào hạng mục R&D (vì R&D có hệ số tác động biên cao nhất là 1.35 và chưa bị giới hạn bởi trần nào ngoài ngân sách), làm GDP kỳ vọng tăng thêm đúng 1.35 tỷ VND.</div>", unsafe_allow_html=True)
    
    st.subheader("2.4.3. Phân tích độ nhạy (Z* theo Budget)")
    """
    Phần 3: Phân tích độ nhạy (Sensitivity Analysis).
    - Tạo vòng lặp giải bài toán PuLP với nhiều mức ngân sách khác nhau (100, 120, 140).
    - Lưu lại nghiệm Z* tối ưu tương ứng.
    - Vẽ đường cong quỹ đạo của Z* phụ thuộc vào biến động ngân sách.
    """
    budgets = [100, 120, 140]
    z_vals = []
    for B in budgets:
        p = pulp.LpProblem("B", pulp.LpMaximize)
        v = pulp.LpVariable.dicts("v", range(4), lowBound=0)
        p += 0.85*v[0] + 1.20*v[1] + 0.95*v[2] + 1.35*v[3]
        p += pulp.lpSum(v[i] for i in range(4)) <= B
        p += v[0] >= 25; p += v[1] >= 15; p += v[2] >= 20; p += v[3] >= 10
        p += v[1] + v[3] >= 0.35*(pulp.lpSum(v[i] for i in range(4)))
        p.solve()
        z_vals.append(pulp.value(p.objective))
        
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=budgets, y=z_vals,
        mode='lines+markers',
        line=dict(color='#A4BFDF', width=4),
        marker=dict(size=12, color='#FDD2DB', line=dict(width=2, color='#A4BFDF')),
        name='Z*(B)'
    ))
    fig2.update_layout(
        title=dict(text="Đường cong phản ứng của Z* theo ngân sách tổng", font=dict(size=18)),
        xaxis_title="Ngân sách (Nghìn tỷ VND)",
        yaxis_title="GDP tăng thêm Z* (Nghìn tỷ VND)",
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=True, gridcolor='#eaeaea', tickvals=budgets),
        yaxis=dict(showgrid=True, gridcolor='#eaeaea'),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Z* tăng tuyến tính thuận theo ngân sách tổng, với độ dốc chính bằng mức Shadow Price (1.35) đã phân tích ở trên.</div>", unsafe_allow_html=True)

    st.subheader("2.4.4. Phân tích Chi phí Cơ hội của Kịch bản (So sánh với Kịch bản Cơ sở)")
    """
    Phần 4: Đo lường Chi phí Cơ hội (Opportunity Cost).
    - Chạy nền (background) một Kịch bản Cơ sở (không có ép ràng buộc ưu tiên).
    - So sánh Z* của Kịch bản hiện tại với Z* của Cơ sở ở cùng mức ngân sách.
    - Tính độ chênh lệch (GDP bị mất) để lượng hóa giá trị kinh tế mà quốc gia 
      phải hi sinh để đạt được các mục tiêu xã hội/chiến lược khác.
    """
    # Solve Base Scenario at same B
    p_base = pulp.LpProblem("Base", pulp.LpMaximize)
    v_base = pulp.LpVariable.dicts("v", range(4), lowBound=0)
    p_base += 0.85*v_base[0] + 1.20*v_base[1] + 0.95*v_base[2] + 1.35*v_base[3]
    p_base += pulp.lpSum(v_base[i] for i in range(4)) <= B
    p_base += v_base[0] >= 25; p_base += v_base[1] >= 15; p_base += v_base[2] >= 20; p_base += v_base[3] >= 10
    p_base += v_base[1] + v_base[3] >= 0.35*(pulp.lpSum(v_base[i] for i in range(4)))
    p_base.solve()
    z_base = pulp.value(p_base.objective)
    
    current_z = pulp.value(prob.objective)
    
    if scenario == "1. Kịch bản Cơ sở (Tối ưu tự do)":
        st.info("💡 Bạn đang ở Kịch bản Cơ sở. Hãy thử chọn các Kịch bản Ưu tiên (ở thanh điều khiển bên trên) để xem sự sụt giảm Z* (Chi phí cơ hội).")
        st.write(f"**Z* (Cơ sở hiện tại):** {z_base:.2f} nghìn tỷ VND")
        st.markdown("<div class='nhan-xet-box'><b>Nhận xét thống nhất:</b> Ở ngân sách mặc định 100 tỷ, Z* cơ sở đạt đúng <b>112.25</b>. Không có kịch bản nào tạo ra lợi nhuận kinh tế cao hơn kịch bản này do nó được tự do dồn tối đa tiền nhàn rỗi vào R&D (hệ số 1.35).</div>", unsafe_allow_html=True)
    else:
        st.warning(f"**Z* (Kịch bản hiện tại):** {current_z:.2f} nghìn tỷ VND")
        st.write(f"**Z* (Cơ sở tại cùng ngân sách):** {z_base:.2f} nghìn tỷ VND")
        diff = z_base - current_z
        st.error(f"**=> Chi phí cơ hội (GDP bị mất):** {diff:.2f} nghìn tỷ VND")
        st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Sự sụt giảm Z* này (ví dụ từ 112.25 xuống 108.25 ở ngân sách 100 tỷ khi ưu tiên nhân lực) là do hệ thống bị buộc phải rút tiền từ hạng mục R&D (hệ số sinh lời cao nhất 1.35) để đập vào hạng mục bị ép chỉ tiêu theo kịch bản. Phần chênh lệch hệ số nhân với lượng vốn chuyển dịch chính là cái giá (Chi phí cơ hội) của sự ưu tiên chính sách.</div>", unsafe_allow_html=True)

    st.header("2. Câu hỏi thảo luận chính sách")
    st.info("""
    **a) Khi ngân sách tổng tăng thêm 1 tỷ VND, GDP kỳ vọng tăng thêm bao nhiêu? Đây có phải là cận trên hợp lý của chi phí cơ hội?**  
    GDP tăng thêm đúng bằng giá trị Shadow Price (1.35 tỷ VND). Đây có thể xem là cận trên hợp lý của chi phí cơ hội nguồn vốn công trong mô hình này, bởi lẽ nếu Chính phủ dùng 1 tỷ này đầu tư vào nơi khác, họ đang bỏ lỡ cơ hội tạo ra 1.35 tỷ VND GDP.
    
    **b) Vì sao R&D có hệ số tác động cao nhất nhưng lại có ràng buộc tối thiểu thấp nhất?**  
    R&D tạo ra tác động lan tỏa lớn nhất về dài hạn, nhưng mang tính rủi ro cao và không thể hấp thụ được lượng vốn quá lớn nếu thiếu nền tảng (hạ tầng, nhân lực). Ràng buộc tối thiểu thấp phản ánh nguyên tắc thận trọng: R&D cần đi đôi với năng lực thực tế.
    
    **c) Trong thực tiễn quản lý, tỷ lệ 35% công nghệ chiến lược có khả thi không?**  
    Tỷ lệ 35% dành riêng cho AI và R&D là một con số vô cùng tham vọng đối với cấu trúc ngân sách của một quốc gia đang phát triển như Việt Nam. Nó có thể đối mặt với thách thức thực thi do ưu tiên ngân sách cho cơ sở hạ tầng thiết yếu (đường cao tốc, điện) và an sinh xã hội vẫn đang rất lớn.
    """)
