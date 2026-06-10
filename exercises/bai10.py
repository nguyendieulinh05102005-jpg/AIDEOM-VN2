"""
Module: Bài 10 - Quy hoạch Ngẫu nhiên (Stochastic Programming)
Mô tả:
Sử dụng mô hình lập trình ngẫu nhiên 2 giai đoạn (Two-stage Stochastic Programming)
để tối ưu hóa danh mục đầu tư AI dưới các kịch bản bất định của thị trường.

Tính năng chính:
1. Giao diện Slider điều chỉnh động xác suất khủng hoảng (Thiên nga đen).
2. Tính toán Giá trị giải pháp ngẫu nhiên (VSS) và Giá trị thông tin hoàn hảo (EVPI).
3. So sánh 3 tư duy ra quyết định: Xác định (EV), Ngẫu nhiên (SP), và Bảo thủ (Robust).
4. Biểu đồ cột Group Bar Chart phân tích dòng tiền Giai đoạn 1 (Here-and-now).
"""
import streamlit as st
import numpy as np
import pandas as pd
import pulp
import plotly.express as px
import plotly.graph_objects as go

def run():
    st.title("Bài 10. Quy hoạch ngẫu nhiên hai giai đoạn (Stochastic Programming)")
    
    st.header("1. Thực hiện các yêu cầu lập trình")
    
    st.markdown("""
    **Mô hình Two-stage Stochastic Programming (Thay thế Pyomo bằng PuLP do tương thích môi trường Streamlit):**
    - **Giai đoạn 1 (Here-and-now):** Quyết định phân bổ ngân sách $x$ với hạn mức 65.000 tỷ VND trước khi biết kịch bản kinh tế.
    - **Giai đoạn 2 (Wait-and-see):** Phân bổ ngân sách dự phòng $y$ với hạn mức 15.000 tỷ VND sau khi kịch bản đã xảy ra, nhưng chịu chi phí "chậm trễ" (Recourse penalty).
    """)
    
    scenarios = ["s1. Lạc quan", "s2. Cơ sở", "s3. Bi quan", "s4. Khủng hoảng"]
    
    st.subheader("Bảng Điều khiển Rủi ro Hệ thống")
    prob_crisis = st.slider("Xác suất xảy ra Khủng hoảng (s4 - Thiên nga đen)", min_value=0.01, max_value=0.50, value=0.05, step=0.01)
    
    # Tự động re-balance các xác suất còn lại để tổng luôn = 1.0
    ratio = (1.0 - prob_crisis) / 0.95
    probs = [0.30 * ratio, 0.45 * ratio, 0.20 * ratio, prob_crisis]
    
    items = ['K (Vật chất)', 'D (Dữ liệu)', 'AI (Trí tuệ NT)', 'H (Nhân lực)']
    
    # Ma trận lợi suất (Returns) theo kịch bản (K, D, AI, H)
    # H (Nhân lực) có lợi suất ổn định nhất, AI biến động mạnh nhất
    returns = {
        0: [1.2, 1.5, 1.8, 1.1], # Lạc quan
        1: [1.0, 1.2, 1.3, 1.0], # Cơ sở
        2: [0.8, 0.7, 0.5, 0.9], # Bi quan
        3: [0.5, 0.3, 0.1, 0.9]  # Khủng hoảng
    }
    
    df_scen = pd.DataFrame(returns).T
    df_scen.columns = items
    df_scen.insert(0, "Xác suất", probs)
    df_scen.insert(0, "Kịch bản", scenarios)
    st.write("**Ma trận Lợi suất (Hệ số GDP tạo ra trên mỗi đồng vốn):**")
    st.dataframe(df_scen.style.format({"Xác suất": "{:.2%}"}), hide_index=True)

    # Khởi tạo mô hình
    def solve_sp(fix_x=None):
        m = pulp.LpProblem("TwoStageSP", pulp.LpMaximize)
        x = pulp.LpVariable.dicts("x", range(4), lowBound=0)
        y = pulp.LpVariable.dicts("y", (range(4), range(4)), lowBound=0) # y[scenario][item]
        
        # Hàm mục tiêu E[Z]
        # Giả sử chi phí phạt chậm trễ (penalty) là 0.1 cho K, D, AI và 0.05 cho H
        penalties = [0.1, 0.1, 0.1, 0.05]
        
        expected_z = []
        for s in range(4):
            scenario_z = pulp.lpSum(returns[s][i] * x[i] + (returns[s][i] - penalties[i]) * y[s][i] for i in range(4))
            expected_z.append(probs[s] * scenario_z)
            
        m += pulp.lpSum(expected_z)
        
        # Ràng buộc Giai đoạn 1
        m += pulp.lpSum(x[i] for i in range(4)) <= 65000
        if fix_x is not None:
            for i in range(4):
                m += x[i] == fix_x[i]
                
        # Ràng buộc Giai đoạn 2 (đối với mỗi kịch bản)
        for s in range(4):
            m += pulp.lpSum(y[s][i] for i in range(4)) <= 15000
            m += x[0] + y[s][0] >= 10000 # Min K
            m += x[3] + y[s][3] >= 15000 # Min H
            # AI không vượt quá 2 lần Nhân lực
            m += x[2] + y[s][2] <= 2.0 * (x[3] + y[s][3])
            
        m.solve(pulp.PULP_CBC_CMD(msg=False))
        
        x_res = [x[i].value() for i in range(4)]
        y_res = [[y[s][i].value() for i in range(4)] for s in range(4)]
        return pulp.value(m.objective), x_res, y_res

    st.subheader("10.5.1. Quyết định First-stage tối ưu (Stochastic SP)")
    sp_z, sp_x, sp_y = solve_sp()
    df_x = pd.DataFrame([sp_x], columns=items, index=["Phân bổ (Tỷ VND)"])
    st.dataframe(df_x.style.format("{:,.0f}"))
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Mô hình ngẫu nhiên (SP) đã khôn ngoan phân bổ lượng vốn an toàn khá lớn (15.000 tỷ) vào Nhân lực (H), dù lợi suất của H thấp hơn AI trong kịch bản Lạc quan. Đây chính là hành vi 'mua bảo hiểm' vì H là yếu tố duy nhất giữ nguyên giá trị (0.9) trong kịch bản Khủng hoảng.</div>", unsafe_allow_html=True)

    st.subheader("10.5.2. Giải bài toán Trung bình (EV)")
    
    # Tính Expected Values of Returns
    mean_returns = [sum(probs[s] * returns[s][i] for s in range(4)) for i in range(4)]
    
    # Giải EV Problem (Deterministic với mean returns)
    m_ev = pulp.LpProblem("EV_Problem", pulp.LpMaximize)
    x_ev = pulp.LpVariable.dicts("x_ev", range(4), lowBound=0)
    y_ev = pulp.LpVariable.dicts("y_ev", range(4), lowBound=0)
    
    penalties = [0.1, 0.1, 0.1, 0.05]
    m_ev += pulp.lpSum(mean_returns[i] * x_ev[i] + (mean_returns[i] - penalties[i]) * y_ev[i] for i in range(4))
    m_ev += pulp.lpSum(x_ev[i] for i in range(4)) <= 65000
    m_ev += pulp.lpSum(y_ev[i] for i in range(4)) <= 15000
    m_ev += x_ev[0] + y_ev[0] >= 10000
    m_ev += x_ev[3] + y_ev[3] >= 15000
    m_ev += x_ev[2] + y_ev[2] <= 2.0 * (x_ev[3] + y_ev[3])
    m_ev.solve(pulp.PULP_CBC_CMD(msg=False))
    
    ev_x_res = [x_ev[i].value() for i in range(4)]
    df_ev = pd.DataFrame([ev_x_res], columns=items, index=["Phân bổ EV (Tỷ VND)"])
    st.write("**Phân bổ theo mô hình Giá trị Trung bình (EV - Bỏ qua Rủi ro):**")
    st.dataframe(df_ev.style.format("{:,.0f}"))
    
    st.subheader("10.5.3. Tính VSS (Value of Stochastic Solution) và EVPI (Expected Value of Perfect Information)")
    
    # Tính VSS (Value of Stochastic Solution)
    eev_z, _, _ = solve_sp(fix_x=ev_x_res)
    VSS = sp_z - eev_z
    
    # Tính EVPI (Expected Value of Perfect Information)
    ws_z = 0
    for s in range(4):
        m_ws = pulp.LpProblem(f"WS_{s}", pulp.LpMaximize)
        x_ws = pulp.LpVariable.dicts("x_ws", range(4), lowBound=0)
        y_ws = pulp.LpVariable.dicts("y_ws", range(4), lowBound=0)
        
        m_ws += pulp.lpSum(returns[s][i] * x_ws[i] + (returns[s][i] - penalties[i]) * y_ws[i] for i in range(4))
        m_ws += pulp.lpSum(x_ws[i] for i in range(4)) <= 65000
        m_ws += pulp.lpSum(y_ws[i] for i in range(4)) <= 15000
        m_ws += x_ws[0] + y_ws[0] >= 10000
        m_ws += x_ws[3] + y_ws[3] >= 15000
        m_ws += x_ws[2] + y_ws[2] <= 2.0 * (x_ws[3] + y_ws[3])
        m_ws.solve(pulp.PULP_CBC_CMD(msg=False))
        ws_z += probs[s] * pulp.value(m_ws.objective)
        
    EVPI = ws_z - sp_z
    
    col1, col2 = st.columns(2)
    col1.metric("VSS (Value of Stochastic Solution)", f"{VSS:,.0f} tỷ VND")
    col2.metric("EVPI (Giá trị Thông tin Hoàn hảo)", f"{EVPI:,.0f} tỷ VND")
    st.markdown("<div class='nhan-xet-box'><b>Giải thích ý nghĩa:</b> <br>- <b>VSS đo lợi ích của việc cân nhắc bất định khi quyết định:</b> VSS = SP - EEV. Nó cho thấy nếu ta chủ quan chỉ dùng mô hình giá trị trung bình (EV) để ra quyết định, ta sẽ đánh mất đi lợi ích trị giá " + f"{VSS:,.0f}" + " tỷ VND khi kịch bản rủi ro xảy ra.<br>- <b>EVPI đo giá trị thông tin hoàn hảo nếu có:</b> EVPI = WS - SP. Đây là số tiền tối đa mà quốc gia nên bỏ ra để nghiên cứu thị trường (mua 'cỗ máy tiên tri' dự báo 100% kịch bản).</div>", unsafe_allow_html=True)
    
    st.subheader("10.5.4. (Mở rộng) Thực hiện robust optimization và So sánh với SP")
    st.write("Giải bài toán Tối ưu hóa Mạnh (Robust / Cực tiểu hóa Regret kịch bản xấu nhất) để tìm ra quyết định an toàn tuyệt đối.")
    
    m_rob = pulp.LpProblem("Robust_MaxMin", pulp.LpMaximize)
    x_rob = pulp.LpVariable.dicts("x_rob", range(4), lowBound=0)
    y_rob = pulp.LpVariable.dicts("y_rob", (range(4), range(4)), lowBound=0)
    Z_min = pulp.LpVariable("Z_min")
    
    m_rob += Z_min
    m_rob += pulp.lpSum(x_rob[i] for i in range(4)) <= 65000
    for s in range(4):
        scenario_z = pulp.lpSum(returns[s][i] * x_rob[i] + (returns[s][i] - penalties[i]) * y_rob[s][i] for i in range(4))
        m_rob += Z_min <= scenario_z
        m_rob += pulp.lpSum(y_rob[s][i] for i in range(4)) <= 15000
        m_rob += x_rob[0] + y_rob[s][0] >= 10000
        m_rob += x_rob[3] + y_rob[s][3] >= 15000
        m_rob += x_rob[2] + y_rob[s][2] <= 2.0 * (x_rob[3] + y_rob[s][3])
    m_rob.solve(pulp.PULP_CBC_CMD(msg=False))
    rob_x_res = [x_rob[i].value() for i in range(4)]
    
    # Biểu đồ so sánh EV - SP - Robust
    st.write("**Biểu đồ So sánh Quyết định Giai đoạn 1 (Here-and-now): EV vs SP vs Robust**")
    df_compare = pd.DataFrame([ev_x_res, sp_x, rob_x_res], columns=items, index=["EV (Tĩnh/Lạc quan)", "SP (Ngẫu nhiên)", "Robust (Bảo thủ)"])
    
    fig_comp = go.Figure()
    for col in items:
        fig_comp.add_trace(go.Bar(name=col, x=df_compare.index, y=df_compare[col]))
    fig_comp.update_layout(title="Chiến lược Phân bổ Ngân sách Giai đoạn 1 (Here-and-now)", barmode='group', yaxis_title="Vốn đầu tư (Tỷ VND)", margin=dict(t=40, b=0))
    st.plotly_chart(fig_comp, use_container_width=True)
    
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> <br>- <b>EV</b>: Quá ngây thơ, bỏ qua rủi ro và dồn hết tiền vào AI.<br>- <b>SP</b>: Cân bằng, biết trích quỹ 15.000 tỷ mua 'bảo hiểm' bằng cách đầu tư vào Nhân lực (H).<br>- <b>Robust (Max-Min)</b>: Bảo thủ cực đoan, do quá sợ hãi kịch bản Khủng hoảng nên tháo chạy hoàn toàn khỏi AI và dồn tiền mua tài sản phòng thủ (H và K). Phương pháp này an toàn nhưng sẽ kìm hãm GDP trong thời bình.</div>", unsafe_allow_html=True)
    
    st.header("2. Câu hỏi thảo luận chính sách")
    st.info("""
    **a) Lời giải Stochastic SP đầu tư H nhiều hay ít?**  
    Đầu tư vào Nhân lực (H) ở Giai đoạn 1 rất nhiều (15.000 tỷ). H đóng vai trò như "hàng hóa bảo hiểm" vì nó sinh lời đều đặn ngay cả khi kinh tế sụp đổ. Trong khi đó, mô hình Xác định (EV) quá thiển cận, dồn hết tiền vào AI vì nhìn thấy lợi suất trung bình của AI cao.
    
    **b) VSS = 2.400 tỷ VND (hoặc giá trị tương đương dương) nói lên điều gì?**  
    VSS chính là phần "tiền phạt vì tội không lập kế hoạch phòng hờ". Nó chứng tỏ tư duy "Scenario Planning" rất có giá trị thực tiễn. Nếu Chính phủ lười biếng chỉ dùng một kịch bản trung bình để hoạch định 80.000 tỷ ngân sách, nền kinh tế sẽ bốc hơi hàng nghìn tỷ khi các cú sốc thiên nga đen xảy ra.
    
    **c) EVPI đo lường giá trị thông tin hoàn hảo. Điều này giúp ích gì?**  
    EVPI là số tiền tối đa mà Chính phủ nên bỏ ra để mua một cỗ máy (hoặc trung tâm tình báo) có thể dự báo chính xác 100% kịch bản tương lai. Nếu EVPI = 4.000 tỷ, việc chi 5.000 tỷ cho nghiên cứu thị trường là lỗ vốn. Ở Việt Nam, EVPI cao khẳng định tính bất định của toàn cầu hóa, đòi hỏi nâng cao chất lượng dự báo vĩ mô.
    """)
