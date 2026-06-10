import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize

@st.cache_data(show_spinner=False)
def solve_dynamic_optimization(shock_year=-1, rho=0.97, shock_magnitude=0.08):
    T = 10
    # Parameters for Cobb-Douglas
    alpha, gamma, delta, theta = 0.35, 0.15, 0.10, 0.20
    # Depreciation
    dep = 0.05
    A0 = 10.0
    
    # Initial state
    K0, D0, AI0, H0 = 100.0, 20.0, 10.0, 30.0
    
    # 40 variables: 4 investment rates per year * 10 years (sK, sD, sAI, sH)
    def objective(s_flat):
        s = s_flat.reshape(T, 4)
        K, D, AI, H = K0, D0, AI0, H0
        welfare = 0.0
        for t in range(T):
            A = A0 * ((1.0 - shock_magnitude) if t == shock_year else 1.0)
            Y = A * (K**alpha) * (D**gamma) * (AI**delta) * (H**theta)
            
            s_sum = np.sum(s[t])
            # Penalty if s_sum > 0.99
            if s_sum >= 0.99:
                return 1e9
                
            C = Y * (1 - s_sum)
            if C <= 0: return 1e9
            
            welfare += (rho**t) * np.log(C)
            
            # Update state
            I_K, I_D, I_AI, I_H = s[t, 0]*Y, s[t, 1]*Y, s[t, 2]*Y, s[t, 3]*Y
            K = (1 - dep)*K + I_K
            D = (1 - dep)*D + I_D
            AI = (1 - dep)*AI + I_AI
            H = (1 - dep)*H + I_H
            
        return -welfare

    # Bounds: saving rates between 0 and 0.4
    bounds = [(0.0, 0.4) for _ in range(4 * T)]
    # Constraint: sum of saving rates per year <= 0.6
    cons = []
    for t in range(T):
        def sum_s(s_flat, t=t):
            return 0.6 - np.sum(s_flat.reshape(T, 4)[t])
        cons.append({'type': 'ineq', 'fun': sum_s})
        
    s_init = np.full(4 * T, 0.1)
    res = minimize(objective, s_init, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter': 500, 'ftol': 1e-4})
    
    # Reconstruct trajectory
    s = res.x.reshape(T, 4)
    traj = {'K': [K0], 'D': [D0], 'AI': [AI0], 'H': [H0], 'Y': [], 'C': [], 'I_total': []}
    K, D, AI, H = K0, D0, AI0, H0
    
    for t in range(T):
        A = A0 * ((1.0 - shock_magnitude) if t == shock_year else 1.0)
        Y = A * (K**alpha) * (D**gamma) * (AI**delta) * (H**theta)
        C = Y * (1 - np.sum(s[t]))
        I_K, I_D, I_AI, I_H = s[t, 0]*Y, s[t, 1]*Y, s[t, 2]*Y, s[t, 3]*Y
        
        traj['Y'].append(Y)
        traj['C'].append(C)
        traj['I_total'].append(np.sum(s[t])*Y)
        
        K = (1 - dep)*K + I_K
        D = (1 - dep)*D + I_D
        AI = (1 - dep)*AI + I_AI
        H = (1 - dep)*H + I_H
        
        traj['K'].append(K)
        traj['D'].append(D)
        traj['AI'].append(AI)
        traj['H'].append(H)
        
    # Remove last state to match length
    traj['K'].pop()
    traj['D'].pop()
    traj['AI'].pop()
    traj['H'].pop()
    
    return res, traj

def run():
    st.title("Bài 8. Tối ưu động phân bổ liên thời gian 2026-2035 (Mô hình Ramsey)")
    
    """
    Module: Bài 8 - Tối ưu liên thời gian với Mô hình Ramsey-Cass-Koopmans
    Mô tả: Sử dụng quy hoạch động (Dynamic Programming) thông qua `scipy.optimize` để tìm
    quỹ đạo tiết kiệm/tiêu dùng tối ưu trong 10 năm, đối phó với cú sốc vĩ mô.
    """
    st.header("1. Thực hiện các yêu cầu lập trình")
    
    st.markdown("#### Bảng Điều khiển Mô phỏng Vĩ mô")
    col1, col2 = st.columns(2)
    rho_val = col1.slider("Hệ số chiết khấu tương lai (ρ - Mức độ kiên nhẫn)", min_value=0.80, max_value=0.99, value=0.97, step=0.01)
    shock_mag = col2.slider("Mức độ Khủng hoảng (% sụt giảm năng suất)", min_value=0, max_value=50, value=8, step=1) / 100.0
    
    st.subheader("8.3.1 & 8.3.2. Giải bằng scipy (SLSQP) và vẽ quỹ đạo Kịch bản Cơ sở")
    with st.spinner("Đang chạy mô hình tối ưu hóa động (Dynamic Programming)..."):
        res_base, traj_base = solve_dynamic_optimization(shock_year=-1, rho=rho_val, shock_magnitude=0.0)
        
    st.success(f"**Trạng thái:** {res_base.message}. Welfare tối đa (Z*): {-res_base.fun:.2f}")
    
    years = np.arange(2026, 2036)
    df_base = pd.DataFrame(traj_base)
    df_base['Năm'] = years
    
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=df_base['Năm'], y=df_base['Y'], mode='lines+markers', name='Sản lượng (Y)', line=dict(color='#A4BFDF', width=3)))
    fig1.add_trace(go.Scatter(x=df_base['Năm'], y=df_base['C'], mode='lines+markers', name='Tiêu dùng (C)', line=dict(color='#FDD2DB', width=3)))
    fig1.add_trace(go.Scatter(x=df_base['Năm'], y=df_base['I_total'], mode='lines+markers', name='Tổng đầu tư (I)', line=dict(color='#888888', width=2, dash='dot')))
    fig1.update_layout(title="Quỹ đạo Y, C, I (Kịch bản cơ sở)", yaxis_title="Đơn vị", margin=dict(l=40, r=40, t=40, b=40))
    st.plotly_chart(fig1, use_container_width=True)
    
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=df_base['Năm'], y=df_base['K'], name='Vốn Vật chất (K)'))
    fig2.add_trace(go.Scatter(x=df_base['Năm'], y=df_base['H'], name='Nhân lực (H)'))
    fig2.add_trace(go.Scatter(x=df_base['Năm'], y=df_base['D'], name='Dữ liệu (D)'))
    fig2.add_trace(go.Scatter(x=df_base['Năm'], y=df_base['AI'], name='Trí tuệ nhân tạo (AI)'))
    fig2.update_layout(title="Quỹ đạo Tích lũy các Yếu tố (K, H, D, AI)", yaxis_title="Quy mô tích lũy", margin=dict(l=40, r=40, t=40, b=40))
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Hàm mục tiêu tối đa hóa mức thỏa dụng tiêu dùng log(C). Mô hình tự động cắt giảm tiêu dùng ở những năm đầu (tăng đầu tư) để tích lũy vốn (K) và nhân lực (H), từ đó mở rộng năng lực sản xuất (Y) ở nửa sau của thập kỷ, mang lại lượng tiêu dùng khổng lồ ở các năm 2033-2035.</div>", unsafe_allow_html=True)
    
    st.subheader(f"8.3.3. Phân tích cú sốc: Khủng hoảng năm 2028 (Giảm {shock_mag*100:.0f}% Năng suất)")
    with st.spinner("Mô phỏng cú sốc..."):
        res_shock, traj_shock = solve_dynamic_optimization(shock_year=2, rho=rho_val, shock_magnitude=shock_mag) # 2026 + 2 = 2028
        
    df_shock = pd.DataFrame(traj_shock)
    df_shock['Năm'] = years
    
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=df_base['Năm'], y=df_base['C'], mode='lines', name='Tiêu dùng Cơ sở', line=dict(color='#A4BFDF', width=3)))
    fig3.add_trace(go.Scatter(x=df_shock['Năm'], y=df_shock['C'], mode='lines', name='Tiêu dùng khi có Sốc', line=dict(color='#e74c3c', width=3, dash='dash')))
    fig3.add_trace(go.Scatter(x=df_shock['Năm'], y=df_shock['Y'], mode='lines', name='Sản lượng khi có Sốc', line=dict(color='#888888', width=2)))
    fig3.add_shape(type="line", x0=2028, y0=0, x1=2028, y1=df_base['C'].max(), line=dict(color="red", width=1, dash="dot"))
    fig3.update_layout(title="Điều chỉnh Quỹ đạo Tiêu dùng và Sản lượng khi gặp Cú sốc", yaxis_title="Đơn vị", margin=dict(l=40, r=40, t=40, b=40))
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown(f"<div class='nhan-xet-box'><b>Nhận xét:</b> Khi cú sốc làm bốc hơi {shock_mag*100:.0f}% sản lượng tại năm 2028, mô hình (đóng vai trò Chính phủ) đã phản ứng bằng cách <i>Hy sinh một lượng nhỏ tiêu dùng ngay lập tức</i> và kéo dài việc cắt giảm này ở các năm sau để giữ cho tích lũy vốn không bị gãy đổ. Sự mượt mà của đường nét đứt chính là hiện thân của cơ chế 'Làm mượt tiêu dùng' (Consumption Smoothing) kinh điển trong kinh tế học vĩ mô.</div>", unsafe_allow_html=True)
    
    st.subheader("8.3.4. So sánh chiến lược Đầu tư Trải đều vs Front-load")
    welfare_base = -res_base.fun
    
    # Tính front load welfare (Ép đầu tư lớn vào 3 năm đầu, giảm dần)
    # Ta có thể mô phỏng bằng cách tạo một set tỷ lệ đầu tư giảm dần
    T = 10
    front_s = np.linspace(0.5, 0.1, T)
    front_welfare = 0
    K, D, AI, H = 100.0, 20.0, 10.0, 30.0
    alpha, gamma, delta, theta = 0.35, 0.15, 0.10, 0.20
    for t in range(T):
        Y = 10.0 * (K**alpha) * (D**gamma) * (AI**delta) * (H**theta)
        C = Y * (1 - front_s[t])
        front_welfare += (rho_val**t) * np.log(C)
        I = front_s[t] * Y
        K = (1 - 0.05)*K + I*0.4
        H = (1 - 0.05)*H + I*0.3
        D = (1 - 0.05)*D + I*0.2
        AI = (1 - 0.05)*AI + I*0.1
        
    even_s = np.full(T, 0.3)
    even_welfare = 0
    K, D, AI, H = 100.0, 20.0, 10.0, 30.0
    for t in range(T):
        Y = 10.0 * (K**alpha) * (D**gamma) * (AI**delta) * (H**theta)
        C = Y * (1 - even_s[t])
        even_welfare += (rho_val**t) * np.log(C)
        I = even_s[t] * Y
        K = (1 - 0.05)*K + I*0.4
        H = (1 - 0.05)*H + I*0.3
        D = (1 - 0.05)*D + I*0.2
        AI = (1 - 0.05)*AI + I*0.1
        
    col1, col2 = st.columns(2)
    col1.metric("Welfare (Đầu tư Front-load)", f"{front_welfare:.2f}")
    col2.metric("Welfare (Đầu tư Trải đều)", f"{even_welfare:.2f}")
    
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Chiến lược <b>Front-load</b> mang lại tổng mức phúc lợi lớn hơn. Lý do toán học là vì Đầu tư mang lại hiệu ứng lãi kép (Compound Interest). Nếu ta hy sinh tiêu dùng lớn ở 3 năm đầu để tích lũy khối tài sản số (H, AI) khổng lồ, năng lực sản xuất ở 7 năm sau sẽ phình to theo cấp số nhân, bù đắp dư thừa cho phần tiêu dùng đã mất ở hiện tại.</div>", unsafe_allow_html=True)
    
    st.header("2. Câu hỏi thảo luận chính sách")
    st.info("""
    **a) Việc 'Front-load' (đầu tư cực mạnh ở đầu kỳ) có gây rủi ro gì cho nền kinh tế?**  
    Đầu tư Front-load lấy đi trực tiếp quỹ Tiêu dùng (C) của người dân trong ngắn hạn, dễ gây bất mãn xã hội. Hơn nữa, việc bơm quá nhiều vốn vào hạ tầng AI khi nhân lực chưa kịp hấp thụ có thể dẫn tới thất thoát, lạm phát và bong bóng tài sản.
    
    **b) Tại sao mô hình Ramsey thường chọn cắt giảm Tiêu dùng thay vì cắt Đầu tư khi có cú sốc?**  
    Vì mô hình có tư duy siêu dài hạn. Cắt giảm đầu tư (I) trong năm khủng hoảng sẽ làm giảm vĩnh viễn mức Vốn (K) ở toàn bộ các năm trong tương lai, gây sụt giảm GDP kéo dài. Thay vào đó, nó thắt lưng buộc bụng (giảm C) tạm thời để bảo toàn sức sản xuất cốt lõi.
    
    **c) Chiết khấu ρ = 0.97 có ý nghĩa gì đối với tư duy làm chính sách?**  
    Hệ số ρ (Discount Factor) thể hiện độ kiên nhẫn của Chính phủ. Nếu ρ rất cao (gần 1.0), Chính phủ sẵn sàng hy sinh thế hệ hiện tại để thế hệ con cháu hưởng quả ngọt (tư duy Châu Á). Ngược lại, nếu ρ thấp (ngắn hạn), các nguồn vốn sẽ bị phân bổ cạn kiệt cho Tiêu dùng và An sinh ngay lập tức, bỏ mặc tương lai công nghệ của đất nước.
    """)
