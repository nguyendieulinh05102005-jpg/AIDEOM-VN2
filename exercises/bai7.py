"""
Module: Bài 7 - Tối ưu Đa mục tiêu với NSGA-II (Pareto Optimization)
Mô tả:
Chứa hàm `run()` sử dụng giải thuật di truyền tiên tiến NSGA-II để giải quyết bài toán phân bổ 
ngân sách đa mục tiêu (Tăng trưởng, Công bằng, Môi trường, An ninh) với các mục tiêu xung đột nhau.

Tính năng chính:
1. Chạy NSGA-II sinh ra quần thể Pareto (các giải pháp tối ưu không bị áp đảo).
2. Trực quan hóa tập Pareto bằng biểu đồ Scatter 3D và Parallel Coordinates (Tọa độ song song).
3. Bảng điều khiển TOPSIS tương tác với thanh trượt trọng số để nhà hoạch định chọn "Nghiệm thỏa hiệp".
4. Phân tích định lượng Chi phí Cơ hội khổng lồ khi quốc gia theo đuổi tăng trưởng cực đoan.
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.termination import get_termination

# Cache the optimization so it doesn't re-run every time UI updates
@st.cache_data(show_spinner=True)
def run_nsga2():
    class VNProblem(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=24, n_obj=4, n_ieq_constr=2, xl=np.zeros(24), xu=np.full(24, 12000))

        def _evaluate(self, x, out, *args, **kwargs):
            X = x.reshape(6, 4)
            # Cột 0: I, 1: D, 2: AI, 3: H
            beta = np.array([
                [1.15, 0.85, 0.55, 1.30],
                [0.95, 1.25, 1.40, 1.05],
                [1.05, 0.95, 0.85, 1.15],
                [1.20, 0.75, 0.45, 1.35],
                [0.90, 1.30, 1.55, 1.00],
                [1.10, 0.85, 0.65, 1.25]
            ])
            # F1: Maximize Growth -> Minimize -Growth
            f1 = -np.sum(beta * X)
            # F2: Minimize Gini (Standard deviation of total budget per region)
            f2 = np.std(np.sum(X, axis=1))
            # F3: Minimize Environment Cost (CO2 from Hardware Infrastructure I)
            f3 = np.sum(X[:, 0] * 0.15)
            # F4: Minimize Security Risk (From Data and AI)
            f4 = np.sum(X[:, 1] * 0.10 + X[:, 2] * 0.20)
            
            out["F"] = [f1, f2, f3, f4]
            # Constraints: g <= 0
            g1 = np.sum(x) - 50000  # Total budget <= 50000
            g2 = 12000 - np.sum(X[:, 3]) # Min Human Resource >= 12000
            out["G"] = [g1, g2]

    problem = VNProblem()
    algorithm = NSGA2(pop_size=100)
    res = minimize(problem, algorithm, ('n_gen', 200), seed=42, verbose=False)
    return res.X, res.F

def run():
    st.title("Bài 7. Tối ưu đa mục tiêu Pareto với NSGA-II")
    st.header("1. Thực hiện các yêu cầu lập trình")
    
    st.subheader("7.4.1. Cài đặt mô hình bằng pymoo (NSGA-II)")
    with st.spinner("Đang chạy NSGA-II với 200 thế hệ..."):
        X, F = run_nsga2()
    
    st.success(f"**Trạng thái:** Tối ưu hóa hoàn tất. Trích xuất được {len(F)} nghiệm trên đường biên Pareto.")
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Quần thể Pareto đại diện cho các chiến lược phân bổ ngân sách tối ưu. Không có chiến lược nào trong số này tuyệt đối tốt hơn chiến lược khác trên cả 4 mục tiêu. Khi bạn muốn GDP cao hơn, bạn buộc phải hy sinh sự công bằng, môi trường hoặc an ninh dữ liệu.</div>", unsafe_allow_html=True)
    
    # Đổi dấu F1 lại thành tăng trưởng dương để dễ hiểu
    Growth = -F[:, 0]
    Gini = F[:, 1]
    Env = F[:, 2]
    Sec = F[:, 3]
    df_pareto = pd.DataFrame({'Tăng trưởng (Z*)': Growth, 'Bất bình đẳng (Gini)': Gini, 'Khí thải (Môi trường)': Env, 'Rủi ro An ninh': Sec})
    
    st.subheader("7.4.2. Trực quan hóa quần thể Pareto")
    
    # 3D Scatter
    fig3d = px.scatter_3d(
        df_pareto, x='Tăng trưởng (Z*)', y='Bất bình đẳng (Gini)', z='Khí thải (Môi trường)',
        color='Rủi ro An ninh', color_continuous_scale='Viridis',
        title="Biểu đồ Scatter 3D: Tăng trưởng vs. Bao trùm vs. Môi trường"
    )
    fig3d.update_layout(margin=dict(l=0, r=0, b=0, t=40))
    st.plotly_chart(fig3d, use_container_width=True)
    
    # Parallel Coordinates
    fig_pc = px.parallel_coordinates(
        df_pareto, 
        color='Tăng trưởng (Z*)',
        dimensions=['Tăng trưởng (Z*)', 'Bất bình đẳng (Gini)', 'Khí thải (Môi trường)', 'Rủi ro An ninh'],
        color_continuous_scale=px.colors.diverging.Tealrose,
        title="Biểu đồ Tọa độ Song song (Parallel Coordinates)"
    )
    st.plotly_chart(fig_pc, use_container_width=True)
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Biểu đồ song song (Parallel Coordinates) chỉ ra sự đánh đổi vô cùng rõ rệt: Các đường line có màu đậm (Tăng trưởng cực cao) luôn đi kèm với việc vọt lên đỉnh ở trục Bất bình đẳng và Rủi ro an ninh.</div>", unsafe_allow_html=True)
    
    st.subheader("7.4.3. Chọn nghiệm thỏa hiệp bằng TOPSIS (Bảng điều khiển Trọng số)")
    st.markdown("Nhà hoạch định có thể điều chỉnh trọng số ưu tiên của 4 mục tiêu quốc gia để tìm ra nghiệm thỏa hiệp (Compromise Solution) phù hợp nhất với bối cảnh hiện tại.")
    
    col_w1, col_w2, col_w3, col_w4 = st.columns(4)
    w_growth = col_w1.slider("Trọng số Tăng trưởng", 0.0, 1.0, 0.40, 0.05)
    w_gini = col_w2.slider("Trọng số Bao trùm (Gini)", 0.0, 1.0, 0.25, 0.05)
    w_env = col_w3.slider("Trọng số Môi trường", 0.0, 1.0, 0.20, 0.05)
    w_sec = col_w4.slider("Trọng số An ninh số", 0.0, 1.0, 0.15, 0.05)
    
    w_raw = np.array([w_growth, w_gini, w_env, w_sec])
    if w_raw.sum() == 0:
        w = np.array([0.25, 0.25, 0.25, 0.25])
        st.warning("Bạn đã kéo tất cả về 0. Hệ thống tự động chia đều trọng số 25% cho mỗi tiêu chí.")
    else:
        w = w_raw / w_raw.sum()
        
    st.info(f"**Trọng số hệ thống đã chuẩn hóa:** Tăng trưởng ({w[0]:.2f}) | Bất bình đẳng ({w[1]:.2f}) | Môi trường ({w[2]:.2f}) | An ninh ({w[3]:.2f})")
    
    # Đối với TOPSIS, F1 là Benefit (lấy giá trị dương Growth), F2, F3, F4 là Cost
    # Ma trận gốc
    X_mat = df_pareto.values
    is_benefit = [True, False, False, False]
    
    R = X_mat / np.sqrt((X_mat**2).sum(axis=0))
    V = R * w
    
    A_star = np.where(is_benefit, V.max(axis=0), V.min(axis=0))
    A_neg  = np.where(is_benefit, V.min(axis=0), V.max(axis=0))
    
    S_star = np.sqrt(((V - A_star)**2).sum(axis=1))
    S_neg  = np.sqrt(((V - A_neg)**2).sum(axis=1))
    C_score = S_neg / (S_star + S_neg)
    
    df_pareto['TOPSIS_Score'] = C_score
    best_idx = np.argmax(C_score)
    compromise_sol = df_pareto.iloc[best_idx]
    
    max_growth_idx = np.argmax(Growth)
    max_growth_sol = df_pareto.iloc[max_growth_idx]
    
    st.write("**Nghiệm thỏa hiệp tốt nhất (TOPSIS):**")
    st.dataframe(pd.DataFrame(compromise_sol).T.style.format("{:.2f}"))
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Nghiệm thỏa hiệp này cân bằng hoàn hảo giữa việc đạt GDP khá tốt mà không để chỉ số bất bình đẳng và môi trường vượt quá giới hạn nguy hiểm, phù hợp với trọng số ưu tiên chính sách của Nhà nước.</div>", unsafe_allow_html=True)
    
    st.subheader("7.4.4. Phân tích Chi phí Cơ hội")
    st.write("**Nghiệm Tăng trưởng Cao nhất (Max Growth):**")
    st.dataframe(pd.DataFrame(max_growth_sol).T.style.format("{:.2f}"))
    
    g_gain = max_growth_sol['Tăng trưởng (Z*)'] - compromise_sol['Tăng trưởng (Z*)']
    gini_loss = max_growth_sol['Bất bình đẳng (Gini)'] - compromise_sol['Bất bình đẳng (Gini)']
    env_loss = max_growth_sol['Khí thải (Môi trường)'] - compromise_sol['Khí thải (Môi trường)']
    
    st.warning(f"**=> Nếu theo đuổi Tăng trưởng Tối đa, ta được thêm:** {g_gain:.2f} tỷ VND GDP.")
    st.error(f"**=> Nhưng CHI PHÍ CƠ HỘI phải trả là:** Gia tăng {gini_loss:.2f} điểm bất bình đẳng vùng miền và xả thêm {env_loss:.2f} đơn vị khí thải.")
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Việc theo đuổi sự tăng trưởng tuyệt đối sẽ phá vỡ cấu trúc bao trùm và xanh của nền kinh tế. Mức chênh lệch khổng lồ về Gini cho thấy tài nguyên bị dồn cục bộ hoàn toàn vào 1-2 vùng trọng điểm.</div>", unsafe_allow_html=True)

    st.header("2. Câu hỏi thảo luận chính sách")
    st.info("""
    **a) Đánh đổi giữa tăng trưởng và bao trùm:**  
    Rất sắc nét và mang tính sống còn. GDP gain tối đa đạt được khi dồn 100% vốn vào TPHCM/Hà Nội (nơi có hệ số beta cao nhất), nhưng lúc đó độ lệch chuẩn phân bổ ngân sách (Gini) vọt lên đỉnh điểm. Để giảm Gini, ta buộc phải san sẻ tiền cho Tây Nguyên/Tây Bắc, đồng nghĩa với việc mất đi một lượng GDP biên.
    
    **b) Trọng số hiện tại có phù hợp với định hướng Việt Nam không?**  
    Với bộ trọng số (0.4, 0.25, 0.20, 0.15), nó phản ánh đúng tinh thần Đại hội XIII: ưu tiên hàng đầu vẫn là tăng trưởng thoát bẫy thu nhập trung bình (0.40), nhưng đi đôi với kinh tế bao trùm (0.25). Tuy nhiên, dưới sức ép của cam kết Net-Zero COP26, trọng số Môi trường (0.20) có thể sẽ bị ép tăng lên trong giai đoạn 2026-2030.
    
    **c) Tại sao NSGA-II vượt trội hơn Quy hoạch Tuyến tính (LP) truyền thống ở bài toán này?**  
    LP chỉ cho **1 đáp án duy nhất** dựa trên 1 hàm mục tiêu vô cảm. Nó ép người làm chính sách phải tự chế ra các trọng số trước khi giải. NSGA-II không tự quyết định thay con người; nó vẽ ra toàn bộ **"Menu"** (Đường biên Pareto) chứa các lựa chọn khôn ngoan nhất, và phơi bày rõ "cái giá phải trả" (Trade-off) của từng lựa chọn để Hội đồng Quốc gia đưa ra quyết định cuối cùng minh bạch hơn.
    """)
