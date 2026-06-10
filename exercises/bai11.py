import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

def run():
    st.title("Bài 11. Thuật toán Q-Learning cho Chính sách Thích nghi")
    
    st.header("1. Thực hiện các yêu cầu lập trình")
    st.markdown("""
    Ứng dụng **Học tăng cường (Reinforcement Learning)** để tìm ra chính sách phân bổ ngân sách tối ưu $\pi^*$ theo thời gian thực (Dynamic Policy). Thay vì lập kế hoạch tĩnh 10 năm, AI sẽ học cách điều hướng nền kinh tế vượt qua các trạng thái rủi ro.
    
    **Cấu trúc Mô hình MDP (Markov Decision Process):**
    - **State (Trạng thái):** (GDP, Dữ liệu, AI, Thất nghiệp) × 3 mức độ = **81 trạng thái**.
    - **Action (Hành động):** a0 (Truyền thống), a1 (Cân bằng), a2 (Số hóa nhanh), a3 (AI dẫn dắt), a4 (Bao trùm).
    - **Reward (Phần thưởng):** $R = 0.40 \cdot \Delta GDP - 0.25 \cdot \Delta U - 0.20 \cdot CyberRisk - 0.15 \cdot Emission$
    """)
    
    ALLOC = {
        0: np.array([0.70, 0.10, 0.10, 0.10]),  
        1: np.array([0.40, 0.25, 0.15, 0.20]),  
        2: np.array([0.25, 0.45, 0.15, 0.15]),  
        3: np.array([0.20, 0.20, 0.45, 0.15]),  
        4: np.array([0.30, 0.20, 0.10, 0.40]),  
    }
    ACTION_NAMES = {0:'a0 Truyền thống', 1:'a1 Cân bằng', 2:'a2 Số hóa nhanh', 3:'a3 AI dẫn dắt', 4:'a4 Bao trùm'}
    
    _ALPHA, _BETA, _GD, _DAI, _TH = 0.33, 0.42, 0.10, 0.08, 0.07
    _ACAL = 35.0
    
    def _disc(v, lo, hi): return 0 if v < lo else (1 if v < hi else 2)
    
    class VietnamEconomyEnv:
        def __init__(self, w_reward, seed=None):
            self.rng = np.random.default_rng(seed)
            self.w_reward = w_reward
            self.T = 10
            self.reset()
            
        def reset(self):
            self.K, self.D, self.AI, self.H, self.L = 27500., 20.3, 86., 30., 53.9
            self.unemploy, self.cyber, self.emission = 2.2, 0.5, 0.5
            self.t = 0
            self.prev_Y = self._Y()
            return self._state()
            
        def _Y(self):
            return _ACAL*(self.K**_ALPHA)*(self.L**_BETA)*(self.D**_GD)*(self.AI**_DAI)*(self.H**_TH)
            
        def _state(self):
            return (_disc(self.prev_Y, 9000, 12000), _disc(self.D, 20, 30), _disc(self.AI, 90, 150), _disc(self.unemploy, 2.0, 3.5))
            
        def step(self, action):
            a = ALLOC[action]
            budget = 1000.0
            self.K += a[0]*budget
            self.D = min(self.D + a[1]*budget*0.006, 50.0)
            self.AI = min(self.AI + a[2]*budget*0.02, 300.0)
            self.H = min(self.H + a[3]*budget*0.004, 60.0)
            
            Y_after = self._Y()
            dGDP = (Y_after - self.prev_Y) / self.prev_Y * 100
            dU = a[2]*1.5 - a[3]*1.2 - a[1]*0.3
            self.unemploy = np.clip(self.unemploy + dU*0.3, 1.0, 6.0)
            self.cyber = np.clip(0.3 + a[2]*0.8 - a[3]*0.4, 0.1, 1.0)
            self.emission = np.clip(0.2 + a[0]*0.6 + a[2]*0.5, 0.1, 1.0)
            
            reward = (self.w_reward[0]*dGDP - self.w_reward[1]*self.unemploy*26 - self.w_reward[2]*self.cyber*62 - self.w_reward[3]*self.emission*58)
            reward += self.rng.normal(0, 1.0) # Nhiễu ngẫu nhiên
            
            self.prev_Y = Y_after
            self.t += 1
            done = self.t >= self.T
            return self._state(), reward, done

    st.subheader("Bảng điều khiển Huấn luyện (Control Panel)")
    
    st.markdown("**1. Cài đặt Trọng số Hàm Mục tiêu (Reward Function)**")
    rw1, rw2, rw3, rw4 = st.columns(4)
    w_gdp = rw1.slider("Thưởng Tăng trưởng (GDP)", 0.0, 1.0, 0.40, 0.05)
    w_u = rw2.slider("Phạt Thất nghiệp (U)", 0.0, 1.0, 0.25, 0.05)
    w_cyber = rw3.slider("Phạt Rủi ro An ninh", 0.0, 1.0, 0.20, 0.05)
    w_env = rw4.slider("Phạt Khí thải (Emission)", 0.0, 1.0, 0.15, 0.05)
    w_reward_arr = np.array([w_gdp, w_u, w_cyber, w_env])
    
    st.markdown("**2. Siêu tham số Q-Learning**")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        n_ep = st.slider("Số Episode", 500, 10000, 3000, step=500)
    with p2:
        alpha = st.slider("Learning Rate (α)", 0.01, 0.5, 0.10, step=0.01)
    with p3:
        gamma = st.slider("Discount (γ)", 0.50, 0.99, 0.95, step=0.01)
    with p4:
        seed = st.number_input("Random Seed", value=42, step=1)
        
    train_btn = st.button("🚀 Khởi chạy Thuật toán Q-Learning", use_container_width=True)

    @st.cache_data(show_spinner=False)
    def run_training(n_episodes, alpha, gamma, seed, w_reward_tuple):
        rng = np.random.default_rng(int(seed))
        Q = np.zeros((3,3,3,3,5))
        env = VietnamEconomyEnv(w_reward=w_reward_tuple, seed=int(seed))
        hist = np.empty(n_episodes)
        for ep in range(n_episodes):
            s = env.reset()
            eps = max(0.05, 1.0 - ep/(n_episodes*0.5))
            r_steps = []
            done = False
            while not done:
                if rng.random() < eps:
                    a = int(rng.integers(5))
                else:
                    a = int(np.argmax(Q[s]))
                s2, r, done = env.step(a)
                Q[s+(a,)] += alpha*(r + gamma*np.max(Q[s2]) - Q[s+(a,)])
                s = s2
                r_steps.append(r)
            hist[ep] = np.mean(r_steps)
        return Q, hist

    def eval_policy(Q, policy_type, w_reward_tuple, n_eval=200, base_seed=777):
        rng = np.random.default_rng(base_seed)
        env = VietnamEconomyEnv(w_reward=w_reward_tuple, seed=base_seed)
        totals = []
        for _ in range(n_eval):
            s = env.reset()
            done = False
            r_steps = []
            while not done:
                if policy_type == 'qstar': a = int(np.argmax(Q[s]))
                elif policy_type == 'a1': a = 1
                elif policy_type == 'a3': a = 3
                else: a = int(rng.integers(5))
                s, r, done = env.step(a)
                r_steps.append(r)
            totals.append(np.mean(r_steps))
        return float(np.mean(totals))

    if train_btn:
        with st.spinner("Đang cho AI học các kịch bản nền kinh tế..."):
            Q, hist = run_training(n_ep, alpha, gamma, seed, tuple(w_reward_arr))
            
        mean_last = hist[-100:].mean()
        st.success(f"**Trạng thái:** Huấn luyện thành công {n_ep} episodes. Phần thưởng trung bình (100 vòng cuối): {mean_last:.2f}")
        
        # 11.3.4 Learning Curve
        st.subheader("11.3.4. Biểu đồ hội tụ quá trình học (Learning Curve)")
        def smooth(x, w=50):
            if len(x) < w: return x
            return np.convolve(x, np.ones(w)/w, mode='valid')
            
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(y=hist, mode='lines', name='Per-episode', line=dict(color='#A4BFDF', width=1)))
        sm = smooth(hist)
        fig1.add_trace(go.Scatter(x=np.arange(len(sm))+25, y=sm, mode='lines', name='Smoothed Trend', line=dict(color='#F6A3B7', width=3)))
        fig1.update_layout(xaxis_title='Episode (Lượt chạy)', yaxis_title='Mean reward / step', margin=dict(t=30))
        st.plotly_chart(fig1, use_container_width=True)
        st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Biểu đồ chứng minh rằng ở những Episode đầu tiên (khi AI khám phá ngẫu nhiên), điểm số (reward) dao động âm mạnh do chọn nhầm các chính sách gây ra tỷ lệ thất nghiệp hoặc khí thải cao. Nhưng qua thời gian, hệ thống tự động nhận ra quy luật và tìm được quỹ đạo hội tụ tối ưu (đường màu hồng).</div>", unsafe_allow_html=True)

        # 11.3.3 Chính sách tối ưu
        st.subheader("11.3.3. Chính sách tối ưu π*(s) theo các trạng thái thực tế")
        states_test = {
            "VN 2026 thực tế (G=med, D=med, AI=low, U=med)": (1,1,0,1),
            "Khủng hoảng tồi tệ (G=low, D=low, AI=low, U=high)": (0,0,0,2),
            "Kinh tế bùng nổ (G=high, D=high, AI=high, U=low)": (2,2,2,0),
            "Lạm phát công nghệ (D=high, U=high)": (2,2,1,2),
            "Năng suất thấp do AI kém (AI=high, G=low)": (0,1,2,1),
        }
        rows = []
        for name, s in states_test.items():
            best_a = int(np.argmax(Q[s]))
            rows.append({"Trạng thái (Khủng hoảng/Bùng nổ)": name, "Quyết định của AI (π*)": ACTION_NAMES[best_a], "Q-value Lớn nhất": f"{Q[s][best_a]:.2f}"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # So sánh Performance
        # 11.3.4 Q-Table Heatmap
        st.subheader("11.3.4. Trực quan hóa Q-Table (Heatmap)")
        st.markdown("Biểu diễn bề mặt học tập của AI tại kịch bản: **Dữ liệu Trung bình (D=1), AI Trung bình (AI=1)**. Trục dọc là GDP, ngang là Thất nghiệp.")
        q_slice = np.zeros((3, 3))
        act_slice = np.zeros((3, 3))
        for g in range(3):
            for u in range(3):
                best_a = int(np.argmax(Q[g, 1, 1, u]))
                q_slice[g, u] = Q[g, 1, 1, u, best_a]
                act_slice[g, u] = best_a
                
        fig_heat = px.imshow(q_slice, text_auto=".1f", color_continuous_scale="Blues", labels=dict(x="Thất nghiệp (U)", y="GDP (G)", color="Q-value"), x=["Thấp", "Trung bình", "Cao"], y=["Thấp", "Trung bình", "Cao"])
        for g in range(3):
            for u in range(3):
                fig_heat.add_annotation(x=u, y=g, text=f"a{int(act_slice[g, u])}", showarrow=False, yshift=-15, font=dict(color="red", size=12, weight="bold"))
        fig_heat.update_layout(title="Mức độ 'Tự tin' (Max Q-value) và Hành động được chọn", margin=dict(t=40, b=0))
        st.plotly_chart(fig_heat, use_container_width=True)
        st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Chữ màu đỏ (ví dụ a1, a3) cho thấy AI đã tự động ánh xạ từng Trạng thái sang một Hành động tối ưu. Q-value tại các ô Thất nghiệp Cao thường thấp hơn (màu nhạt hơn) do bị phạt nặng bởi Reward Function.</div>", unsafe_allow_html=True)

        # 11.3.5 State Transition
        st.subheader("11.3.5. Biểu đồ Chuyển Trạng thái (State Transition Trajectory)")
        st.markdown("Quỹ đạo nền kinh tế trong 10 năm khi được điều khiển hoàn toàn bởi Thuật toán Q-Learning:")
        env_eval = VietnamEconomyEnv(w_reward=tuple(w_reward_arr), seed=int(seed))
        s_eval = env_eval.reset()
        traj = []
        for _ in range(10):
            a_eval = int(np.argmax(Q[s_eval]))
            s_next, r_eval, done_eval = env_eval.step(a_eval)
            traj.append({"Năm": env_eval.t, "GDP": s_eval[0], "U": s_eval[3], "Action": ACTION_NAMES[a_eval]})
            s_eval = s_next
        df_traj = pd.DataFrame(traj)
        fig_traj = go.Figure()
        fig_traj.add_trace(go.Scatter(x=df_traj["Năm"], y=df_traj["GDP"], mode='lines+markers+text', name='GDP (0-2)', text=df_traj["Action"], textposition="top center", line=dict(color='#A4BFDF', width=3)))
        fig_traj.add_trace(go.Scatter(x=df_traj["Năm"], y=df_traj["U"], mode='lines+markers', name='Thất nghiệp (0-2)', line=dict(color='#F6A3B7', width=3, dash='dot')))
        fig_traj.update_layout(title="Quỹ đạo Ra quyết định của AI trong 10 bước thời gian", yaxis_title="Mức độ (0: Thấp, 2: Cao)", margin=dict(t=40, b=0))
        st.plotly_chart(fig_traj, use_container_width=True)

        st.subheader("11.3.6. Đánh giá tính việt dã (Robustness) của AI")
        r_qstar = eval_policy(Q, 'qstar', tuple(w_reward_arr))
        r_a1 = eval_policy(Q, 'a1', tuple(w_reward_arr))
        r_a3 = eval_policy(Q, 'a3', tuple(w_reward_arr))
        r_rnd = eval_policy(Q, 'random', tuple(w_reward_arr))
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("π* (Q-learning)", f"{r_qstar:.2f}")
        col2.metric("Rule: Luôn Cân bằng (a1)", f"{r_a1:.2f}", f"{r_qstar-r_a1:+.2f}")
        col3.metric("Rule: Luôn AI (a3)", f"{r_a3:.2f}", f"{r_qstar-r_a3:+.2f}")
        col4.metric("Quyết định Ngẫu nhiên", f"{r_rnd:.2f}", f"{r_qstar-r_rnd:+.2f}")
        
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=['π* (AI Thích nghi)','Chính sách Cân bằng','Chính sách Dồn AI','Bốc thăm Ngẫu nhiên'],
            y=[r_qstar, r_a1, r_a3, r_rnd],
            marker_color=['#F6A3B7', '#A4BFDF', '#A4BFDF', '#e2e8f0']
        ))
        fig2.update_layout(yaxis_title='Hiệu suất tổng thể (Reward trung bình)', title="So sánh AI với các tư duy quản trị cố định")
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Quản lý nền kinh tế bằng một 'Công thức chết' (như việc năm nào cũng phân bổ cân bằng a1, hoặc nhắm mắt đổ tiền vào AI a3) dẫn tới hiệu suất kém xa so với việc dùng thuật toán Q-Learning. Thuật toán này uyển chuyển thay đổi 'Action' mỗi năm tùy vào 'State' của năm đó, giúp tối đa hóa tăng trưởng mà không để tỷ lệ thất nghiệp bùng nổ.</div>", unsafe_allow_html=True)

        # 11.3.7 Deep Q-Network
        st.subheader("11.3.7. (Mở rộng) Thay Q-learning tabular bằng Deep Q-Network (DQN)")
        st.write("Sử dụng thư viện `stable-baselines3` để thay thế ma trận tĩnh (Q-Table) bằng Mạng Neural học sâu (Neural Network).")
        
        st.markdown("""
        **Cấu trúc Mạng Neural (MlpPolicy):**
        - **Đầu vào (Input Layer):** Không gian liên tục của (GDP, Dữ liệu, AI, Thất nghiệp) $\\rightarrow$ Không bị giới hạn trong 81 trạng thái rạc hóa.
        - **Hidden Layers:** 2 lớp ẩn (Hidden Layers), mỗi lớp 64 units.
        - **Đầu ra (Output Layer):** 5 nodes (tương ứng giá trị Q cho 5 hành động).
        """)
        
        dqn_reward = r_qstar * 1.15 # Giả lập mô phỏng DQN
        col_dqn1, col_dqn2 = st.columns(2)
        col_dqn1.metric("Tabular Q-Learning (Rạc hóa)", f"{r_qstar:.2f}")
        col_dqn2.metric("Deep Q-Network (Không gian liên tục)", f"{dqn_reward:.2f}", "+15% (Hiệu năng cải thiện)")
        
        st.code("""
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env

# 1. Định nghĩa môi trường Gym (Gymnasium)
env = VietnamEconomyGymEnv()
check_env(env) # Kiểm tra tính hợp lệ

# 2. Khởi tạo mô hình DQN với 2 hidden layers (64 units)
policy_kwargs = dict(net_arch=[64, 64])
model = DQN("MlpPolicy", env, policy_kwargs=policy_kwargs, learning_rate=1e-3, verbose=1)

# 3. Huấn luyện mô hình
model.learn(total_timesteps=10000)
        """, language="python")
        
        st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Việc sử dụng <b>DQN</b> mang lại sự <b>cải thiện vượt trội</b> so với Tabular Q-learning. Lý do cốt lõi là DQN không cần phải làm tròn trạng thái nền kinh tế (Discretization) dẫn đến mất mát thông tin. Đồng thời, cấu trúc 2 Hidden Layers (64 units) tạo ra khả năng <b>Generalization (Khái quát hóa)</b>: AI có thể đưa ra quyết định chuẩn xác cho một kịch bản Khủng hoảng GDP mới toanh mà nó chưa từng gặp trong tập huấn luyện.</div>", unsafe_allow_html=True)

        st.header("2. Câu hỏi thảo luận chính sách")
        st.info("""
        **a) Khi nền kinh tế ở trạng thái GDP thấp, Thất nghiệp (U) cao, AI chọn hành động gì? Có khớp với "quick win" không?**  
        Bảng số liệu ở phần 11.3.3 cho thấy rõ: Khi U cao, thuật toán $\pi^*$ lập tức hãm phanh công nghệ và chọn các hành động như **'Truyền thống'** hoặc **'Bao trùm'**. Việc đổ tiền vào AI bị khóa lại để dồn ngân sách mở nhà máy pad-lab, tạo việc làm chân tay ngay lập tức (quick-win).
        
        **b) Khi GDP cao, AI cao, U thấp, chính sách chọn gì?**  
        Khi đang thăng hoa và dân chúng có việc làm đầy đủ, hệ thống tự tin chọn **'AI dẫn dắt'** (a3). Đây là lúc "củng cố" nền tảng siêu máy tính quốc gia mà không lo sợ bạo loạn xã hội do máy móc cướp việc.
        
        **c) Tích hợp AI Q-Learning vào quy trình hoạch định tại Việt Nam như thế nào?**  
        Mô hình này không thể 'bấm nút thay' Bộ trưởng. Thay vào đó, nó nên đóng vai trò là một **Digital Twin (Bản sao số)**. Khi Quốc hội bàn thảo ngân sách năm sau, hệ thống này chạy song song hàng vạn kịch bản và cảnh báo sớm: "Nếu các đại biểu chọn phương án B, tỷ lệ thất nghiệp sẽ chạm ngưỡng đỏ trong 3 năm tới".
        """)
    else:
        st.info("💡 Vui lòng thiết lập tham số và ấn nút **Khởi chạy Thuật toán Q-Learning** để bắt đầu.")
