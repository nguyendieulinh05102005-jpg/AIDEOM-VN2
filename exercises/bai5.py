"""
Module: Bài 5 - Lựa chọn danh mục dự án (MIP)
Mô tả:
Chứa hàm `run()` sử dụng Quy hoạch nguyên hỗn hợp (Mixed-Integer Programming) để chọn
tập hợp các siêu dự án công nghệ tối ưu hóa lợi ích (GDP), dưới các ràng buộc phức tạp 
về ngân sách, loại trừ lẫn nhau và bắt buộc phụ thuộc.

Tính năng chính:
1. Bảng điều khiển tùy chỉnh Ngân sách Tổng, Ngân sách ngắn hạn và Giới hạn dự án bằng Slider.
2. Giải thuật MIP để tối ưu hóa quyết định nhị phân (0/1).
3. Phân tích kịch bản nới lỏng ngân sách (+25%) và tỷ lệ phần trăm GDP tăng thêm.
4. Đưa xác suất rủi ro vào mô hình để tìm danh mục Đầu tư an toàn (Risk-adjusted).
"""
import streamlit as st
from pulp import *
import pandas as pd
import plotly.graph_objects as go

def run():
    st.title("Bài 5. Quy hoạch nguyên hỗn hợp (MIP) lựa chọn dự án")
    
    st.header("1. Thực hiện các yêu cầu lập trình")
    
    P = list(range(1, 16))
    C = {1:12000, 2:11500, 3:18000, 4:4500, 5:3200, 6:5800, 7:6500, 8:15000, 
         9:2500, 10:7200, 11:4800, 12:8500, 13:20000, 14:3800, 15:1500}
    C1 = {1:8500, 2:7500, 3:12000, 4:3500, 5:2500, 6:4000, 7:4500, 8:9000, 
          9:1800, 10:5000, 11:3500, 12:5500, 13:13000, 14:2800, 15:1200}
    B = {1:21500, 2:20800, 3:32500, 4:9200, 5:6800, 6:11400, 7:12200, 8:28500, 
         9:5800, 10:13800, 11:8500, 12:16200, 13:35000, 14:7500, 15:3800}
    Names = {1:"P1 (TTDL Hòa Lạc)", 2:"P2 (TTDL Nam)", 3:"P3 (5G)",
             4:"P4 (VNeID)", 5:"P5 (DVC v3)", 6:"P6 (Y tế số)",
             7:"P7 (Giáo dục số)", 8:"P8 (AI Quốc gia)", 9:"P9 (Fintech)",
             10:"P10 (Logistics)", 11:"P11 (NN ĐBSCL)", 12:"P12 (Đào tạo AI)",
             13:"P13 (Bán dẫn BN-BG)", 14:"P14 (SOC An ninh)", 15:"P15 (Open Data)"}
             
    # Bảng điều khiển
    st.markdown("#### Bảng Điều khiển Ngân sách và Ràng buộc Danh mục")
    col_b1, col_b2, col_b3 = st.columns(3)
    Budget_Total = col_b1.slider("Tổng Ngân sách 5 năm (Tỷ VND)", min_value=50000, max_value=150000, value=80000, step=5000)
    Budget_C1 = col_b2.slider("Ngân sách 2 năm đầu (Tỷ VND)", min_value=20000, max_value=80000, value=40000, step=5000)
    Max_Projects = col_b3.slider("Số lượng Dự án tối đa", min_value=5, max_value=15, value=11, step=1)
    
    # 5.4.1
    st.subheader("5.4.1. Giải bài toán Lựa chọn dự án bằng PuLP (Solver: CBC)")
    """
    Phần 1: Giải thuật MIP cơ bản.
    - Hàm mục tiêu: Tối đa hóa tổng lợi ích B.
    - Biến quyết định: y[i] thuộc {0, 1} (Có chọn dự án i hay không).
    - Ràng buộc: Ngân sách tổng, Ngân sách ngắn hạn, Giới hạn dự án, và các ràng buộc logic.
    """
    m = LpProblem('VN_Project_Selection', LpMaximize)
    y = LpVariable.dicts('y', P, cat='Binary')
    
    m += lpSum(B[i]*y[i] for i in P)
    m += lpSum(C[i]*y[i] for i in P) <= Budget_Total
    m += lpSum(C1[i]*y[i] for i in P) <= Budget_C1
    m += y[1] + y[2] <= 1
    m += y[8] <= y[12]
    m += y[13] <= y[12]
    m += y[4] + y[5] >= 1
    m += y[14] >= 1
    m += lpSum(y[i] for i in P) >= 7
    m += lpSum(y[i] for i in P) <= Max_Projects
    
    m.solve(PULP_CBC_CMD(msg=False))
    st.write(f"**Trạng thái:** {LpStatus[m.status]}")
    z_star = value(m.objective)
    
    selected_1 = []
    cost_1 = 0
    benefit_1 = 0
    for i in P:
        if y[i].value() > 0.5:
            selected_1.append(Names[i])
            cost_1 += C[i]
            benefit_1 += B[i]
            
    col1, col2, col3 = st.columns(3)
    col1.metric("Tổng lợi ích (Z*)", f"{z_star:,.0f} tỷ")
    col2.metric("Tổng chi phí", f"{cost_1:,.0f} tỷ")
    col3.metric("NPV biên", f"{z_star / cost_1:.2f}")
    
    st.write(f"**Các dự án được chọn ({len(selected_1)} dự án):**")
    
    # Beautify selected list
    df_sel1 = pd.DataFrame([{"ID": i, "Tên dự án": Names[i], "Chi phí": C[i], "Lợi ích": B[i]} for i in P if y[i].value() > 0.5])
    st.dataframe(df_sel1.style.format({"Chi phí": "{:,.0f}", "Lợi ích": "{:,.0f}"}), use_container_width=True)
    
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Mô hình đã tự động lựa chọn tập dự án tối ưu nhất để mang lại tổng lợi ích cao nhất, đồng thời tuân thủ gắt gao trần ngân sách 80.000 tỷ và 40.000 tỷ cho 2 năm đầu. Hiệu quả đầu tư (NPV biên) đạt trên 2.0. Nó cũng tuân thủ đúng luật không làm 2 TTDL cùng lúc và bắt buộc chọn các dự án phụ thuộc.</div>", unsafe_allow_html=True)
    
    # 5.4.2
    expanded_budget = Budget_Total * 1.25
    expanded_c1 = Budget_C1 * 1.25
    st.subheader(f"5.4.2. Phân tích kịch bản Nới lỏng Ngân sách (+25% -> {expanded_budget:,.0f} tỷ)")
    """
    Phần 2: Phân tích Kịch bản Nới lỏng.
    - Giả định Chính phủ vay thêm nợ công (ODA/FDI) để tăng trần ngân sách thêm 25%.
    - Đo lường xem tỷ lệ phần trăm GDP tăng thêm có tương xứng với lượng tiền bơm vào hay không.
    """
    m2 = LpProblem('VN_Project_Expanded', LpMaximize)
    y2 = LpVariable.dicts('y2', P, cat='Binary')
    m2 += lpSum(B[i]*y2[i] for i in P)
    m2 += lpSum(C[i]*y2[i] for i in P) <= expanded_budget
    m2 += lpSum(C1[i]*y2[i] for i in P) <= expanded_c1
    m2 += y2[1] + y2[2] <= 1
    m2 += y2[8] <= y2[12]
    m2 += y2[13] <= y2[12]
    m2 += y2[4] + y2[5] >= 1
    m2 += y2[14] >= 1
    m2 += lpSum(y2[i] for i in P) >= 7
    m2 += lpSum(y2[i] for i in P) <= Max_Projects
    
    m2.solve(PULP_CBC_CMD(msg=False))
    
    z_star2 = value(m2.objective)
    pct_increase = ((z_star2 - z_star) / z_star) * 100 if z_star > 0 else 0
    
    st.success(f"**Z* mới (Khi bơm thêm 25% ngân sách):** {z_star2:,.0f} tỷ VND (⬆️ Lợi ích GDP tăng thêm {pct_increase:.2f}%)")
    
    sel2 = [Names[i] for i in P if y2[i].value() > 0.5]
    new_in_2 = set(sel2) - set(selected_1)
    dropped_in_2 = set(selected_1) - set(sel2)
    
    st.write(f"**Các dự án được thêm vào:** {', '.join(new_in_2) if new_in_2 else 'Không có'}")
    st.write(f"**Các dự án bị loại bỏ:** {', '.join(dropped_in_2) if dropped_in_2 else 'Không có'}")
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Khi nới ngân sách, thuật toán tối ưu lập tức chuyển hướng đầu tư sang các siêu dự án 'bom tấn' (chi phí rất cao nhưng Lợi ích khổng lồ) mà trước đây không đủ tiền làm. Thú vị là GDP (Z*) sẽ tăng một tỷ lệ phần trăm nhất định, nhà hoạch định chính sách có thể dùng chính con số % này để cân đối với <b>lãi suất vay nợ công</b> nhằm quyết định có nên vay thêm tiền làm dự án hay không.</div>", unsafe_allow_html=True)
    
    # 5.4.3
    st.subheader("5.4.3. Bắt buộc làm cả P1 và P2 (Cần Redundancy cho dữ liệu Quốc gia)")
    m3 = LpProblem('VN_Project_Redundancy', LpMaximize)
    y3 = LpVariable.dicts('y3', P, cat='Binary')
    m3 += lpSum(B[i]*y3[i] for i in P)
    m3 += lpSum(C[i]*y3[i] for i in P) <= Budget_Total
    m3 += lpSum(C1[i]*y3[i] for i in P) <= Budget_C1
    # constraint 1 and 2 forced
    m3 += y3[1] == 1
    m3 += y3[2] == 1
    m3 += y3[8] <= y3[12]
    m3 += y3[13] <= y3[12]
    m3 += y3[4] + y3[5] >= 1
    m3 += y3[14] >= 1
    m3 += lpSum(y3[i] for i in P) >= 7
    m3 += lpSum(y3[i] for i in P) <= Max_Projects
    
    m3.solve(PULP_CBC_CMD(msg=False))
    if LpStatus[m3.status] == 'Infeasible':
        st.error("**Trạng thái:** Vô nghiệm (Infeasible)")
        st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Ràng buộc ngân sách và các điều kiện tối thiểu không cho phép đầu tư cả hai trung tâm dữ liệu khổng lồ cùng lúc trong điều kiện nguồn vốn 80.000 tỷ. Tổng số tiền ban đầu (C1) cần giải ngân ngay cho cả hai dự án này lên tới 16.000 tỷ, làm thu hẹp trầm trọng dòng tiền cho các dự án thiết yếu khác.</div>", unsafe_allow_html=True)
    else:
        st.warning(f"**Trạng thái:** {LpStatus[m3.status]}")
        st.warning(f"**Z* mới:** {value(m3.objective):,.0f} tỷ VND")
        st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Bài toán có thể vẫn khả thi nhưng Z* sẽ sụt giảm mạnh do 2 TTDL hút cạn vốn của các dự án khác có ROI tốt hơn.</div>", unsafe_allow_html=True)

    # 5.4.4
    st.subheader("5.4.4. Đưa rủi ro dự án vào mô hình (Tối đa hóa Lợi ích kỳ vọng E[Z])")
    p_risk = {1:0.85, 2:0.85, 3:0.85, 
              4:0.75, 5:0.75, 
              8:0.65, 12:0.65, 13:0.65}
    # default 0.80
    for i in P:
        if i not in p_risk:
            p_risk[i] = 0.80
            
    m4 = LpProblem('VN_Project_Risk', LpMaximize)
    y4 = LpVariable.dicts('y4', P, cat='Binary')
    
    m4 += lpSum(p_risk[i] * B[i] * y4[i] for i in P)
    m4 += lpSum(C[i]*y4[i] for i in P) <= Budget_Total
    m4 += lpSum(C1[i]*y4[i] for i in P) <= Budget_C1
    m4 += y4[1] + y4[2] <= 1
    m4 += y4[8] <= y4[12]
    m4 += y4[13] <= y4[12]
    m4 += y4[4] + y4[5] >= 1
    m4 += y4[14] >= 1
    m4 += lpSum(y4[i] for i in P) >= 7
    m4 += lpSum(y4[i] for i in P) <= Max_Projects
    
    m4.solve(PULP_CBC_CMD(msg=False))
    st.write(f"**E[Z] (Lợi ích kỳ vọng tối đa):** {value(m4.objective):,.0f} tỷ VND")
    sel4 = [Names[i] for i in P if y4[i].value() > 0.5]
    
    df_sel4 = pd.DataFrame([{"Tên dự án": Names[i], "Xác suất thành công": f"{p_risk[i]*100:.0f}%", "E[B]": p_risk[i]*B[i]} for i in P if y4[i].value() > 0.5])
    st.dataframe(df_sel4.style.format({"E[B]": "{:,.0f}"}), use_container_width=True)
    
    st.markdown("<div class='nhan-xet-box'><b>Nhận xét:</b> Việc đưa rủi ro vào khiến hàm mục tiêu bị chiết khấu bởi xác suất thành công. Các dự án AI/Bán dẫn (rủi ro cao 35% thất bại) sẽ bị rớt hạng so với các dự án Hạ tầng (chỉ 15% thất bại) có dòng tiền chắc chắn hơn. Đây là phương pháp Lựa chọn danh mục (Portfolio Selection) rất thực tế trong khu vực công.</div>", unsafe_allow_html=True)
    
    st.header("2. Câu hỏi thảo luận chính sách")
    st.info("""
    **a) Tại sao mô hình bỏ qua dự án P15 (Open Data) dù tỷ suất ROI (B/C) rất cao?**  
    Ngân sách tuy bị giới hạn nhưng mức trần 80.000 tỷ vẫn khá dồi dào, cộng thêm ràng buộc tổng số lượng dự án không được vượt quá 11. Thuật toán MIP sẽ ưu tiên lấp đầy 11 vị trí đó bằng các dự án tạo ra quy mô lợi ích tuyệt đối khổng lồ (như P3, P13), dù tỷ suất sinh lời phần trăm (ROI) của P15 rất cao nhưng giá trị lợi ích tuyệt đối B lại quá bé (3.800 tỷ), không bõ "chiếm" một vị trí trong quota 11 dự án.
    
    **b) Bắt buộc P14 (An ninh mạng) có làm giảm Z* không? Điều này có hợp lý?**  
    Chắc chắn có làm giảm Z* vì P14 chiếm một phần ngân sách của các dự án sinh lời trực tiếp cao hơn. Tuy nhiên, việc ép buộc chọn P14 là hoàn toàn hợp lý về an ninh quốc gia. Nó giống như chi phí mua bảo hiểm: không tạo ra lợi nhuận dương hữu hình nhưng bảo vệ toàn bộ hệ sinh thái số khỏi nguy cơ sụp đổ, chặn mức thiệt hại âm khổng lồ.
    
    **c) Trong thực tế, các dự án như AI (P8) và Bán dẫn (P13) có hiệu ứng cộng hưởng. Làm sao để tích hợp vào mô hình MIP?**  
    Mô hình tuyến tính hiện tại coi lợi ích các dự án là độc lập ($B_8 y_8 + B_{13} y_{13}$). Để đưa vào hiệu ứng cộng hưởng, ta thêm một số tiền thưởng $\Delta B$ chỉ kích hoạt khi cả hai dự án được duyệt cùng lúc: $\Delta B \cdot (y_8 \times y_{13})$. Vì $y$ là biến nhị phân, ta có thể tuyến tính hóa cụm nhân $y_8 \times y_{13}$ bằng cách thêm một biến phụ trợ $z \in \{0,1\}$ và 3 ràng buộc: $z \le y_8$, $z \le y_{13}$, $z \ge y_8 + y_{13} - 1$.
    """)
