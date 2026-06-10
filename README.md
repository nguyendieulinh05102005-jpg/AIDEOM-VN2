# AIDEOM-VN: Hệ thống Hỗ trợ Ra Quyết định Kinh tế Số Việt Nam

![AIDEOM-VN Dashboard](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Optimization](https://img.shields.io/badge/Math-Optimization-00599C?style=for-the-badge)

AIDEOM-VN (AI & Digital Economy Optimization Model for Vietnam) là một Hệ thống Cố vấn Chính sách mô phỏng và định lượng chiến lược phát triển Kinh tế Số của Việt Nam đến năm 2030. 

Dự án này tích hợp 12 Module (Bài tập lớn) sử dụng các công cụ Toán học Tối ưu hóa (Quy hoạch Tuyến tính, Nguyên, Đa mục tiêu, Ngẫu nhiên) và Machine Learning (Q-Learning) để giải quyết các bài toán đánh đổi khốc liệt giữa **Tăng trưởng Kinh tế**, **Công bằng Vùng miền**, và **Bảo vệ Việc làm**.

---

## 🚀 Tính năng Cốt lõi (12 Module)

Hệ thống được chia thành 12 phân hệ, bao quát toàn bộ quá trình lập chính sách:

- **Bài 1:** Hàm sản xuất Cobb-Douglas mở rộng (Dự báo Macro 2026-2030).
- **Bài 2:** Quy hoạch Tuyến tính (LP) phân bổ ngân sách tối đa hóa GDP.
- **Bài 3:** Phương pháp TOPSIS xếp hạng ưu tiên chuyển đổi số cho 10 Ngành kinh tế.
- **Bài 4:** LP Đa chiều phân bổ vốn cho 6 Vùng kinh tế trọng điểm (có ràng buộc công bằng).
- **Bài 5:** Quy hoạch Nguyên hỗn hợp (MIP) lựa chọn danh mục Dự án đầu tư công.
- **Bài 6:** Đánh giá độ sẵn sàng AI (AI Readiness) bằng TOPSIS kết hợp Entropy Weight.
- **Bài 7:** Tối ưu hóa Đa mục tiêu (NSGA-II) giải quyết bài toán Pareto: Tăng trưởng vs. Bao trùm vs. Môi trường.
- **Bài 8:** Tối ưu hóa Động (Dynamic Programming) theo thời gian (Mô hình Ramsey).
- **Bài 9:** Mô phỏng luồng dịch chuyển lao động & Thất nghiệp do rủi ro tự động hóa.
- **Bài 10:** Quy hoạch Ngẫu nhiên (Stochastic Programming) chống chịu các cú sốc thiên nga đen.
- **Bài 11:** Học tăng cường (Q-Learning) để điều chỉnh chính sách thích nghi thời gian thực.
- **Bài 12:** Dashboard Điều hành Tích hợp (Command Center) hiển thị 5 kịch bản chiến lược quốc gia.

---

## 🛠️ Cài đặt và Khởi chạy

### 1. Yêu cầu hệ thống
- Python 3.9+
- Pip package manager

### 2. Cài đặt môi trường
Tạo môi trường ảo (Virtual Environment) và cài đặt các thư viện phụ thuộc:

```bash
# Tạo môi trường ảo (Windows)
python -m venv venv
venv\Scripts\activate

# Cài đặt thư viện
pip install -r requirements.txt
```

*(Các thư viện chính: `streamlit`, `pandas`, `numpy`, `pulp`, `cvxpy`, `pymoo`, `plotly`, `scipy`)*

### 3. Khởi chạy Dashboard
Chạy lệnh sau tại thư mục gốc của dự án:
```bash
streamlit run app.py
```
Giao diện điều hành web sẽ tự động mở trên trình duyệt tại địa chỉ `http://localhost:8501`.

---

## 📁 Cấu trúc Thư mục

```text
AIDEOM-VN/
│
├── app.py                     # File gốc khởi chạy giao diện Web (Streamlit UI/UX)
├── data/                      # Chứa các file dữ liệu CSV (vùng, ngành, macro)
│   ├── vietnam_macro_2020_2025.csv
│   └── vietnam_regions_2024.csv
│
├── exercises/                 # Thư mục lõi chứa 12 thuật toán tối ưu hóa
│   ├── bai1.py                # Mô hình Cobb-Douglas
│   ├── bai2.py                # LP Phân bổ ngân sách
│   ├── ...
│   ├── bai11.py               # Thuật toán Q-Learning
│   └── bai12.py               # Dashboard Tổng hợp Đa kịch bản
│
├── .gitignore                 # Cấu hình Git
└── README.md                  # Tài liệu hướng dẫn (File này)
```

---

## 💡 Đóng góp và Triết lý

AIDEOM-VN minh chứng sức mạnh của Dữ liệu Định lượng: **Công nghệ AI và Số hóa không phải là cuộc đua mua sắm phần cứng**. Nó đòi hỏi nghệ thuật điều phối ngân sách khắt khe giữa *Máy móc* và *Con người*. 

Hệ thống cho thấy nếu không có quỹ **Đào tạo lại (Reskilling)** tương ứng với quỹ đầu tư AI, nền kinh tế sẽ gánh chịu hậu quả sụp đổ việc làm hàng loạt.

---
*Dự án Đồ án Tổng hợp Môn học - Phát triển bằng Python và Streamlit.*
