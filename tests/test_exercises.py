import pytest
from streamlit.testing.v1 import AppTest
import sys
import os

# Đảm bảo có thể import các module trong thư mục exercises
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from exercises import bai1, bai2, bai3, bai4, bai5, bai6, bai7, bai8, bai9, bai10, bai11, bai12

def test_bai1_cobb_douglas():
    """Kiểm thử Bài 1: Hàm sản xuất Cobb-Douglas và Phân rã tăng trưởng."""
    at = AppTest.from_function(bai1.run)
    at.run()
    assert not at.exception

def test_bai2_lp_budget():
    """Kiểm thử Bài 2: Phân bổ ngân sách cơ bản (LP)."""
    at = AppTest.from_function(bai2.run)
    at.run()
    assert not at.exception

def test_bai3_topsis():
    """Kiểm thử Bài 3: TOPSIS xếp hạng ưu tiên ngành."""
    at = AppTest.from_function(bai3.run)
    at.run()
    assert not at.exception

def test_bai4_lp_regions():
    """Kiểm thử Bài 4: Phân bổ ngân sách đa vùng với rành buộc công bằng."""
    at = AppTest.from_function(bai4.run)
    at.run()
    assert not at.exception

def test_bai5_mip_projects():
    """Kiểm thử Bài 5: Lựa chọn dự án đầu tư (MIP)."""
    at = AppTest.from_function(bai5.run)
    at.run()
    assert not at.exception

def test_bai6_ai_readiness():
    """Kiểm thử Bài 6: Đánh giá Sẵn sàng AI (Entropy + TOPSIS/AHP)."""
    at = AppTest.from_function(bai6.run)
    at.run()
    assert not at.exception

def test_bai7_nsga2():
    """Kiểm thử Bài 7: Tối ưu hóa đa mục tiêu NSGA-II."""
    at = AppTest.from_function(bai7.run)
    at.run()
    assert not at.exception

def test_bai8_dynamic_optimization():
    """Kiểm thử Bài 8: Tối ưu hóa động (Dynamic Programming - Ramsey)."""
    at = AppTest.from_function(bai8.run)
    at.run()
    assert not at.exception

def test_bai9_labor_simulation():
    """Kiểm thử Bài 9: Tối ưu tác động Lao động và Biểu đồ Sankey."""
    at = AppTest.from_function(bai9.run)
    at.run()
    assert not at.exception

def test_bai10_stochastic_programming():
    """Kiểm thử Bài 10: Quy hoạch ngẫu nhiên hai giai đoạn (Stochastic Programming)."""
    at = AppTest.from_function(bai10.run)
    at.run()
    assert not at.exception

def test_bai11_q_learning():
    """Kiểm thử Bài 11: Học tăng cường (Q-Learning)."""
    at = AppTest.from_function(bai11.run)
    # Vì bài 11 cần bấm nút để train, ta sẽ thiết lập cho nó chạy
    # Mặc định chưa bấm nút thì ko có lỗi
    at.run()
    assert not at.exception
    
    # Kích hoạt nút bấm Train
    if len(at.button) > 0:
        at.button[0].click().run()
        assert not at.exception

def test_bai12_dashboard():
    """Kiểm thử Bài 12: Dashboard Tích hợp."""
    at = AppTest.from_function(bai12.run)
    at.run()
    assert not at.exception
