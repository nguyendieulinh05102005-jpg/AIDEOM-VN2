@echo off
TITLE AIDEOM-VN Dashboard Launcher
echo ===================================================
echo   KHOI DONG HE THONG AIDEOM-VN (DASHBOARD)
echo ===================================================
echo.

:: Kiem tra xem thu muc venv co ton tai khong
if not exist "venv\Scripts\activate.bat" (
    echo [LOI] Khong tim thay moi truong ao 'venv'.
    echo Vui long chac chan ban da chay lenh 'python -m venv venv' va cai dat thu vien.
    pause
    exit /b
)

:: Kich hoat moi truong ao
echo [1/2] Dang kich hoat moi truong ao Python...
call venv\Scripts\activate.bat

:: Chay Streamlit
echo [2/2] Dang khoi dong may chu Streamlit...
echo Vui long doi trong giay lat, trinh duyet se tu dong mo len!
echo.
streamlit run app.py

pause
