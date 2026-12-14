@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Menjalankan aplikasi skrining stres...
echo Buka http://localhost:8501 di browser
python -m streamlit run app.py --server.port 8501
pause
