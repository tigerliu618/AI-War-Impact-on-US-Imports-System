@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
if errorlevel 1 goto fail
python -m streamlit run app.py
if errorlevel 1 goto fail
exit /b 0
:fail
pause
exit /b 1
