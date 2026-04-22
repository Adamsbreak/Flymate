@echo off
setlocal

cd /d "%~dp0python"

echo Starting Streamlit frontend...
start "" cmd /k "cd /d %cd% && python -m streamlit run ui\streamlit_app.py"

echo Frontend should open at http://localhost:8501
endlocal
