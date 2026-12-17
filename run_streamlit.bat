@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "best.pt" goto nomodel
python -m streamlit run app_streamlit.py
pause
exit /b 0
:nomodel
echo Скопируйте файл модели best.pt в папку с этим файлом.
pause
