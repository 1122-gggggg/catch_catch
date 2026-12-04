@echo off
chcp 65001 >nul
title catch_catch - 台灣實戰夾娃娃機模擬器
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [錯誤] 找不到 Python，請先至 https://www.python.org/downloads/ 安裝 Python 3.10 以上版本！
    pause
    exit /b 1
)

python -c "import mujoco, numpy" >nul 2>nul
if errorlevel 1 (
    echo [初次啟動] 正在自動安裝物理引擎與相依套件，請稍候...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [錯誤] 套件安裝失敗，請確認網路連線後再試。
        pause
        exit /b 1
    )
)

echo 正在啟動 catch_catch 夾娃娃機模擬器...
python -u main.py %*
if errorlevel 1 pause
