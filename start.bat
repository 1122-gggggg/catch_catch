@echo off
cd /d "%~dp0"
python -u main.py --machine ufo %*
if errorlevel 1 pause
