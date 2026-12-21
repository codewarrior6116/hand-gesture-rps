@echo off
chcp 65001 >nul
cd /d %~dp0
set /p CAM=請輸入鏡頭編號（電腦鏡頭通常是 0，手機鏡頭通常是 1 或 2）: 
python main.py --mode rps --source %CAM% --save demo_record.mp4
pause
