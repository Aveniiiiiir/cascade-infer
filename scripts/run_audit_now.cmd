@echo off
title Cascade Audit Now
echo Starting Cascade high-rate audit...
echo Model: kimi-k3.1-pro
echo Keep this window open. Output is buffered until the audit finishes (10-20 min).
echo.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:/Users/yuhuang.liu/projects/cascade-infer/scripts/audit_daily.ps1" -Force
set RC=%ERRORLEVEL%
echo.
echo Cascade audit exit=%RC%
echo Report: C:/Users/yuhuang.liu/projects/cascade-infer/reports/audit
pause
exit /b %RC%
