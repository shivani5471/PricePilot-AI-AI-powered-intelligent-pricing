@echo off
title PricePilot
cd /d "%~dp0"
echo Starting PricePilot... a browser window will open in a few seconds.
echo Keep this window open while you use the app. Close it to stop PricePilot.
echo.
where py >nul 2>nul
if %errorlevel%==0 (
    py -m pricepilot serve
    goto done
)
where python >nul 2>nul
if %errorlevel%==0 (
    python -m pricepilot serve
    goto done
)
echo Python was not found on this computer.
echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH" on the first screen.
echo Then double-click this file again.
:done
echo.
pause
