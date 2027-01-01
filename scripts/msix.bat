@echo off
powershell.exe -NoProfile -File "%~dp0msix.ps1" %*
exit /b %errorlevel%
