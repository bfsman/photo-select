@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv-wss3\Scripts\python.exe"
if exist "%PY%" goto install
py -3.11 -m venv .venv-wss3
if errorlevel 1 py -3.12 -m venv .venv-wss3
if not exist "%PY%" goto failed
:install
"%PY%" -m pip install -r requirements.txt || goto failed
"%PY%" -m pip check || goto failed
"%PY%" -m streamlit run app.py
if errorlevel 1 goto failed
exit /b
:failed
echo Check Python 3.11 or 3.12 x64, network and the message above.
pause
exit /b 1
