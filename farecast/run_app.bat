@echo off
REM FareCast - start the app (Windows). Press Ctrl+C in this window to stop.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The app is not set up yet. Double-click setup_offline_windows.bat ^(no internet^) or setup_windows.bat first.
  pause
  exit /b 1
)
echo Starting FareCast... your browser will open at http://localhost:8502 when it is ready.
echo Keep this window open while you use the app. Press Ctrl+C here to stop it.
REM Opens the browser once the server answers (Streamlit runs headless, so it never waits at its e-mail prompt).
start "" /b ".venv\Scripts\python.exe" scripts\open_browser.py 8502
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true
pause
