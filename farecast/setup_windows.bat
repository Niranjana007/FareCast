@echo off
REM FareCast - one-time setup (Windows). Downloads packages from PyPI (needs internet).
REM If you are offline and already have the packages in another environment, use setup_offline_windows.bat instead.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv || goto :error
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :error
".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt || goto :error
call :pipeline || goto :error
echo.
echo Setup complete. Double-click run_app.bat to start FareCast.
pause
exit /b 0

:pipeline
echo Preparing data...
".venv\Scripts\python.exe" scripts\prepare_data.py || exit /b 1
echo Training models (about 2-3 minutes)...
".venv\Scripts\python.exe" scripts\train_models.py || exit /b 1
exit /b 0

:error
echo.
echo Setup failed - see the messages above.
pause
exit /b 1
