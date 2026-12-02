@echo off
REM FareCast - OFFLINE setup (Windows). No internet needed.
REM Creates .venv and links it to an existing environment that already has the required packages
REM (by default the Career Compass environment on this machine). Pass a different site-packages folder as
REM the first argument if needed, e.g.:
REM     setup_offline_windows.bat "C:\path\to\other\.venv\Lib\site-packages"
cd /d "%~dp0"
set "SHARED=%~1"
if "%SHARED%"=="" set "SHARED=%~dp0..\..\project\career-compass\.venv\Lib\site-packages"
REM Fallback when the folder was unzipped somewhere else: the Career Compass environment's usual location.
if not exist "%SHARED%\sklearn" set "SHARED=%USERPROFILE%\Desktop\nnn\project\career-compass\.venv\Lib\site-packages"
if not exist "%SHARED%\sklearn" (
  echo Could not find scikit-learn in "%SHARED%".
  echo Pass the site-packages folder of an environment that has the packages in requirements.txt.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv --without-pip .venv || goto :error
)
for %%I in ("%SHARED%") do set "SHARED_ABS=%%~fI"
echo %SHARED_ABS%> ".venv\Lib\site-packages\_farecast_shared_packages.pth"
echo Linked packages from %SHARED_ABS%
".venv\Scripts\python.exe" -c "import sklearn, streamlit, pandas, plotly, pyarrow, fpdf; print('All required packages found.')" || goto :error
echo Preparing data...
".venv\Scripts\python.exe" scripts\prepare_data.py || goto :error
echo Training models (about 2-3 minutes)...
".venv\Scripts\python.exe" scripts\train_models.py || goto :error
echo.
echo Offline setup complete. Double-click run_app.bat to start FareCast.
pause
exit /b 0

:error
echo.
echo Setup failed - see the messages above.
pause
exit /b 1
