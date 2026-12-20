@echo off
setlocal

set "PROJECT_DIR=%~dp0"
set "PYTHON=%PROJECT_DIR%.venv\Scripts\python.exe"

if not exist "%PYTHON%" set "PYTHON=%PROJECT_DIR%..\.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Python environment not found.
    echo Follow the Installation instructions in README.md, then run this file again.
    pause
    exit /b 1
)

pushd "%PROJECT_DIR%"
set "APP_URL=http://127.0.0.1:8501"
set "HEALTH_URL=%APP_URL%/_stcore/health"

call :is_ready
if not errorlevel 1 goto open_browser

start "RAG Lecture Assistant" "%PYTHON%" -m streamlit run src\app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
echo Waiting for the web interface to become ready...
call :wait_for_server
if errorlevel 1 goto startup_failed

:open_browser
start "" "%APP_URL%"
popd
exit /b 0

:startup_failed
echo The web interface did not become ready within 60 seconds.
echo Check the "RAG Lecture Assistant" window for startup errors.
popd
pause
exit /b 1

:is_ready
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "try { $response = Invoke-WebRequest -UseBasicParsing -Uri '%HEALTH_URL%' -TimeoutSec 2; if ($response.StatusCode -eq 200 -and $response.Content.Trim() -eq 'ok') { exit 0 } } catch { }; exit 1"
exit /b %errorlevel%

:wait_for_server
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "for ($attempt = 0; $attempt -lt 30; $attempt++) { try { $response = Invoke-WebRequest -UseBasicParsing -Uri '%HEALTH_URL%' -TimeoutSec 1; if ($response.StatusCode -eq 200 -and $response.Content.Trim() -eq 'ok') { exit 0 } } catch { }; Start-Sleep -Seconds 1 }; exit 1"
exit /b %errorlevel%
