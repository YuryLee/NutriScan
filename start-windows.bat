@echo off
setlocal
cd /d "%~dp0"
for %%V in (3.11 3.12 3.10) do (
    py -%%V -c "import sys" >nul 2>&1 && (
        py -%%V -B -u start.py %*
        goto end
    )
)
python -B -u start.py %*
:end
if errorlevel 1 pause
endlocal
