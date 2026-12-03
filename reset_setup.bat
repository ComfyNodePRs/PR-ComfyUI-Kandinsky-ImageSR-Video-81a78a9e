@echo off
setlocal
set "PY=%~dp0..\..\..\python_embeded\python.exe"
if not exist "%PY%" (
  echo Embedded Python not found. Run reset_setup.py using your ComfyUI Python with --user pointing to your ComfyUI user folder.
  pause
  exit /b 1
)
echo Close ComfyUI completely before continuing.
echo 1. Reset setup progress only - keep compiled engines and dependencies
echo 2. Reset compiled engines - keep private dependencies
echo 3. Reset all Kandinsky private caches and dependencies
choice /C 123Q /M "Select 1, 2, 3 or Q to quit"
if errorlevel 4 exit /b 0
if errorlevel 3 (set "LEVEL=full") else if errorlevel 2 (set "LEVEL=engines") else (set "LEVEL=setup")
"%PY%" "%~dp0reset_setup.py" --level %LEVEL%
pause
