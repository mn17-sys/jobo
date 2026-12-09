@echo off
setlocal
title jobo - clip a stream
cd /d "%~dp0"

rem Use "py" if "python" isn't on PATH
set "PY=python"
where python >nul 2>nul || set "PY=py"

:ask
echo.
echo ===== jobo =====
set "streamer="
set "game="
set "day="
set "count="

set /p "streamer=Streamer (blank to quit): "
if "%streamer%"=="" goto end

set /p "game=Game (blank = whole stream): "

:askdate
set /p "day=Date stream started, e.g. 12/7/26: "
if "%day%"=="" goto askdate

set /p "count=How many clips (blank = 5): "
if "%count%"=="" set "count=5"

set "folder=clips\%streamer%_%day:/=-%"

echo.
echo Clipping %count% from %streamer% %game% %day% ...
echo (First run with captions downloads the speech model - this one takes longer.)
echo.

%PY% -m autoclipper "%streamer% %game% %day% %count%" --captions --whisper base -o "%folder%"

if errorlevel 1 (
  echo.
  echo Something went wrong - see the message above.
) else (
  echo.
  echo Done. Opening %folder% ...
  start "" explorer "%folder%"
)

goto ask

:end
endlocal
