@echo off
rem underkeel-server.cmd -- control handle for the managed Underkeel server
rem on Windows. The server itself is the __TASK__ scheduled task (interactive
rem logon session; the task owns the port). This script only talks to the
rem task scheduler; it never runs the server directly.
rem
rem   underkeel-server start     run the task (scheduler keeps it per its settings)
rem   underkeel-server stop      end the task's running instance
rem   underkeel-server restart   end + run
rem   underkeel-server status    task state + live /api/status (default)
rem   underkeel-server logs [n]  last n lines of the server log
rem
rem Installed by install.ps1 (task name / port substituted at install).
setlocal
set TASK=__TASK__
set PORT=__PORT__
set LOG=%USERPROFILE%\.underkeel\logs\server.log
set ERR=%USERPROFILE%\.underkeel\logs\server-error.log

if "%~1"=="" goto status
if /I "%~1"=="start" goto start
if /I "%~1"=="stop" goto stop
if /I "%~1"=="restart" goto restart
if /I "%~1"=="status" goto status
if /I "%~1"=="logs" goto logs
echo usage: underkeel-server {start^|stop^|restart^|status^|logs [n]} 1>&2
exit /b 2

:start
schtasks /Run /TN "%TASK%"
goto :eof

:stop
schtasks /End /TN "%TASK%"
echo task ended; the server stays down until: underkeel-server start (or next logon)
goto :eof

:restart
schtasks /End /TN "%TASK%" >nul 2>&1
schtasks /Run /TN "%TASK%"
goto :eof

:status
schtasks /Query /TN "%TASK%" /FO LIST | findstr /C:"Status" /C:"TaskName"
echo|set /p="server: "
curl -s --max-time 4 "http://127.0.0.1:%PORT%/api/status" || echo not answering on port %PORT%
echo.
goto :eof

:logs
set N=%~2
if "%N%"=="" set N=40
powershell -NoProfile -Command "Get-Content -Tail %N% '%LOG%','%ERR%' -ErrorAction SilentlyContinue"
goto :eof
