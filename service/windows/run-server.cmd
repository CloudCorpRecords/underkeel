@echo off
rem run-server.cmd -- wrapper the TreeUnderkeelServer scheduled task runs.
rem Task Scheduler has no StandardOutPath, so the wrapper owns the log
rem redirection. Placeholders are substituted by install.ps1.
rem This file is generated; edit install.ps1's parameters, not this file.
"__BIN__" serve --port __PORT__ --model __MODEL__ >> "%USERPROFILE%\.underkeel\logs\server.log" 2>> "%USERPROFILE%\.underkeel\logs\server-error.log"
