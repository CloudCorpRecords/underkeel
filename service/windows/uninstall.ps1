# uninstall.ps1 -- remove the managed Underkeel server (Windows).
# Unregisters the scheduled task and removes the generated control files.
# Logs under %USERPROFILE%\.underkeel\logs\ are left in place.
#
#   .\uninstall.ps1 [-TaskName TreeUnderkeelServer]

param([string]$TaskName = "TreeUnderkeelServer")

$ErrorActionPreference = "Continue"
$CtlDir = Join-Path $env:USERPROFILE ".underkeel\bin"
# Stop the server first, through the installed control script: its stop
# also kills the port listener. Unregistering alone orphans a running
# server (measured 2026-12-04: task gone, server still answering).
$Ctl = Join-Path $CtlDir "underkeel-server.cmd"
if (Test-Path $Ctl) { & $Ctl stop | Out-Host; Start-Sleep -Seconds 2 }
Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
Remove-Item (Join-Path $CtlDir "run-server.cmd") -ErrorAction SilentlyContinue
Remove-Item (Join-Path $CtlDir "underkeel-server.cmd") -ErrorAction SilentlyContinue
Remove-Item (Join-Path $CtlDir "run-hidden.vbs") -ErrorAction SilentlyContinue
Write-Host "task $TaskName removed; the server is down and will not start at logon."
