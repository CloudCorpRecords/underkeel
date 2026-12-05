# uninstall.ps1 -- remove the managed Underkeel server (Windows).
# Unregisters the scheduled task and removes the generated control files.
# Logs under %USERPROFILE%\.underkeel\logs\ are left in place.
#
#   .\uninstall.ps1 [-TaskName TreeUnderkeelServer]

param([string]$TaskName = "TreeUnderkeelServer")

$ErrorActionPreference = "Continue"
Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
$CtlDir = Join-Path $env:USERPROFILE ".underkeel\bin"
Remove-Item (Join-Path $CtlDir "run-server.cmd") -ErrorAction SilentlyContinue
Remove-Item (Join-Path $CtlDir "underkeel-server.cmd") -ErrorAction SilentlyContinue
Remove-Item (Join-Path $CtlDir "run-hidden.vbs") -ErrorAction SilentlyContinue
Write-Host "task $TaskName removed; the server is down and will not start at logon."
