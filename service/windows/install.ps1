# install.ps1 -- install (or update) the managed Underkeel server on Windows.
#
# Registers one named Task Scheduler task (default TreeUnderkeelServer) in
# the interactive logon session -- the session must own the server because a
# process started over SSH is reaped when the session ends. The task action
# is wscript.exe running run-hidden.vbs, a windowless shim that launches
# run-server.cmd (which redirects the server's output to
# %USERPROFILE%\.underkeel\logs\) hidden and waits for it; a plain
# "cmd.exe /c run-server.cmd" action materializes a visible console window
# on Windows 11 (inside Windows Terminal when that is the default terminal
# handler). The task runs at logon, with restart-on-failure
# (1 minute, 3 attempts) as the KeepAlive analogue. One named supervisor
# owns the port; consumers probe and adopt, never bind a second instance.
#
# Idempotent: if the task already runs the same wrapper and the generated
# files match, the script reports "unchanged" and touches nothing.
#
# Usage (from this directory, in PowerShell):
#   .\install.ps1 [-BinaryPath <path>] [-Model phi4:mini] [-Port 11435]
#                 [-TaskName TreeUnderkeelServer] [-WorkingDir <path>]
#
# BinaryPath defaults to <repo>\target\release\underkeel.exe if built,
# else `underkeel.exe` on PATH.

param(
  [string]$BinaryPath,
  [string]$Model = "phi4:mini",
  [int]$Port = 11435,
  [string]$TaskName = "TreeUnderkeelServer",
  [string]$WorkingDir
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
if (-not $WorkingDir) { $WorkingDir = $RepoRoot }

if (-not $BinaryPath) {
  $built = Join-Path $RepoRoot "target\release\underkeel.exe"
  if (Test-Path $built) { $BinaryPath = $built }
  elseif (Get-Command underkeel.exe -ErrorAction SilentlyContinue) {
    $BinaryPath = (Get-Command underkeel.exe).Source
  } else {
    Write-Error "no underkeel binary found -- build it (cargo build --release) or pass -BinaryPath"
    exit 1
  }
}
if (-not (Test-Path $BinaryPath)) { Write-Error "binary not found: $BinaryPath"; exit 1 }
$BinaryPath = (Resolve-Path $BinaryPath).Path

$CtlDir = Join-Path $env:USERPROFILE ".underkeel\bin"
$LogDir = Join-Path $env:USERPROFILE ".underkeel\logs"
New-Item -ItemType Directory -Force -Path $CtlDir, $LogDir | Out-Null

function Render([string]$Template, [string]$Out) {
  (Get-Content $Template -Raw) `
    -replace "__BIN__", $BinaryPath `
    -replace "__MODEL__", $Model `
    -replace "__PORT__", "$Port" `
    -replace "__TASK__", $TaskName | Set-Content -Path $Out -Encoding ASCII
}

$RunCmd = Join-Path $CtlDir "run-server.cmd"
$CtlCmd = Join-Path $CtlDir "underkeel-server.cmd"
$ShimVbs = Join-Path $CtlDir "run-hidden.vbs"
$changed = $false
foreach ($pair in @(@("$ScriptDir\run-server.cmd", $RunCmd), @("$ScriptDir\underkeel-server.cmd", $CtlCmd), @("$ScriptDir\run-hidden.vbs", $ShimVbs))) {
  $tmp = [System.IO.Path]::GetTempFileName()
  Render $pair[0] $tmp
  if ((Test-Path $pair[1]) -and ((Get-FileHash $tmp).Hash -eq (Get-FileHash $pair[1]).Hash)) {
    Write-Host "$($pair[1]): unchanged"
  } else {
    Copy-Item $tmp $pair[1] -Force
    Write-Host "$($pair[1]): installed/updated"
    $changed = $true
  }
  Remove-Item $tmp
}

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
$actionMatches = $false
if ($existing) {
  $action = $existing.Actions | Select-Object -First 1
  if ($action.Execute -match "wscript(\.exe)?$" -and $action.Arguments -match [regex]::Escape($ShimVbs)) {
    $actionMatches = $true
  }
}

# An install whose task action is the pre-shim "cmd.exe /c run-server.cmd"
# is not a match: it falls through and is re-registered with the windowless
# action (the migration path), and the newly rendered shim file makes
# $changed true as well, so the migration is never skipped as "unchanged".
if ($existing -and $actionMatches -and -not $changed) {
  Write-Host "task $TaskName`: unchanged -- already installed; the running service was left untouched."
  exit 0
}

$action = New-ScheduledTaskAction -Execute "wscript.exe" -Argument "`"$ShimVbs`"" -WorkingDirectory $WorkingDir
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) `
  -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
  -Principal $principal -Settings $settings -Force | Out-Null
Write-Host "task $TaskName registered (bin: $BinaryPath, model: $Model, port: $Port)"

Start-ScheduledTask -TaskName $TaskName
Write-Host "task started -- check: `"$CtlCmd`" status"
