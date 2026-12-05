' run-hidden.vbs -- windowless launcher for the Underkeel server wrapper.
' The scheduled task runs this file with wscript.exe; it starts
' run-server.cmd (its sibling in .underkeel\bin) with the window hidden
' and waits for it, so the task instance stays alive for exactly as
' long as the server runs. A plain "cmd.exe /c run-server.cmd" task
' action materializes a visible console window on Windows 11 (inside
' Windows Terminal when that is the default terminal handler) -- this
' shim is what keeps the service windowless. Installed by install.ps1.
Option Explicit
Dim sh, fso, dir, target
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
target = dir & "\run-server.cmd"
Set sh = CreateObject("WScript.Shell")
sh.Run "cmd /c """ & target & """", 0, True
