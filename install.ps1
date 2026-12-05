# Underkeel one-line installer (Windows, NVIDIA CUDA build)
#
#   irm https://raw.githubusercontent.com/CloudCorpRecords/underkeel/main/install.ps1 | iex
#
# Downloads the pinned v0.3.0 Windows x64 CUDA binary from GitHub Releases,
# verifies it against the release SHA256SUMS file, and installs it as
# underkeel.exe under %LOCALAPPDATA%\Underkeel\bin (added to your user PATH).
# Fails closed: a missing checksum entry or a checksum mismatch aborts the
# install and nothing is written to the install directory.
#
# Requires: Windows x64 with an NVIDIA GPU and a current NVIDIA driver
# (the CUDA runtime is loaded dynamically from nvcuda.dll).
#
# Overrides:
#   $env:UNDERKEEL_VERSION       release version to install (default: 0.3.0)
#   $env:UNDERKEEL_INSTALL_DIR   install location

$ErrorActionPreference = 'Stop'

$Repo    = 'CloudCorpRecords/underkeel'
$Version = if ($env:UNDERKEEL_VERSION) { $env:UNDERKEEL_VERSION } else { '0.3.0' }
$Asset   = "underkeel-$Version-windows-x64-cuda.exe"
$Base    = "https://github.com/$Repo/releases/download/v$Version"

$InstallDir = if ($env:UNDERKEEL_INSTALL_DIR) {
    $env:UNDERKEEL_INSTALL_DIR
} else {
    Join-Path $env:LOCALAPPDATA 'Underkeel\bin'
}

$Tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("underkeel-install-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $Tmp | Out-Null

try {
    Write-Host "Downloading $Asset (v$Version)..."
    Invoke-WebRequest -Uri "$Base/$Asset" -OutFile (Join-Path $Tmp $Asset) -UseBasicParsing

    Write-Host "Downloading SHA256SUMS..."
    Invoke-WebRequest -Uri "$Base/SHA256SUMS" -OutFile (Join-Path $Tmp 'SHA256SUMS') -UseBasicParsing

    # Verify checksum (fail closed)
    $Expected = $null
    foreach ($Line in Get-Content (Join-Path $Tmp 'SHA256SUMS')) {
        $Parts = $Line.Trim() -split '\s+'
        if ($Parts.Count -ge 2 -and $Parts[1] -eq $Asset) { $Expected = $Parts[0].ToLower() }
    }
    if (-not $Expected) {
        throw "No checksum entry for $Asset in SHA256SUMS; refusing to install unverified."
    }
    $Actual = (Get-FileHash -Algorithm SHA256 (Join-Path $Tmp $Asset)).Hash.ToLower()
    if ($Actual -ne $Expected) {
        throw "Checksum mismatch for ${Asset}: expected $Expected, got $Actual. Aborting; nothing installed."
    }
    Write-Host "Checksum verified: $Asset sha256 $Actual"

    # Install
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Copy-Item (Join-Path $Tmp $Asset) (Join-Path $InstallDir 'underkeel.exe') -Force
    Write-Host "Installed: $(Join-Path $InstallDir 'underkeel.exe')"

    # Add to user PATH if missing
    $UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (($UserPath -split ';') -notcontains $InstallDir) {
        [Environment]::SetEnvironmentVariable('Path', ($UserPath.TrimEnd(';') + ';' + $InstallDir), 'User')
        Write-Host "Added $InstallDir to your user PATH (open a new terminal to pick it up)."
    }

    Write-Host "Verify the install with (in a new terminal):"
    Write-Host "  underkeel list"
    Write-Host "Then pull a model and run it:"
    Write-Host "  underkeel pull phi4:mini"
    Write-Host "  underkeel run phi4:mini ""The capital of France is"""
}
finally {
    Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
}
