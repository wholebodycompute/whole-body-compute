# ==============================================================================
# Whole Body Compute - 60-Second Sovereign Agent Runtime Installer (PowerShell)
# Hosted at:
#   irm https://wholebodycompute.com/begin.ps1 | iex
# ==============================================================================
$ErrorActionPreference = "Stop"

function Format-ProgressBar {
    param([int]$Percent)
    $p = [Math]::Max(0, [Math]::Min(100, $Percent))
    $filled = [int][Math]::Floor($p * 20 / 100)
    $empty = 20 - $filled
    $bar = ("█" * $filled) + ("░" * $empty)
    return ("[{0}] {1,3}%" -f $bar, $p)
}

function Write-StepDone {
    param([int]$Percent, [string]$Message)
    $bar = Format-ProgressBar -Percent $Percent
    Write-Host "  ✓ " -ForegroundColor Green -NoNewline
    Write-Host "$bar  " -ForegroundColor DarkGray -NoNewline
    Write-Host $Message
}

function Write-StepNote {
    param([string]$Message)
    Write-Host "  • $Message" -ForegroundColor DarkGray
}

function Invoke-WithProgress {
    param(
        [string]$Label,
        [int]$StartPct,
        [int]$EndPct,
        [scriptblock]$Action
    )
    $bar = Format-ProgressBar -Percent $StartPct
    Write-Host "  ⠋ " -ForegroundColor Cyan -NoNewline
    Write-Host "$bar  $Label..." -NoNewline
    Write-Progress -Activity "Whole Body Compute Installer" -Status $Label -PercentComplete $StartPct
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $ok = $false
    try {
        & $Action
        $ok = $true
    } catch {
        $ok = $false
    } finally {
        $sw.Stop()
        Write-Progress -Activity "Whole Body Compute Installer" -Completed
        Write-Host ""
    }
    return [PSCustomObject]@{
        Success = $ok
        Elapsed = [int][Math]::Round($sw.Elapsed.TotalSeconds)
    }
}

Write-Host ""
Write-Host "Whole Body Compute - Sovereign Agent OS Awakening (Windows)" -ForegroundColor Cyan
Write-Host "════════════════════════════════════════════════════════════════════"
Write-Host "  • Platform: Windows ($([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture))"
Write-Host "  • Workspace: $((Get-Location).Path)"
Write-Host "  ! Note: Apple Silicon Metal organs degrade gracefully on Windows; Blood-Brain Barrier AST Slicer, Secret Guard, Memory & FinOps run natively." -ForegroundColor Yellow
Write-Host ""

function Add-UserBinToPath {
    foreach ($dir in @("$HOME\.local\bin", "$HOME\.cargo\bin", "$env:APPDATA\Python\Scripts")) {
        if ((Test-Path $dir) -and ($env:Path -notlike "*$dir*")) {
            $env:Path = "$dir;$env:Path"
        }
    }
}

Add-UserBinToPath

$detected = @()
if (Get-Command uv -ErrorAction SilentlyContinue) { $detected += "uv" }
if (Get-Command python -ErrorAction SilentlyContinue) { $detected += "python" }
elseif (Get-Command python3 -ErrorAction SilentlyContinue) { $detected += "python3" }
$envSummary = if ($detected.Count -gt 0) { $detected -join ", " } else { "PowerShell" }
Write-StepDone -Percent 15 -Message "Environment ready ($envSummary)"

$bodyCmd = Get-Command body -ErrorAction SilentlyContinue
if ($bodyCmd) {
    Write-StepDone -Percent 40 -Message "Found existing 'body' CLI: $($bodyCmd.Source)"
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($uvCmd -and ($env:WBC_SKIP_UPGRADE -ne "1")) {
        $res = Invoke-WithProgress -Label "Checking for CLI updates via uv" -StartPct 45 -EndPct 80 -Action {
            & $uvCmd.Source tool upgrade whole-body-compute 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "upgrade failed" }
        }
        if ($res.Success) {
            Write-StepDone -Percent 80 -Message "CLI up to date via uv ($($res.Elapsed)s)"
        } else {
            Write-StepDone -Percent 80 -Message "Using existing CLI installation"
        }
    } else {
        Write-StepDone -Percent 80 -Message "Using existing CLI installation"
    }
} else {
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $uvCmd) {
        $res = Invoke-WithProgress -Label "Bootstrapping uv package manager (no admin required)" -StartPct 20 -EndPct 45 -Action {
            $env:UV_PRINT_QUIET = "1"
            Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        }
        if ($res.Success) {
            Write-StepDone -Percent 45 -Message "Bootstrapped uv package manager ($($res.Elapsed)s)"
        } else {
            Write-StepNote "uv bootstrap did not complete - checking Python fallback..."
        }
        Add-UserBinToPath
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    }

    if ($uvCmd) {
        $res = Invoke-WithProgress -Label "Installing whole-body-compute via uv" -StartPct 50 -EndPct 80 -Action {
            & $uvCmd.Source tool install whole-body-compute 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "uv install failed" }
        }
        Add-UserBinToPath
        $bodyCmd = Get-Command body -ErrorAction SilentlyContinue
        if ($bodyCmd) {
            Write-StepDone -Percent 80 -Message "Installed whole-body-compute via uv ($($res.Elapsed)s)"
        } else {
            Write-StepNote "PyPI wheel unavailable - installing from GitHub via uv..."
            $res2 = Invoke-WithProgress -Label "Installing from GitHub via uv" -StartPct 65 -EndPct 80 -Action {
                & $uvCmd.Source tool install "git+https://github.com/wholebodycompute/whole-body-compute.git" 2>&1 | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "uv git install failed" }
            }
            Add-UserBinToPath
            $bodyCmd = Get-Command body -ErrorAction SilentlyContinue
            if ($bodyCmd) {
                Write-StepDone -Percent 80 -Message "Installed whole-body-compute from GitHub ($($res2.Elapsed)s)"
            }
        }
    }

    if (-not $bodyCmd) {
        $pyCmd = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pyCmd) {
            $pyCmd = Get-Command python3 -ErrorAction SilentlyContinue
        }
        if ($pyCmd) {
            $res = Invoke-WithProgress -Label "Installing whole-body-compute via pip" -StartPct 60 -EndPct 80 -Action {
                & $pyCmd.Source -m pip install --user whole-body-compute 2>&1 | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
            }
            Add-UserBinToPath
            $bodyCmd = Get-Command body -ErrorAction SilentlyContinue
            if ($bodyCmd) {
                Write-StepDone -Percent 80 -Message "Installed whole-body-compute via pip ($($res.Elapsed)s)"
            }
        }
    }
}

Add-UserBinToPath
$bodyCmd = Get-Command body -ErrorAction SilentlyContinue
if ($bodyCmd) {
    Write-StepDone -Percent 90 -Message "Verified CLI: $($bodyCmd.Source)"
    Write-StepDone -Percent 100 -Message "Awakening workspace (body begin)..."
    & $bodyCmd.Source begin @args
} elseif (Test-Path "$HOME\.local\bin\body.exe") {
    Write-StepDone -Percent 90 -Message "Verified CLI: $HOME\.local\bin\body.exe"
    Write-StepDone -Percent 100 -Message "Awakening workspace (body begin)..."
    & "$HOME\.local\bin\body.exe" begin @args
} else {
    Write-Host "  ! Automatic CLI install did not complete on this Windows setup." -ForegroundColor Yellow
    Write-Host "  Install explicitly in PowerShell with:"
    Write-Host "    powershell -ExecutionPolicy ByPass -c `"irm https://astral.sh/uv/install.ps1 | iex`""
    Write-Host "    uv tool install whole-body-compute; body begin"
    Write-Host "  Or inside Ubuntu (WSL2):"
    Write-Host "    curl -fsSL https://wholebodycompute.com/begin | sh"
}
