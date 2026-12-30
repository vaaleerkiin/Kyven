[CmdletBinding()]
param(
    [string[]]$Model = @(),

    [string]$PythonExe = "",

    [switch]$RepairServer,

    [ValidateSet("auto", "base", "full")]
    [string]$RuntimeProfile = "auto",

    [string]$LtxModels = "",

    [ValidateSet("alpha", "clean-plate")]
    [string]$LtxVariant = "alpha"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

# Standalone launches can inherit module paths from a different PowerShell.
foreach ($ModuleName in 'Microsoft.PowerShell.Management', 'Microsoft.PowerShell.Utility') {
    $Manifest = [IO.Path]::Combine($PSHOME, 'Modules', $ModuleName, "$ModuleName.psd1")
    Import-Module -Name $Manifest -Scope Local -ErrorAction Stop
}

$KyvenRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$VenvRoot = Join-Path $KyvenRoot ".venv"
$VenvPython = Join-Path $VenvRoot "Scripts\python.exe"
$Requirements = Join-Path $KyvenRoot "requirements\runtime-cu128.txt"
$ModelsRoot = Join-Path $KyvenRoot "models"
$RuntimeRoot = Join-Path $KyvenRoot ".runtime"
$PipCache = Join-Path $RuntimeRoot "pip-cache"
. (Join-Path $KyvenRoot "scripts\bootstrap_python.ps1")

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Invoke-Native([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE`: $Executable $($Arguments -join ' ')"
    }
}

function Test-Python([string]$Executable, [string[]]$PrefixArguments) {
    try {
        & $Executable @PrefixArguments -I -c "import sys, struct, venv, ensurepip; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) and struct.calcsize('P') == 8 else 1)" 2>$null
        return $LASTEXITCODE -eq 0
    }
    catch {
        return $false
    }
}

function Find-BootstrapPython {
    if ($PythonExe) {
        $ResolvedPython = (Resolve-Path -LiteralPath $PythonExe).Path
        if (-not (Test-Python $ResolvedPython @())) {
            throw "PythonExe must point to 64-bit Python 3.10-3.13 with venv support: $ResolvedPython"
        }
        return [pscustomobject]@{
            Executable = $ResolvedPython
            Prefix = @()
        }
    }

    $ManagedPython = Get-KyvenManagedPythonPath $KyvenRoot
    if (Test-KyvenManagedPython $ManagedPython) {
        return [pscustomobject]@{ Executable = $ManagedPython; Prefix = @() }
    }

    $PyLauncher = Get-Command "py.exe" -ErrorAction SilentlyContinue
    # Windows Store aliases can launch UI or an unrelated system-wide installer.
    if ($PyLauncher -and $PyLauncher.Source -match '\\Microsoft\\WindowsApps\\') { $PyLauncher = $null }
    foreach ($Version in @("-3.12", "-3.13", "-3.11", "-3.10")) {
        if ($PyLauncher -and (Test-Python $PyLauncher.Source @($Version))) {
            return [pscustomobject]@{
                Executable = $PyLauncher.Source
                Prefix = @($Version)
            }
        }
    }

    $PythonCommand = Get-Command "python.exe" -ErrorAction SilentlyContinue
    if ($PythonCommand -and $PythonCommand.Source -notmatch '\\Microsoft\\WindowsApps\\' -and (Test-Python $PythonCommand.Source @())) {
        return [pscustomobject]@{
            Executable = $PythonCommand.Source
            Prefix = @()
        }
    }

    return [pscustomobject]@{
        Executable = (Install-KyvenManagedPython $KyvenRoot)
        Prefix = @()
    }
}

function Select-Models {
    $Choices = @(
        [pscustomobject]@{ Number = "1"; Id = "sam2.1-tiny"; Label = "SAM 2.1 Tiny"; Guidance = "4 GB VRAM minimum" },
        [pscustomobject]@{ Number = "2"; Id = "sam2.1-small"; Label = "SAM 2.1 Small"; Guidance = "6 GB, recommended for 8 GB" },
        [pscustomobject]@{ Number = "3"; Id = "sam2.1-base-plus"; Label = "SAM 2.1 Base+"; Guidance = "8-12 GB VRAM" },
        [pscustomobject]@{ Number = "4"; Id = "sam2.1-large"; Label = "SAM 2.1 Large"; Guidance = "12+ GB VRAM" },
        [pscustomobject]@{ Number = "11"; Id = "hq-sam2.1-large"; Label = "HQ-SAM 2.1 Large Beta"; Guidance = "fine-detail image/video masks, 12+ GB VRAM" },
        [pscustomobject]@{ Number = "5"; Id = "vitmatte-small-composition-1k"; Label = "ViTMatte Small"; Guidance = "4 GB+, refinement" },
        [pscustomobject]@{ Number = "6"; Id = "lama-2025jan-onnx"; Label = "LaMa ONNX Fast"; Guidance = "CPU / Live, fixed 512 input" },
        [pscustomobject]@{ Number = "7"; Id = "big-lama-native"; Label = "Big-LaMa Native"; Guidance = "best detail, native ROI, 4 GB+" },
        [pscustomobject]@{ Number = "8"; Id = "vitmatte-base-distinctions-646"; Label = "ViTMatte Base"; Guidance = "higher quality, 8 GB+, use tiling" },
        [pscustomobject]@{ Number = "9"; Id = "mematte-vits-aim500"; Label = "MEMatte ViT-S"; Guidance = "memory-efficient high-resolution refinement, 4 GB+" },
        [pscustomobject]@{ Number = "10"; Id = "mematte-vitb-composition-1k"; Label = "MEMatte ViT-B"; Guidance = "quality high-resolution refinement, 8 GB+" },
        [pscustomobject]@{ Number = "12"; Id = "flux2-klein-4b-q4-lanpaint"; Label = "Generative Fill - Klein 4B Q4"; Guidance = "8 GB GPU / 32 GB RAM, optional runtime + 10.83 GB models" },
        [pscustomobject]@{ Number = "14"; Id = "mage-flow-edit-turbo-q6"; Label = "Generative Fill - Mage Edit Turbo Q6"; Guidance = "8 GB GPU / 32 GB RAM, 7.69 GB verified models and runtime" },
        [pscustomobject]@{ Number = "13"; Id = "moss-anypaint-int8"; Label = "Generative Fill - MOSS AnyPaint INT8"; Guidance = "Mask input, Apache-2.0 weights, 8 GB GPU / 32 GB RAM, 14.36 GB models" },
        [pscustomobject]@{ Number = "0"; Id = "none"; Label = "No model"; Guidance = "install runtime only" }
    )

    Write-Host ""
    Write-Host "Select one or more models to install" -ForegroundColor Yellow
    foreach ($Choice in $Choices) {
        Write-Host "  $($Choice.Number)) $($Choice.Label) - $($Choice.Guidance)"
    }
    Write-Host ""
    $Answer = Read-Host "Enter numbers separated by commas [2,5]"
    if ([string]::IsNullOrWhiteSpace($Answer)) {
        $Answer = "2,5"
    }

    $Selected = @()
    foreach ($Part in ($Answer -split "[,; ]+")) {
        if ([string]::IsNullOrWhiteSpace($Part)) {
            continue
        }
        $Match = $Choices | Where-Object Number -eq $Part
        if (-not $Match) {
            throw "Unknown model choice '$Part'. Run the installer again and enter 0-14."
        }
        if ($Match.Id -eq "none") {
            $AnswerParts = @($Answer -split "[,; ]+" | Where-Object { $_ })
            if ($AnswerParts.Count -gt 1) {
                throw "Choice 0 (no model) cannot be combined with another model."
            }
            return @()
        }
        if ($Selected -notcontains $Match.Id) {
            $Selected += $Match.Id
        }
    }
    return $Selected
}

function Resolve-RequestedModels([string[]]$RequestedModels) {
    $Allowed = @(
        "sam2.1-tiny",
        "sam2.1-small",
        "sam2.1-base-plus",
        "sam2.1-large",
        "hq-sam2.1-large",
        "vitmatte-small-composition-1k",
        "lama-2025jan-onnx",
        "big-lama-native",
        "vitmatte-base-distinctions-646",
        "mematte-vits-aim500",
        "mematte-vitb-composition-1k",
        "flux2-klein-4b-q4-lanpaint",
        "mage-flow-edit-turbo-q6",
        "moss-anypaint-int8"
    )
    if (-not $RequestedModels -or $RequestedModels.Count -eq 0) {
        return @(Select-Models)
    }

    $Resolved = @()
    $RequestedParts = @($RequestedModels | ForEach-Object { $_ -split "[,; ]+" } | Where-Object { $_ })
    if ($RequestedParts -contains "none" -and $RequestedParts.Count -gt 1) {
        throw "Model 'none' cannot be combined with another model."
    }
    foreach ($Requested in $RequestedModels) {
        foreach ($Item in ($Requested -split "[,; ]+")) {
            if ([string]::IsNullOrWhiteSpace($Item)) {
                continue
            }
            if ($Item -eq "none") {
                if ($RequestedModels.Count -gt 1 -or $Resolved.Count -gt 0) {
                    throw "Model 'none' cannot be combined with another model."
                }
                return @()
            }
            if ($Allowed -notcontains $Item) {
                throw "Unknown model '$Item'. Allowed values: $($Allowed -join ', '), none."
            }
            if ($Resolved -notcontains $Item) {
                $Resolved += $Item
            }
        }
    }
    return $Resolved
}

function Stop-LocalKyvenLaunchers {
    $LauncherPath = (Join-Path $VenvRoot "Scripts\kyven.exe")
    $Launchers = @(Get-Process -Name "kyven" -ErrorAction SilentlyContinue | Where-Object {
        try {
            $_.Path -and ([string]::Equals($_.Path, $LauncherPath, [System.StringComparison]::OrdinalIgnoreCase))
        }
        catch {
            $false
        }
    })
    if ($Launchers.Count -eq 0) {
        return
    }

    Write-Step "Stopping the Kyven server from this repository before updating"
    $Launchers | Stop-Process -Force
    $Launchers | Wait-Process -Timeout 10 -ErrorAction SilentlyContinue
}

function Save-KyvenEnvironment {
    # Keep the original in place until a usable bootstrap interpreter is available.
    # Rename within this checkout. Never follow a junction to another installation.
    $Directory = Get-Item -LiteralPath $VenvRoot -Force
    $BackupName = ".venv.backup-" + [guid]::NewGuid().ToString("N")
    $Backup = [IO.Path]::GetFullPath((Join-Path $KyvenRoot $BackupName))
    if (-not $Directory.PSIsContainer -or $Directory.FullName -ne $VenvRoot -or
        $Directory.Parent.FullName -ne $KyvenRoot -or $Directory.Name -ne ".venv" -or
        ($Directory.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        [IO.Path]::GetDirectoryName($Backup) -ne $KyvenRoot) {
        throw "Cannot safely back up the Python environment at $VenvRoot"
    }
    Rename-Item -LiteralPath $VenvRoot -NewName $BackupName -ErrorAction Stop
    Write-Host "Previous Python environment saved at $Backup"
    return $Backup
}

Write-Host "Kyven portable installer" -ForegroundColor White
Write-Host "Repository: $KyvenRoot"
Write-Host "Nothing will be installed outside this repository."
Write-Host "Nuke init.py will not be modified."

if ($RepairServer) {
    if ($Model.Count -or $LtxModels -or $RuntimeProfile -eq "full") {
        throw "Use -RepairServer separately from model or full runtime installation."
    }
    $Model = @("none")
    $RuntimeProfile = "base"
}
$SelectedModels = @(Resolve-RequestedModels $Model)
$Lightweight = $RuntimeProfile -eq "base" -or (
    $RuntimeProfile -eq "auto" -and $SelectedModels.Count -gt 0 -and
    @($SelectedModels | Where-Object { $_ -ne "mage-flow-edit-turbo-q6" }).Count -eq 0
)
if ($SelectedModels.Count -gt 0) {
    Write-Host "Models: $($SelectedModels -join ', ')"
}
else {
    Write-Host "Models: none"
}

if (-not (Test-Path -LiteralPath $Requirements -PathType Leaf)) {
    throw "Runtime requirements file was not found: $Requirements"
}

New-Item -ItemType Directory -Force -Path $RuntimeRoot, $PipCache, $ModelsRoot | Out-Null
$env:PIP_CACHE_DIR = $PipCache
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

$InstallerPath = $env:PATH
$Backup = $null
Push-Location $KyvenRoot
try {
    # A Windows venv launcher still exists when its base python.exe is gone (exit 103).
    if ((Test-Path -LiteralPath $VenvPython -PathType Leaf) -and (Test-Python $VenvPython @())) {
        Write-Step "Reusing the existing private Python environment"
    }
    else {
        Write-Step "Preparing a working Python interpreter for Kyven"
        $Bootstrap = Find-BootstrapPython
        if (Test-Path -LiteralPath $VenvRoot) {
            if (-not (Test-Path -LiteralPath (Join-Path $VenvRoot "pyvenv.cfg") -PathType Leaf)) {
                throw "Unrecognized directory at $VenvRoot. Move it aside before installing Kyven."
            }
            $Backup = Save-KyvenEnvironment
        }
        Invoke-Native $Bootstrap.Executable ($Bootstrap.Prefix + @("-I", "-m", "venv", $VenvRoot))
        if (-not (Test-Python $VenvPython @())) {
            throw "Could not start the new Kyven Python environment: $VenvPython"
        }
    }

    if (-not $RepairServer) { Stop-LocalKyvenLaunchers }

    Write-Step "Updating packaging tools inside .venv"
    Invoke-Native $VenvPython @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")

    Invoke-Native $VenvPython @("-I", (Join-Path $KyvenRoot "scripts\setup_opencv.py"))
    Write-Step "Installing Kyven inside .venv"
    Invoke-Native $VenvPython @("-m", "pip", "install", "--upgrade", ".[tracking,alpha-web]")

    $LtxSetup = Join-Path $KyvenRoot "scripts\setup_ltx_alpha.py"
    if ($LtxModels) {
        Write-Step "Preparing LTX $LtxVariant from the local model library"
        Invoke-Native $VenvPython @("-I", $LtxSetup, "--models", $LtxModels, "--models-dir", $ModelsRoot, "--variant", $LtxVariant)
    } elseif (-not $RepairServer) {
        Invoke-Native $VenvPython @("-I", $LtxSetup, "--if-installed", "--models-dir", $ModelsRoot)
    }

    if (-not $Lightweight) {
        Write-Step "Installing the pinned core runtime and native SAM 2 / HQ-SAM 2"
        Invoke-Native $VenvPython @("-I", (Join-Path $KyvenRoot "scripts\setup_sam2.py"), "--core")
        Invoke-Native $VenvPython @("-I", (Join-Path $KyvenRoot "scripts\setup_tracking.py"), "--if-installed")
    }

    foreach ($SelectedModel in $SelectedModels) {
        if ($SelectedModel -eq "flux2-klein-4b-q4-lanpaint") {
            Write-Step "Installing the private Generative Fill runtime"
            Invoke-Native $VenvPython @("-I", (Join-Path $KyvenRoot "scripts\setup_generative_fill.py"))
        }
        if ($SelectedModel -eq "mage-flow-edit-turbo-q6") {
            Write-Step "Installing the native Generative Fill runtime"
            Invoke-Native $VenvPython @("-I", (Join-Path $KyvenRoot "scripts\setup_mage_fill.py"))
        }
        if ($SelectedModel -eq "moss-anypaint-int8") {
            Write-Step "Installing the private MOSS AnyPaint runtime"
            Invoke-Native $VenvPython @("-I", (Join-Path $KyvenRoot "scripts\setup_moss_fill.py"))
        }
        Write-Step "Downloading and verifying $SelectedModel"
        Invoke-Native $VenvPython @(
            "-m", "kyven.cli", "models", "download", $SelectedModel,
            "--models-dir", $ModelsRoot
        )
    }
    if ($SelectedModels.Count -eq 0) {
        Write-Step "Skipping model download"
    }

    Write-Step "Checking the installed runtime"
    # Match the external server's DLL search path once dependency installation is complete.
    $env:PATH = "$VenvRoot\Scripts;$env:SystemRoot\System32;$env:SystemRoot"
    if ($Lightweight) {
        # A PowerShell child launched by Nuke also inherits its Win32 DLL directory.
        Invoke-Native $VenvPython @("-I", "-c", "from kyven.server.bootstrap import reset_inherited_dll_directory; reset_inherited_dll_directory(); import numpy, PIL, onnxruntime, cv2, OpenEXR; from scipy.sparse.linalg import splu; import kyven.server.app; print('Kyven lightweight base ready')")
    }
    else {
      Invoke-Native $VenvPython @(
        "-I", "-c",
        "from kyven.server.bootstrap import reset_inherited_dll_directory; reset_inherited_dll_directory(); import torch, onnxruntime, timm, OpenEXR; from scipy.sparse.linalg import splu; from transformers import VitMatteForImageMatting; from kyven.runtime_checks import check_sam2; check_sam2(); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
      )
    }
    if (-not $Lightweight) {
        Invoke-Native $VenvPython @("-m", "pip", "check")
    }
    if ($RepairServer) {
        Invoke-Native $VenvPython @("-I", (Join-Path $KyvenRoot "src\kyven\server\bootstrap.py"), "serve", "--help")
        Write-Step "Kyven Server environment verified. Restart Nuke and click Start Server."
        return
    }
    Invoke-Native $VenvPython @("-m", "kyven.cli", "models", "list", "--models-dir", $ModelsRoot)
}
catch {
    if ($Backup) {
        if (Test-Path -LiteralPath $VenvRoot) { Save-KyvenEnvironment | Out-Null }
        if ([IO.Path]::GetDirectoryName($Backup) -ne $KyvenRoot -or
            (Get-Item -LiteralPath $Backup -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Could not safely restore $Backup"
        }
        Rename-Item -LiteralPath $Backup -NewName ".venv" -ErrorAction Stop
        Write-Warning "Installation failed. Restored the original .venv."
    }
    throw
}
finally {
    $env:PATH = $InstallerPath
    Pop-Location
}

$PluginPath = (Join-Path $KyvenRoot "hosts\nuke").Replace("\", "/")
$SuggestedInit = Join-Path $env:USERPROFILE ".nuke\init.py"

Write-Host ""
Write-Host "Kyven portable installation completed." -ForegroundColor Green
Write-Host ""
Write-Host "Manually add these lines to:" -ForegroundColor Yellow
Write-Host "  $SuggestedInit"
Write-Host ""
Write-Host "import nuke" -ForegroundColor White
Write-Host "nuke.pluginAddPath(`"$PluginPath`")" -ForegroundColor White
Write-Host ""
if ($SelectedModels -contains "moss-anypaint-int8") {
    Write-Host "Restart Nuke and choose Kyven > Generative Fill. Select MOSS AnyPaint INT8 and connect Roto to Mask."
}
elseif ($SelectedModels -contains "mage-flow-edit-turbo-q6") {
    Write-Host "Then restart Nuke and choose Kyven > Generative Fill. Select Mage-Flow Edit Turbo Q6."
}
else { Write-Host "Then restart Nuke and choose the required node under Kyven." }
Write-Host "To update later: pull the repository and run install.ps1 again."
Write-Host "To install more models, rerun the script and select them from the menu."
