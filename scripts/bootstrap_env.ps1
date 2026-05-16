param(
    [string]$PythonExe = "python",
    [switch]$InstallTorch = $true,
    [switch]$InstallTorchAudio = $false,
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu126"
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$venvPath = Join-Path $repoRoot ".venv"
$venvPython = Join-Path $venvPath "Scripts\\python.exe"
$requirementsPath = Join-Path $repoRoot "requirements.txt"

Write-Host "[bootstrap] Creating virtual environment with $PythonExe"
& $PythonExe -m venv $venvPath --without-pip

Write-Host "[bootstrap] Upgrading pip tooling"
& $PythonExe -m pip --python $venvPython install --upgrade pip setuptools wheel

if ($InstallTorch) {
    $torchPackages = @("torch", "torchvision")
    if ($InstallTorchAudio) {
        $torchPackages += "torchaudio"
    }

    Write-Host "[bootstrap] Installing PyTorch packages from $TorchIndexUrl"
    & $PythonExe -m pip --python $venvPython install @torchPackages --index-url $TorchIndexUrl
}

Write-Host "[bootstrap] Installing project requirements"
& $PythonExe -m pip --python $venvPython install -r $requirementsPath

Write-Host "[bootstrap] Verifying core packages"
& $venvPython -c "import sys; import torch; import cv2; import numpy; print({'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(), 'opencv': cv2.__version__, 'numpy': numpy.__version__})"
