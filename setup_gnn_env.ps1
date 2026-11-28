# Creates the "gnn" venv used by ncc_utils/gnn_*.py and ncc_utils/final_*.py.
#
# The venv is built on top of the MNE Python installation (--system-site-packages), so it
# reuses mne / numpy / scipy / scikit-learn / pandas from there and only adds PyTorch (CUDA),
# torch_geometric, timm and einops (see requirements_gnn.txt).
#
# Usage (PowerShell, from the project root):
#   powershell -ExecutionPolicy Bypass -File setup_gnn_env.ps1
# Optional arguments:
#   -MnePython  path to the MNE python.exe   (default: C:\Users\marti\mne-python\1.10.0_0\python.exe)
#   -EnvDir     where to create the venv     (default: D:\Universidad\2026_2\neuroia\envs\gnn)

param(
    [string]$MnePython = "C:\Users\marti\mne-python\1.10.0_0\python.exe",
    [string]$EnvDir = "D:\Universidad\2026_2\neuroia\envs\gnn"
)

$ErrorActionPreference = "Stop"
$req = Join-Path $PSScriptRoot "requirements_gnn.txt"

if (-not (Test-Path $MnePython)) { throw "MNE python not found: $MnePython" }
if (Test-Path $EnvDir) { throw "$EnvDir already exists; remove it or pass another -EnvDir" }

& $MnePython -m venv --system-site-packages $EnvDir
$py = Join-Path $EnvDir "Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r $req

# Check: torch sees the GPU, and the MNE packages are visible from the venv
& $py -c "import torch, torch_geometric, timm, mne; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available()); print('pyg', torch_geometric.__version__, '| timm', timm.__version__, '| mne', mne.__version__)"
