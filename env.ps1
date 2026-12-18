# Dot-source this (". .\env.ps1") to keep every cache inside the project folder.
$root = $PSScriptRoot
$env:UV_CACHE_DIR = "$root\cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$root\tools\python"
$env:PIP_CACHE_DIR = "$root\cache\pip"
$env:TORCH_HOME = "$root\cache\torch"
$env:HF_HOME = "$root\cache\hf"
$env:XDG_CACHE_HOME = "$root\cache"
$env:TMP = "$root\cache\tmp"
$env:TEMP = "$root\cache\tmp"
$env:PYTHONUTF8 = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
New-Item -ItemType Directory -Force $env:TMP | Out-Null
$env:PATH = "$root\tools\uvpkg\bin;$root\.venv\Scripts;" + $env:PATH
