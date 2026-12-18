# Runs a stage until every run is finished. If Python crashes (driver reset, out of memory, ...) the loop
# starts it again and it resumes from the last finished epoch. After a reboot, just run this again.
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Stage main
param([string]$Stage = 'main', [int]$MaxFailures = 20)
. "$PSScriptRoot\env.ps1"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null
$fail = 0
while ($fail -lt $MaxFailures) {
  "$(Get-Date -f s) start stage $Stage (failures so far: $fail)" | Add-Content logs\run_all.log
  & .venv\Scripts\python.exe -u src\run_grid.py --stage $Stage *>> "logs\$Stage.out"
  $code = $LASTEXITCODE
  if ($code -eq 0) { "$(Get-Date -f s) stage $Stage complete" | Add-Content logs\run_all.log; break }
  if ($code -eq 3) {   # all trained, some runs wait for the external test data
    "$(Get-Date -f s) waiting for external data" | Add-Content logs\run_all.log
    Start-Sleep -Seconds 300; continue
  }
  $fail++
  "$(Get-Date -f s) exit code $code; restarting in 30 s" | Add-Content logs\run_all.log
  Start-Sleep -Seconds 30
}
