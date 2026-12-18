# Follow-up studies after the main grid. Every step skips work that is already finished, so re-running
# this script after a crash or reboot continues where it stopped.
#   powershell -ExecutionPolicy Bypass -File .\followups.ps1
. "$PSScriptRoot\env.ps1"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null
function Step($name, [scriptblock]$cmd) {
  "$(Get-Date -f s) start $name" | Add-Content logs\followups.log
  & $cmd *>> "logs\followup_$name.out"
  "$(Get-Date -f s) end $name (exit $LASTEXITCODE)" | Add-Content logs\followups.log
}
Step classical  { .venv\Scripts\python.exe -u src\classical.py }
Step cost       { .venv\Scripts\python.exe -u src\cost.py }
Step robustness { .venv\Scripts\python.exe -u src\robustness.py main }
Step gradcam_resnet50 { .venv\Scripts\python.exe -u src\gradcam.py resnet50 V4 }
Step gradcam_convnext { .venv\Scripts\python.exe -u src\gradcam.py convnext_t V4 }
$env:BEST_VARIANT = 'V4'
Step curves { powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_all.ps1" -Stage curves }
"$(Get-Date -f s) ALL FOLLOW-UPS DONE" | Add-Content logs\followups.log
