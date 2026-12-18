# Downloads the official ISIC files to data\raw. Re-running resumes partial files.
$ErrorActionPreference = 'Continue'
$dst = Join-Path (Split-Path $PSScriptRoot) 'data\raw'
New-Item -ItemType Directory -Force $dst | Out-Null
$base = 'https://isic-archive.s3.amazonaws.com/challenges'
$files = @(
 '2018/ISIC2018_Task3_Training_GroundTruth.zip',
 '2018/ISIC2018_Task3_Training_LesionGroupings.csv',
 '2018/ISIC2018_Task3_Test_GroundTruth.zip',
 '2019/ISIC_2019_Training_GroundTruth.csv',
 '2019/ISIC_2019_Training_Metadata.csv',
 '2018/ISIC2018_Task3_Test_Input.zip',
 '2018/ISIC2018_Task3_Training_Input.zip',
 '2019/ISIC_2019_Training_Input.zip')
foreach ($f in $files) {
  $name = $f.Split('/')[-1]
  $out = Join-Path $dst $name
  $expected = [int64]((curl.exe -sI "$base/$f" | Select-String 'Content-Length:\s*(\d+)').Matches[0].Groups[1].Value)
  for ($try = 1; $try -le 6; $try++) {
    if ((Test-Path $out) -and ((Get-Item $out).Length -eq $expected)) { break }
    Write-Output "[$(Get-Date -f HH:mm:ss)] $name try $try"
    curl.exe -sS -L -C - --retry 5 --retry-delay 5 -o $out "$base/$f"
  }
  $got = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
  Write-Output ("[{0}] {1}: {2} / {3} bytes {4}" -f (Get-Date -f HH:mm:ss), $name, $got, $expected, $(if ($got -eq $expected) {'OK'} else {'INCOMPLETE'}))
}
Write-Output 'DOWNLOADS DONE'
