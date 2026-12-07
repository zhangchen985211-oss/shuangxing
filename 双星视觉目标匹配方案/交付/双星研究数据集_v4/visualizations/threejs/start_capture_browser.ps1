param([int]$Port = 9237)
$ErrorActionPreference = 'Stop'
try {
    $existing = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/json/version" -TimeoutSec 2
    if ($existing.webSocketDebuggerUrl) {
        Write-Output "CDP is already available on port $Port. No browser was restarted."
        exit 0
    }
} catch { }
$candidates = @(
    (Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'),
    (Join-Path $env:ProgramFiles 'Microsoft\Edge\Application\msedge.exe'),
    (Join-Path $env:LOCALAPPDATA 'Microsoft\Edge\Application\msedge.exe')
)
$edgePath = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $edgePath) { throw 'Microsoft Edge was not found in the standard installation paths.' }
$profilePath = Join-Path ([System.IO.Path]::GetTempPath()) ('satellite-threejs-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $profilePath | Out-Null
$arguments = @('--headless=new', "--remote-debugging-port=$Port",
    ('--user-data-dir="' + $profilePath + '"'), '--no-first-run', '--no-default-browser-check',
    '--disable-background-networking', '--disable-component-update', '--disable-sync',
    '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--hide-scrollbars', 'about:blank')
$captureProcess = Start-Process -FilePath $edgePath -ArgumentList $arguments -WindowStyle Hidden -PassThru
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    Start-Sleep -Milliseconds 500
    try {
        $version = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/json/version" -TimeoutSec 1
        if ($version.webSocketDebuggerUrl) {
            Write-Output "Ready: $($version.Browser); CDP port $Port; process $($captureProcess.Id)"
            Write-Output "Dedicated temporary profile: $profilePath"
            Write-Output 'Use CDP Browser.close on this endpoint after capture; do not close other Edge sessions.'
            exit 0
        }
    } catch { }
}
throw "Dedicated capture browser did not become ready; process $($captureProcess.Id); profile $profilePath"
