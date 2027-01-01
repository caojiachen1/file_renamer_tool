param([switch]$Test, [switch]$Benchmark)
$ErrorActionPreference = 'Stop'
if (-not $env:GPUI_FXC_PATH) {
    $kits = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots').KitsRoot10
    $fxc = Get-ChildItem (Join-Path $kits 'bin\*\x64\fxc.exe') |
        Sort-Object { [version]$_.Directory.Parent.Name } -Descending |
        Select-Object -First 1
    if (-not $fxc) { throw 'Install the Windows SDK or set GPUI_FXC_PATH to fxc.exe.' }
    $env:GPUI_FXC_PATH = $fxc.FullName
}
Push-Location $PSScriptRoot
try {
    if ($Test) {
        cargo test --release --locked
        if ($LASTEXITCODE) { throw 'Tests failed.' }
    }
    if ($Benchmark) {
        cargo build --release --locked --example throughput
        if ($LASTEXITCODE) { throw 'Benchmark build failed.' }
    }
    cargo build --release --locked --bin FileRenamer
    if ($LASTEXITCODE) { throw 'GPUI build failed.' }
    Get-Item 'target\release\FileRenamer.exe'
} finally {
    Pop-Location
}