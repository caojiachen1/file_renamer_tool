param([switch]$Unsigned)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$kits = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots').KitsRoot10
$sdk = Get-ChildItem (Join-Path $kits 'bin\*\x64\makeappx.exe') |
    Sort-Object { [version]$_.Directory.Parent.Name } -Descending |
    Select-Object -First 1
if (-not $sdk) { throw 'Install the Windows SDK including MakeAppx.exe.' }
$cert = Join-Path $root 'devcert.pfx'
if (-not $Unsigned -and -not (Test-Path -LiteralPath $cert -PathType Leaf)) {
    throw 'Provide devcert.pfx matching the manifest publisher or use -Unsigned.'
}

& (Join-Path $root 'gui\build.ps1')
& cargo build --release --locked --manifest-path (Join-Path $root 'rust\Cargo.toml')
if ($LASTEXITCODE) { throw 'Rust CLI build failed.' }

$out = Join-Path $root 'build\GPUI'
New-Item -ItemType Directory -Path $out -Force | Out-Null
$stage = Join-Path $out ([guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
try {
    Copy-Item -LiteralPath (Join-Path $root 'gui\target\release\FileRenamer.exe') -Destination $stage
    Copy-Item -LiteralPath (Join-Path $root 'rust\target\release\file_renamer.exe') -Destination $stage
    Copy-Item -LiteralPath (Join-Path $root 'appxmanifest.xml') -Destination $stage
    $icons = New-Item -ItemType Directory -Path (Join-Path $stage 'icons')
    Get-ChildItem -LiteralPath (Join-Path $root 'icons') -Filter '*.png' -File |
        Copy-Item -Destination $icons.FullName
    Copy-Item -LiteralPath (Join-Path $root 'assets\FileRenamer.ico') -Destination (Join-Path $stage 'icons\icon.ico')
    # Resolve the manifest's unqualified logo names to the scale-specific PNGs.
    $makepri = Join-Path $sdk.DirectoryName 'makepri.exe'
    $config = Join-Path $stage 'priconfig.xml'
    & $makepri createconfig /cf $config /dq en-US /o
    if ($LASTEXITCODE) { throw 'Resource configuration failed.' }
    & $makepri new /pr $stage /cf $config /mn (Join-Path $stage 'appxmanifest.xml') /of (Join-Path $stage 'resources.pri') /o
    if ($LASTEXITCODE) { throw 'Resource indexing failed.' }
    Remove-Item -LiteralPath $config
    $name = if ($Unsigned) { 'FileRenamer-x64-unsigned.msix' } else { 'FileRenamer-x64.msix' }
    $package = Join-Path $out $name
    & $sdk.FullName pack /d $stage /p $package /o
    if ($LASTEXITCODE) { throw 'MSIX packaging failed.' }
    if (-not $Unsigned) {
        & (Join-Path $sdk.DirectoryName 'signtool.exe') sign /fd SHA256 /f $cert $package
        if ($LASTEXITCODE) { throw 'MSIX signing failed.' }
    }
    Get-Item -LiteralPath $package
} finally {
    if ((Split-Path -Parent (Resolve-Path -LiteralPath $stage).Path) -eq $out) {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}
