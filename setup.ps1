#requires -Version 7.0
param([string]$Game = 'C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2')
$ErrorActionPreference = 'Stop'
$version = Get-Content -LiteralPath (Join-Path $Game 'release_info.json') -Raw | ConvertFrom-Json
if ($version.version -ne 'v0.115.0' -or $version.commit -ne '5b7e59a8') { throw 'Expected v0.115.0 (5b7e59a8).' }
$sha = (Get-FileHash -LiteralPath (Join-Path $Game 'data_sts2_windows_x86_64\sts2.dll')).Hash
if ($sha -ne '395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0') { throw 'Unsupported game DLL.' }
$managed = Join-Path $env:APPDATA 'uv\python'
$py311 = if (Test-Path -LiteralPath "$managed\cpython-3.11-windows-x86_64-none\python.exe") {
    "$managed\cpython-3.11-windows-x86_64-none\python.exe"
} else {
    uv python find 3.11
}
if (-not $py311) { throw 'Install Python 3.11 with uv python install 3.11 first.' }
. "$PSScriptRoot\tools\env.ps1"
try {
New-Item -Force -ItemType Directory -Path $Cache,$env:APPDATA,$env:LOCALAPPDATA | Out-Null
$rev = '192d5c650e8156481db515c67fc5fa182e6c7a13'
if (-not (Test-Path -LiteralPath $Spire)) {
    git init --quiet $Spire
    Assert-TaerExit 'Git init'
    git -C $Spire fetch --depth=1 https://github.com/YuuLuo/spirenet.git $rev
    Assert-TaerExit 'SpireNet download'
    git -C $Spire checkout --detach FETCH_HEAD
    Assert-TaerExit 'SpireNet checkout'
}
if ((git -C $Spire rev-parse HEAD) -ne $rev) { throw 'Unexpected SpireNet revision. Use an empty TAER_HOME.' }
if (-not (Test-Path -LiteralPath $Python)) {
    uv venv --python $py311 "$Cache\venv"
    Assert-TaerExit 'venv'
}
uv pip install --python $Python "torch==2.10.0+cu128" "numpy==2.2.6" --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
Assert-TaerExit 'CUDA dependencies'
$ck = Join-Path $Cache 'DEFECT-S48-v31332-ema.pt'
if (-not (Test-Path -LiteralPath $ck)) {
    curl.exe -fLsS --retry 3 --output "$ck.part" 'https://github.com/YuuLuo/spirenet/releases/download/v2.1/DEFECT-S48-v31332-ema.pt'
    Assert-TaerExit 'Checkpoint download'
    if ((Get-FileHash -LiteralPath "$ck.part").Hash -ne '2d01ed05a3e529097b34e0dc906e9ce9b97beb3f5f1f783fbfcf468b24be774f') { throw 'Checkpoint hash mismatch' }
    Move-Item -LiteralPath "$ck.part" -Destination $ck
}
& $Python "$Root\tools\adapt.py" $Spire
Assert-TaerExit 'Host compatibility changes'
if (-not (Test-Path -LiteralPath "$Spire\host\game\sts2.dll")) {
    & $Python "$Spire\host\tools\prepare_game_dir.py" $Game
    Assert-TaerExit 'Private game runtime'
}
& "$Spire\host\make-publicized.ps1"
Assert-TaerExit 'Reference assembly'
dotnet build "$Spire\host\SpireHost\SpireHost.csproj" -c Release -m:1 -nodeReuse:false -p:UseSharedCompilation=false -p:NuGetAudit=false
Assert-TaerExit 'Host build'
$export = Join-Path $Spire 'host\out\vocab-export'
if (-not (Test-Path -LiteralPath "$export\catalog.json")) {
    & $HostExe --export-vocab $export --merge "$Spire\host\vocab\vocab.json"
    Assert-TaerExit 'Export local metadata'
}
Copy-Item -LiteralPath "$export\catalog.json","$export\vocab.json" -Destination (Join-Path (Split-Path $HostExe) 'vocab')
& $Python "$Spire\py\native\build.py" _native
Assert-TaerExit 'Native tokenizer'
& $Python "$Root\tools\migrate.py"
Assert-TaerExit 'Vocabulary migration'
cargo build --release --locked --manifest-path "$Root\Cargo.toml"
Assert-TaerExit 'Rust shadow library'
& $HostExe obs --selftest --quick --cases protocol,leak,keys
Assert-TaerExit 'Public observation tests'
& $HostExe --determinism --runs 2 --characters DEFECT --ascensions 1,10
Assert-TaerExit 'Game replay check'
} finally {
    Restore-TaerEnvironment
}
