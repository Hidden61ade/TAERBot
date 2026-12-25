$ErrorActionPreference = 'Stop'
$TaerOriginalEnv = @{}
foreach ($key in @('TAER_HOME','PYTHONPATH','PYTHONUTF8','SPIREHOST_GAME_DIR','SPIRE_REAL_HOST_CONFIG',
    'DOTNET_CLI_TELEMETRY_OPTOUT','DOTNET_GENERATE_ASPNET_CERTIFICATE','DOTNET_CLI_HOME','NUGET_PACKAGES',
    'UV_CACHE_DIR','UV_HTTP_TIMEOUT','CUDA_CACHE_PATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS',
    'APPDATA','LOCALAPPDATA')) {
    $TaerOriginalEnv[$key] = [Environment]::GetEnvironmentVariable($key)
}
function Restore-TaerEnvironment {
    foreach ($key in $TaerOriginalEnv.Keys) {
        [Environment]::SetEnvironmentVariable($key,$TaerOriginalEnv[$key])
    }
}
$Root = Split-Path -Parent $PSScriptRoot
if (-not $env:TAER_HOME) {
    $location = Join-Path $Root '.taer-home'
    if (Test-Path -LiteralPath $location) {
        $env:TAER_HOME = (Get-Content -LiteralPath $location -Raw).Trim()
    } else {
        $env:TAER_HOME = Join-Path $env:USERPROFILE '.taerbot'
    }
}
$Cache = [IO.Path]::GetFullPath($env:TAER_HOME)
$env:TAER_HOME = $Cache
$Spire = Join-Path $Cache 'spire'
$Python = Join-Path $Cache 'venv\Scripts\python.exe'
$HostExe = Join-Path $Spire 'host\out\bin\SpireHost\release\SpireHost.exe'
$env:PYTHONPATH = Join-Path $Spire 'py'
$env:PYTHONUTF8 = '1'
$env:SPIREHOST_GAME_DIR = Join-Path $Spire 'host\game'
$env:SPIRE_REAL_HOST_CONFIG = Join-Path $Spire 'py\configs\real_host.toml'
$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
$env:DOTNET_GENERATE_ASPNET_CERTIFICATE = 'false'
$env:DOTNET_CLI_HOME = Join-Path $Cache 'dotnet'
$env:NUGET_PACKAGES = Join-Path $Cache 'nuget'
$env:UV_CACHE_DIR = Join-Path $Cache 'uv'
$env:UV_HTTP_TIMEOUT = '300'
$env:CUDA_CACHE_PATH = Join-Path $Cache 'cuda'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
# Keep game profile writes inside the private cache, including during self-tests.
$env:APPDATA = Join-Path $Cache 'profile'
$env:LOCALAPPDATA = Join-Path $Cache 'local'
function Assert-TaerExit([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "$Step failed with exit code $LASTEXITCODE" }
}
