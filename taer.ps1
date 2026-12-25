#requires -Version 7.0
param([string]$Command = 'help')
. "$PSScriptRoot\tools\env.ps1"
try {
if ($Command -eq 'help') {
    Write-Output @'
  .\taer.ps1 play hybrid smoke --seeds 1 --name first --model models/risk-v1.taer
  .\taer.ps1 play collect train --seeds 8 --levels 10 --name data
  .\taer.ps1 fit data --out candidate.pt
  .\taer.ps1 play base dev --seeds 5 --name original
  .\taer.ps1 play hybrid dev --seeds 5 --name candidate --model candidate.pt
  .\taer.ps1 report original candidate --json results/dev.json
  .\taer.ps1 export --model candidate.pt --folder data --out models/candidate.taer
  .\taer.ps1 test
'@
    return
}
if (-not (Test-Path -LiteralPath $Python)) { throw 'Run setup.ps1 first.' }
if ($Command -notin 'play','fit','report','test','export') { throw 'Unknown command. Use taer.ps1 help.' }
if ($Command -eq 'test') {
    cargo test --locked --offline --manifest-path "$Root\Cargo.toml"
    Assert-TaerExit 'Rust tests'
}
& $Python (Join-Path $Root "tools\$Command.py") @args
Assert-TaerExit $Command
} finally {
    Restore-TaerEnvironment
}
