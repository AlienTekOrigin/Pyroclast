# Runs pyroclast with a time limit and prints both outputs (for tests: a hung engine is stopped, nothing else is touched).
param([string]$Line, [int]$Seconds = 240)
$root = Split-Path -Parent $PSScriptRoot
$o = [IO.Path]::GetTempFileName(); $e = [IO.Path]::GetTempFileName()
$p = Start-Process -FilePath "$root\target\release\pyroclast.exe" -ArgumentList $Line -WorkingDirectory $root -PassThru -NoNewWindow -RedirectStandardOutput $o -RedirectStandardError $e
$null = $p.Handle
if (-not $p.WaitForExit($Seconds * 1000)) { "TIMED OUT after $Seconds s: stopped"; Stop-Process -Id $p.Id -Force; $p.WaitForExit() }
Get-Content $e -Encoding UTF8; '---'; Get-Content $o -Encoding UTF8; "exit code $($p.ExitCode)"
Remove-Item $o, $e -ErrorAction SilentlyContinue