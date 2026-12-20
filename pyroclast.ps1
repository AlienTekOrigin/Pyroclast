# Start or stop the Pyroclast server (NemoChonk Nano 95B: text, pictures, tools).
#   start    http://127.0.0.1:8083/v1 (also 8082, where opencode's engine-switch plugin looks whether NemoChonk is running)
#   stop     stop whatever engine is running
#   status   print what is running
# Only one engine fits in VRAM and RAM, so a running one is stopped first (engines\nemochonk.ps1 does that for all of them).
param([ValidateSet('start', 'stop', 'status')][string]$Do = 'start')
$ErrorActionPreference = 'Continue'
$AI   = Split-Path -Parent $PSScriptRoot
$EXE  = "$PSScriptRoot\target\release\pyroclast.exe"
$LOGS = "$PSScriptRoot\logs"
# [nemochonk]: the name opencode's avalon-speed plugin knows; it shows these lines as pop-ups (starting, ready, failed)
function Say($m) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') [nemochonk] $m"; $line; Add-Content -Path "$AI\engines\engines.log" -Value $line -Encoding utf8 }
function Health { try { $h = Invoke-RestMethod 'http://127.0.0.1:8083/health' -TimeoutSec 3; if ($h.engine -eq 'pyroclast') { return $h } } catch { }; return $null }

# The ports are free at once, but Windows needs a moment to take back ~70 GB of RAM: wait for that too.
function StopAll {
  & powershell -NoProfile -ExecutionPolicy Bypass -File "$AI\engines\nemochonk.ps1" -Engine stop
  for ($i = 0; $i -lt 60; $i++) { if (-not (Get-Process pyroclast -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $EXE })) { return }; Start-Sleep -Milliseconds 500 }
  Say 'the old Pyroclast process has not ended after 30 s'
}

$h = Health
if ($Do -eq 'status') { if ($h) { "running: pyroclast ($($h.status))" } else { & "$AI\engines\nemochonk.ps1" -Engine status }; exit 0 }
if ($Do -eq 'stop') { StopAll; exit 0 }
if ($h) { Say "already running ($($h.status))"; exit 0 }
if (-not (Test-Path -LiteralPath $EXE)) { Say "not built: $EXE (run cargo build --release in $PSScriptRoot)"; exit 1 }

StopAll
$null = New-Item -ItemType Directory -Force $LOGS
foreach ($f in 'server', 'engine') { if (Test-Path -LiteralPath "$LOGS\$f.log") { Move-Item -LiteralPath "$LOGS\$f.log" -Destination "$LOGS\$f.prev.log" -Force } }
Say 'starting Pyroclast (NemoChonk Nano 95B MXFP4_MOE) on http://127.0.0.1:8083/v1'
$p = Start-Process -FilePath $EXE -ArgumentList 'serve' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
     -RedirectStandardOutput "$LOGS\server.log" -RedirectStandardError "$LOGS\engine.log"
$null = $p.Handle
for ($i = 0; $i -lt 300; $i++) {
  Start-Sleep 1
  if ($p.HasExited) { Say "exited during start (code $($p.ExitCode)); see Pyroclast\logs\engine.log"; Get-Content "$LOGS\engine.log" -Tail 8; exit 1 }
  $h = Health
  if ($h -and $h.status -eq 'ok') { Say "ready after $($i + 1) s (Pyroclast, context $($h.max_ctx), $($h.vram_experts) of $($h.total_experts) experts in VRAM)"; exit 0 }
}
Say 'not ready after 5 min'; exit 1
