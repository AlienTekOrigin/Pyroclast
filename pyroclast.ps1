# Start or stop the Pyroclast server (text, pictures, tools).
#   -Model   nemochonk (NemoChonk Nano 95B), qwen4 (Qwen4 35B-A3B, 8-bit), qwen4-4bit, qwen4-3bit, qwen4-unbound (Qwen4 35B-A3B Unbound v2.0), muse (Muse Glimmer 1.5 30B Unbound), muse-int4 (the official INT4 file), muse-3bit (GSQ-RCO IQ3_XXS), flash-next (Qwen3.8-Flash-Next), deepseek (DeepSeek V4.1 Flash, 2-bit), gemma-31b-qat, gemma-31b, gemma-26b-qat, gemma-26b gemma-26b-8bit (Gemma 4) or hy4 (Hy4.1 Flash, 2-bit)
#   start    http://127.0.0.1:8083/v1 (also 8082, where opencode's engine-switch plugin looks what is running)
#   stop     stop whatever engine is running
#   status   print what is running
#   restart  like start, but also when the model runs already: this applies new settings
# settings.json holds the settings chosen on the page, for each model; they are passed on as options here.
# Only one engine fits in VRAM and RAM, so a running one is stopped first (engines\nemochonk.ps1 does that for all of them).
param([ValidateSet('start', 'stop', 'status', 'restart')][string]$Do = 'start', [ValidateSet('nemochonk', 'qwen4', 'qwen4-4bit', 'qwen4-3bit', 'qwen4-unbound', 'muse', 'muse-int4', 'muse-3bit', 'flash-next', 'deepseek', 'gemma-31b-qat', 'gemma-31b', 'gemma-26b-qat', 'gemma-26b', 'gemma-26b-8bit', 'hy4')][string]$Model = 'nemochonk')
$ErrorActionPreference = 'Continue'
$AI   = Split-Path -Parent $PSScriptRoot
$EXE  = "$PSScriptRoot\target\release\pyroclast.exe"
$LOGS = "$PSScriptRoot\logs"
$SAYS = if (Test-Path -LiteralPath "$AI\engines") { "$AI\engines\engines.log" } else { $null = New-Item -ItemType Directory -Force $LOGS; "$LOGS\start.log" }
$LABEL = @{ 'nemochonk' = 'NemoChonk Nano 95B MXFP4_MOE'; 'qwen4' = 'Qwen4 35B-A3B UD-Q8_K_XL'; 'qwen4-4bit' = 'Qwen4 35B-A3B UD-Q4_K_XL'; 'qwen4-3bit' = 'Qwen4 35B-A3B UD-Q3_K_XL'; 'qwen4-unbound' = 'Qwen4 35B-A3B Unbound v2.0 Q4_K_M-Paired'; 'muse' = 'Muse Glimmer 1.5 30B Q4_K_M'; 'muse-int4' = 'Muse Glimmer 1.5 30B INT4'; 'muse-3bit' = 'Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS'; 'flash-next' = 'Qwen3.8-Flash-Next UD-Q4_K_XL'; 'deepseek' = 'DeepSeek V4.1 Flash 1214 GSQ-RCO IQ2_XXS'; 'gemma-31b-qat' = 'Gemma 4 31B QAT UD-Q4_K_XL'; 'gemma-31b' = 'Gemma 4 31B Q4_K_S'; 'gemma-26b-qat' = 'Gemma 4 26B-A4B QAT UD-Q4_K_XL'; 'gemma-26b' = 'Gemma 4 26B-A4B UD-Q4_K_M'; 'gemma-26b-8bit' = 'Gemma 4 26B-A4B UD-Q8_K_XL'; 'hy4' = 'Hy4.1 Flash IQ2_M' }[$Model]
$FILE = @{ 'nemochonk' = 'NemoChonk'; 'qwen4' = 'Qwen4-35B-A3B-UD-Q8_K_XL'; 'qwen4-4bit' = 'Qwen4-35B-A3B-UD-Q4_K_XL'; 'qwen4-3bit' = 'Qwen4-35B-A3B-UD-Q3_K_XL'; 'qwen4-unbound' = 'Qwen4-35B-A3B-Unbound'; 'muse' = 'Muse-Glimmer-1.5-30B-Unbound'; 'muse-int4' = 'Muse-Glimmer-1.5-30B-INT4'; 'muse-3bit' = 'Muse-Glimmer-1.5-30B-GSQ-RCO'; 'flash-next' = 'Qwen3.8-Flash-Next'; 'deepseek' = 'DeepSeek-V4.1-Flash'; 'gemma-31b-qat' = 'gemma-4-31B-it-qat-UD-Q4_K_XL'; 'gemma-31b' = 'gemma-4-31B-it-Q4_K_S'; 'gemma-26b-qat' = 'gemma-4-26B-A4B-it-qat-UD-Q4_K_XL'; 'gemma-26b' = 'gemma-4-26B-A4B-it-UD-Q4_K_M'; 'gemma-26b-8bit' = 'gemma-4-26B-A4B-it-UD-Q8_K_XL'; 'hy4' = 'Hy4.1-flash' }[$Model]  # part of the running model's name
# [nemochonk], [qwen4], [qwen4-4bit], [qwen4-3bit], [qwen4-unbound], [muse], [muse-int4], [muse-3bit], [flash-next], [deepseek], [hy4]: the names opencode's avalon-speed plugin knows; it shows these lines as pop-ups (starting, ready, failed)
function Say($m) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') [$Model] $m"; $line; Add-Content -Path $SAYS -Value $line -Encoding utf8 }

# The options from settings.json for this model. Only known names and plain values get through.
function Chosen {
  $file = "$PSScriptRoot\settings.json"; $known = 'ctx', 'kv-spill', 'kv-window', 'kv', 'reserve', 'keep-free', 'card', 'ram', 'table', 'ssd', 'learn', 'park', 'eyes', 'draft', 'guess', 'swaps', 'belt', 'chunk', 'prefill-cpu-cost', 'threads', 'slots', 'turns', 'keep-chats', 'lan', 'lan-bind', 'lan-port', 'picture-tokens', 'temp', 'top-p', 'hosts'
  if (-not (Test-Path -LiteralPath $file)) { return '' }
  try { $mine = (Get-Content -LiteralPath $file -Raw -Encoding UTF8 | ConvertFrom-Json).$Model } catch { $null = Say 'settings.json cannot be read and is ignored'; return '' }
  if (-not $mine) { return '' }
  $out = ''
  foreach ($o in $mine.PSObject.Properties) {
    if ($o.Name -eq 'kv-window' -and -not $mine.'kv-spill') { continue }  # says nothing without old chat parts in RAM
    $plain = if ($o.Name -eq 'hosts') { '^\w[\w.-]*(,\w[\w.-]*)*$' } else { '^[\w.]+$' }
    if ($known -contains $o.Name -and "$($o.Value)" -match $plain) { $out += " --$($o.Name) $($o.Value)" }
  }
  return $out
}
# While the model loads, /health answers with code 503, which Invoke-RestMethod treats as an error: the answer is in ErrorDetails then.
function Health {
  $h = $null
  try { $h = Invoke-RestMethod 'http://127.0.0.1:8083/health' -TimeoutSec 3 } catch { $b = $_.ErrorDetails.Message; if ($b) { try { $h = ConvertFrom-Json $b } catch { } } }
  if ($h.engine -eq 'pyroclast') { return $h }
  return $null
}

# Our running engines. The page (pyroclast ui) is the same program, but it is not one.
function Engines { Get-CimInstance Win32_Process -Filter "Name='pyroclast.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.ExecutablePath -eq $EXE -and $_.CommandLine -notmatch '^("[^"]*"|\S+)\s+ui(\s|$)' } }
# The ports are free at once, but Windows needs a moment to take back ~70 GB of RAM: wait for that too.
function StopAll {
  if (Test-Path -LiteralPath "$AI\engines\nemochonk.ps1") { & powershell -NoProfile -ExecutionPolicy Bypass -File "$AI\engines\nemochonk.ps1" -Engine stop }
  else { Engines | ForEach-Object { Stop-Process -Id $_.ProcessId -Force } }
  for ($i = 0; $i -lt 60; $i++) { if (-not (Engines)) { return }; Start-Sleep -Milliseconds 500 }
  Say 'the old Pyroclast process has not ended after 30 s'
}

# The page in the browser: opened once, however often this is called. A served
# UI is already in the server process; otherwise use the standalone page.
function OpenPage([bool]$Served = $false) {
  if ($env:PYROCLAST_PAGE -eq '0') { return }
  $served = Engines | Where-Object { $_.CommandLine -match '(^|\s)--ui(\s|$)' } | Select-Object -First 1
  try {
    if ($Served -or $null -ne $served) { Start-Process -FilePath 'http://127.0.0.1:8083' -ErrorAction Stop }
    else { Start-Process -FilePath $EXE -ArgumentList 'ui --aside on' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -ErrorAction Stop }
  }
  catch { Say "the page could not be opened: $_" }
}

$h = Health
if ($Do -eq 'status') { if ($h) { "running: pyroclast ($($h.status)) $($h.model)" } elseif (Test-Path -LiteralPath "$AI\engines\nemochonk.ps1") { & "$AI\engines\nemochonk.ps1" -Engine status } else { 'nothing is running' }; exit 0 }
if ($Do -eq 'stop') { StopAll; exit 0 }
if ($Do -eq 'start' -and $h -and $h.model -like "*$FILE*") { OpenPage; Say "already running ($($h.status))"; exit 0 }
if (-not (Test-Path -LiteralPath $EXE)) { Say "not built: $EXE (run cargo build --release in $PSScriptRoot)"; exit 1 }

StopAll
$null = New-Item -ItemType Directory -Force $LOGS
foreach ($f in 'server', 'engine') { if (Test-Path -LiteralPath "$LOGS\$f.log") { Move-Item -LiteralPath "$LOGS\$f.log" -Destination "$LOGS\$f.prev.log" -Force } }
$opts = Chosen
Say "starting Pyroclast ($LABEL) on http://127.0.0.1:8083/v1$(if ($opts) { ", settings:$opts" })"
# serve --ui reads the Setup page's saved key itself when the environment does
# not supply one. Keep the actual value for the launcher's process note only.
$activeKey = $env:PYROCLAST_API_KEY
if ($null -eq $activeKey) {
  try {
    $ui = Get-Content -LiteralPath "$PSScriptRoot\ui.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($ui.api_key) { $activeKey = [string]$ui.api_key }
  } catch { }
}
if ($null -eq $activeKey) { $activeKey = '' }
$p = Start-Process -FilePath $EXE -ArgumentList "serve --ui --model $Model$opts" -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
     -RedirectStandardOutput "$LOGS\server.log" -RedirectStandardError "$LOGS\engine.log"
# The front end owns a child engine. Record that child, not the front-end PID,
# so an already-open page can adopt the key of the process actually listening.
$engine = $null
for ($i = 0; $i -lt 50; $i++) {
  $engine = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -eq 'pyroclast.exe' } | Select-Object -First 1
  if ($null -ne $engine) { break }
  Start-Sleep -Milliseconds 100
}
$notePid = if ($null -ne $engine) { $engine.ProcessId } else { $p.Id }
$note = @{ pid = $notePid; api_key = $activeKey }
try {
  # Process.StartTime is the same creation time GetProcessTimes returns.
  $utc = (Get-Process -Id $notePid -ErrorAction Stop).StartTime.ToUniversalTime()
  $ticks = [System.Numerics.BigInteger]$utc.Ticks + [System.Numerics.BigInteger]116444736000000000
  $note["process_started"] = "windows:$ticks"
} catch { }
$note = $note | ConvertTo-Json -Compress
[System.IO.File]::WriteAllText("$LOGS\start.json", $note)
$null = $p.Handle
OpenPage -Served $true
for ($i = 0; $i -lt 300; $i++) {
  Start-Sleep 1
  if ($p.HasExited) { Say "exited during start (code $($p.ExitCode)); see Pyroclast\logs\engine.log"; Get-Content "$LOGS\engine.log" -Tail 8; exit 1 }
  $h = Health
  if ($h -and $h.status -eq 'ok') { Say "ready after $($i + 1) s (Pyroclast, context $($h.max_ctx)$(if ($h.total_experts) { ", $($h.vram_experts) of $($h.total_experts) experts in VRAM" }))"; exit 0 }
}
Say 'not ready after 5 min'; exit 1
