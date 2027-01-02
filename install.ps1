# Installs Pyroclast for this user, or brings it up to date:
#
#   irm https://raw.githubusercontent.com/AlienTekOrigin/Pyroclast/main/install.ps1 | iex
#
# It loads the ready-made program from the newest release on GitHub, compares its checksum, puts it into %LOCALAPPDATA%\Pyroclast, adds an
# entry to the Start menu and opens the page. No administrator rights, no ROCm and no Rust are needed, only AMD's graphics driver. Models,
# chats and settings in that folder stay. To remove Pyroclast, delete the folder and the entry.
#
# PYROCLAST_HOME: another folder. PYROCLAST_VERSION: a certain version, such as v0.7.7. PYROCLAST_FEED: another address, or a folder, with
# the files of a release. PYROCLAST_START=0: does not open the page.
& {
  $ErrorActionPreference = 'Stop'
  $ProgressPreference = 'SilentlyContinue'  # the bar makes downloads many times slower in Windows PowerShell
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
  $name = 'pyroclast-windows-x64.zip'
  $target = if ($env:PYROCLAST_HOME) { $env:PYROCLAST_HOME } else { Join-Path $env:LOCALAPPDATA 'Pyroclast' }
  $releases = 'https://github.com/AlienTekOrigin/Pyroclast/releases'
  $feed = if ($env:PYROCLAST_FEED) { $env:PYROCLAST_FEED.TrimEnd('/', '\') } elseif ($env:PYROCLAST_VERSION) { "$releases/download/$($env:PYROCLAST_VERSION)" } else { "$releases/latest/download" }
  function Get-Part($file, $to) { if (Test-Path -LiteralPath $feed -PathType Container) { Copy-Item -LiteralPath (Join-Path $feed $file) $to } else { Invoke-WebRequest "$feed/$file" -OutFile $to -UseBasicParsing } }

  if (-not [Environment]::Is64BitOperatingSystem) { throw 'Pyroclast needs 64-bit Windows.' }
  $exe = Join-Path $target 'pyroclast.exe'
  if (Get-Process pyroclast -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }) { throw 'Pyroclast is running. Close its window first, then run this again.' }

  $work = Join-Path ([IO.Path]::GetTempPath()) ('pyroclast-' + [Guid]::NewGuid().ToString('N'))
  New-Item -ItemType Directory $work | Out-Null
  try {
    Write-Host 'Loading Pyroclast (about 320 MB) ...'
    Get-Part $name "$work\$name"
    Get-Part 'SHA256SUMS.txt' "$work\SHA256SUMS.txt"
    $line = Get-Content "$work\SHA256SUMS.txt" | Where-Object { $_ -match ('^[0-9a-f]{64}\s+\*?' + [Regex]::Escape($name) + '$') } | Select-Object -First 1
    if (-not $line) { throw 'The list of checksums does not name this file. Nothing was installed.' }
    if ((Get-FileHash "$work\$name" -Algorithm SHA256).Hash -ne $line.Substring(0, 64)) { throw 'The download is damaged: its checksum is wrong. Nothing was installed.' }
    Expand-Archive "$work\$name" "$work\new"
    New-Item -ItemType Directory -Force $target | Out-Null
    Copy-Item "$work\new\*" $target -Recurse -Force
  }
  finally { Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue }

  if (-not $env:PYROCLAST_HOME) {
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath('Programs')) 'Pyroclast.lnk'))
    $link.TargetPath = $exe; $link.Arguments = 'ui'; $link.WorkingDirectory = $target; $link.Save()
  }
  Write-Host "$(& $exe --version) is installed in $target"
  if (-not (Test-Path "$env:SystemRoot\System32\amdhip64_7.dll")) { Write-Host 'AMD''s graphics driver on this PC is too old or missing: amdhip64_7.dll was not found. Install the newest one from https://www.amd.com/support' -ForegroundColor Yellow }
  if ($env:PYROCLAST_START -ne '0') { Write-Host 'Opening the page ... From now on you find Pyroclast in the Start menu.'; Start-Process $exe 'ui' -WorkingDirectory $target }
}
