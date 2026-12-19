[CmdletBinding()]
param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSCommandPath
$emulatorExe = Join-Path $root 'mgba\mGBA.exe'
$bridgeFile = Join-Path $root 'mgba\scripts\angie_bridge.lua'
$qtIni = Join-Path $root 'mgba\qt.ini'
$angieExe = Join-Path $root '.venv\Scripts\angie.exe'
$monitorUrl = 'http://127.0.0.1:8766'
$emulator = $null
$angie = $null

function Test-Bridge {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $pending = $client.BeginConnect('127.0.0.1', 8765, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne(500)) { return $false }
        $client.EndConnect($pending)
        $stream = $client.GetStream()
        $stream.ReadTimeout = 1000
        $bytes = [System.Text.Encoding]::ASCII.GetBytes("PING`n")
        $stream.Write($bytes, 0, $bytes.Length)
        $buffer = New-Object byte[] 64
        $count = $stream.Read($buffer, 0, $buffer.Length)
        return [System.Text.Encoding]::ASCII.GetString($buffer, 0, $count).StartsWith('OK PONG')
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Test-Monitor {
    try {
        $response = Invoke-RestMethod -Uri "$monitorUrl/api/status" -TimeoutSec 2
        return $response.controls_available -eq $true
    } catch {
        return $false
    }
}

function Wait-Until([scriptblock]$condition, [int]$seconds) {
    $deadline = [DateTime]::UtcNow.AddSeconds($seconds)
    do {
        if (& $condition) { return $true }
        Start-Sleep -Milliseconds 250
    } while ([DateTime]::UtcNow -lt $deadline)
    return $false
}

function Assert-ForegroundEmulator([int]$targetProcessId) {
    $window = [AngieWindow]::GetForegroundWindow()
    [uint32]$foregroundPid = 0
    [void][AngieWindow]::GetWindowThreadProcessId($window, [ref]$foregroundPid)
    if ($foregroundPid -ne $targetProcessId) {
        throw 'mGBA lost focus while loading the bridge. No further keys were sent.'
    }
}

function Get-ForegroundTitle {
    $window = [AngieWindow]::GetForegroundWindow()
    $title = New-Object System.Text.StringBuilder 256
    [void][AngieWindow]::GetWindowText($window, $title, $title.Capacity)
    return $title.ToString()
}

function Assert-ForegroundTitle([string]$pattern, [string]$stage) {
    $title = Get-ForegroundTitle
    if ($title -notmatch $pattern) {
        throw "Expected $stage, but foreground mGBA window was '$title'; bridge loading stopped."
    }
}

function Get-ScriptingPrompt {
    $window = [AngieWindow]::GetForegroundWindow()
    $rootElement = [System.Windows.Automation.AutomationElement]::FromHandle($window)
    if (-not $rootElement) { throw 'Could not inspect the mGBA Scripting window.' }
    $condition = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Edit)
    $edits = $rootElement.FindAll([System.Windows.Automation.TreeScope]::Descendants, $condition)
    $writable = @()
    foreach ($edit in $edits) {
        $rawPattern = $null
        if ($edit.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$rawPattern)) {
            $value = [System.Windows.Automation.ValuePattern]$rawPattern
            if (-not $value.Current.IsReadOnly -and $edit.Current.IsEnabled) {
                $writable += [pscustomobject]@{ Element = $edit; Value = $value }
            }
        }
    }
    if ($writable.Count -ne 1) {
        throw "Could not identify the Lua command field in Scripting (found $($writable.Count) writable fields among $($edits.Count) edits)."
    }
    return $writable[0]
}

function Send-EmulatorKeys([int]$targetProcessId, [string]$keys) {
    Assert-ForegroundEmulator $targetProcessId
    [System.Windows.Forms.SendKeys]::SendWait($keys)
    Start-Sleep -Milliseconds 300
}

function Test-ScriptingShortcut {
    if (-not (Test-Path -LiteralPath $qtIni -PathType Leaf)) { return $false }
    $section = ''
    foreach ($line in Get-Content -LiteralPath $qtIni) {
        if ($line -match '^\s*\[([^]]+)\]\s*$') { $section = $Matches[1]; continue }
        if ($section -eq 'shortcutKey' -and $line -match '^\s*scripting\s*=\s*Ctrl\+Shift\+F12\s*$') {
            return $true
        }
    }
    return $false
}

try {
    foreach ($path in @($emulatorExe, $bridgeFile, $angieExe)) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Required file is missing: $path"
        }
    }
    if (-not (Test-ScriptingShortcut)) {
        throw 'mGBA scripting shortcut is missing. Set scripting=Ctrl+Shift+F12 under [shortcutKey] in mgba\qt.ini.'
    }
    $roms = @(Get-ChildItem -LiteralPath (Join-Path $root 'roms') -File -Filter '*.gba')
    if ($roms.Count -ne 1) {
        throw "Expected exactly one .gba file in $root\roms; found $($roms.Count)."
    }
    if (Get-Process -Name 'mGBA' -ErrorAction SilentlyContinue) {
        throw 'mGBA is already running. Close it before using the one-click launcher.'
    }
    if (Test-Bridge) { throw 'The Angie bridge is already active on port 8765.' }
    if (Test-Monitor) { throw 'Angie is already running on port 8766.' }
    if ($CheckOnly) {
        & (Join-Path $root '.venv\Scripts\python.exe') (Join-Path $root 'tools\backend_check.py')
        if ($LASTEXITCODE -ne 0) { throw 'Backend configuration or memory preflight failed.' }
        Write-Host 'Launcher prerequisites are present; no processes were started.'
        exit 0
    }

    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName Microsoft.VisualBasic
    Add-Type -AssemblyName UIAutomationClient
    Add-Type -AssemblyName UIAutomationTypes
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class AngieWindow {
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr window, out uint processId);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr window, System.Text.StringBuilder text, int maxCount);
}
'@

    [IO.Directory]::CreateDirectory((Join-Path $root 'agent\data\captures')) | Out-Null
    Write-Host 'Starting mGBA and loading the Angie bridge...'
    $emulator = Start-Process -FilePath $emulatorExe -ArgumentList ('"' + $roms[0].FullName + '"') -WorkingDirectory $root -PassThru
    if (-not (Wait-Until { $emulator.Refresh(); $emulator.MainWindowHandle -ne 0 } 20)) {
        throw 'mGBA did not open a main window.'
    }
    Start-Sleep -Seconds 2
    [Microsoft.VisualBasic.Interaction]::AppActivate($emulator.Id)
    Start-Sleep -Milliseconds 300
    Send-EmulatorKeys $emulator.Id '^+{F12}'
    if (-not (Wait-Until { (Get-ForegroundTitle) -match '^Scripting(?:\s|$)' } 8)) {
        Assert-ForegroundTitle '^Scripting(?:\s|$)' 'the Scripting window'
    }
    $prompt = Get-ScriptingPrompt
    $luaPath = $bridgeFile.Replace('\', '/').Replace("'", "\'")
    $luaRoot = $root.Replace('\', '/').Replace("'", "\'")
    $luaCommand = "ANGIE_ROOT='$luaRoot'; dofile('$luaPath')"
    $prompt.Element.SetFocus()
    Assert-ForegroundEmulator $emulator.Id
    $prompt.Value.SetValue($luaCommand)
    if ($prompt.Value.Current.Value -ne $luaCommand) {
        throw 'The Lua command field did not retain the bridge load command.'
    }
    Send-EmulatorKeys $emulator.Id '{ENTER}'

    if (-not (Wait-Until { Test-Bridge } 15)) {
        throw 'The Lua command ran, but the bridge did not answer. Check the mGBA Scripting log for an error.'
    }
    Start-Sleep -Milliseconds 500
    Write-Host 'Bridge ready. Starting Angie and the local monitor...'
    $angie = Start-Process -FilePath $angieExe -ArgumentList 'run --ui --paused' -WorkingDirectory $root -NoNewWindow -PassThru
    if (-not (Wait-Until { (Test-Monitor) -or $angie.HasExited } 15) -or $angie.HasExited) {
        throw 'Angie did not start its monitor. See the console output above.'
    }
    try { Start-Process $monitorUrl } catch { Write-Warning "Open $monitorUrl manually: $_" }
    Write-Host 'Angie starts paused. Change the game state, then click Resume in the monitor. Use Stop to exit.'
    $angie.WaitForExit()
    if ($angie.ExitCode -ne 0) {
        throw "Angie exited with code $($angie.ExitCode)."
    }
} catch {
    [Console]::Error.WriteLine("Angie launcher: $_")
    $resultCode = 1
} finally {
    if ($angie -and -not $angie.HasExited) {
        try {
            Invoke-RestMethod -Method Post -Uri "$monitorUrl/api/control" -Headers @{ Origin = $monitorUrl } -ContentType 'application/json' -Body '{"command":"stop"}' -TimeoutSec 3 | Out-Null
            [void]$angie.WaitForExit(30000)
        } catch {
            Write-Warning "Could not request Angie shutdown: $_"
        }
    }
    if ($emulator -and -not $emulator.HasExited) {
        if ($angie -and -not $angie.HasExited) {
            Write-Warning 'Angie is still running, so mGBA was left open. Use the monitor Stop button.'
        } else {
            Write-Host 'Closing the mGBA instance started by this launcher...'
            [void]$emulator.CloseMainWindow()
            if (-not $emulator.WaitForExit(10000)) {
                Write-Warning 'mGBA did not close; please close it normally to preserve its save.'
            }
        }
    }
}
if ($resultCode) { exit $resultCode }
