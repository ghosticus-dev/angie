$ErrorActionPreference = 'Stop'
$monitorUrl = 'http://127.0.0.1:8766'
try {
    $status = Invoke-RestMethod -Uri "$monitorUrl/api/status" -TimeoutSec 3
} catch {
    [Console]::Error.WriteLine('Angie is not running (the local monitor did not answer).')
    exit 1
}
if ($status.controls_available -ne $true) {
    [Console]::Error.WriteLine('No controllable Angie session is running on port 8766.')
    exit 1
}
try {
    $result = Invoke-RestMethod -Method Post -Uri "$monitorUrl/api/control" -Headers @{ Origin = $monitorUrl } -ContentType 'application/json' -Body '{"command":"stop"}' -TimeoutSec 3
    Write-Host "Stop requested ($($result.status)). Angie will finish its current request, unload its owned model server, and the launcher will close its mGBA instance."
} catch {
    [Console]::Error.WriteLine("Could not request Angie shutdown: $_")
    exit 1
}
