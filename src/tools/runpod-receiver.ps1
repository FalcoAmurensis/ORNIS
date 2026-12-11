param(
    [switch]$Install,
    [switch]$Once,
    [switch]$Status,
    [string]$AccessKeyId,
    [Security.SecureString]$Secret,
    [string]$Profile,
    [string]$CpuHostName,
    [int]$CpuPort = 22,
    [string]$CpuKey,
    [string]$KnownHosts
)
$ErrorActionPreference = 'Stop'
$project = Split-Path (Split-Path $PSScriptRoot)
$settings = Join-Path $env:LOCALAPPDATA 'BirdCam\RunPodReceiver'
$configPath = Join-Path $settings 'config.json'
$credentialPath = Join-Path $settings 'runpod.credential.xml'
$python = Join-Path $settings 'venv\Scripts\python.exe'
if ($Install) {
    New-Item -ItemType Directory -Force -Path $settings | Out-Null
    if (-not (Test-Path $python)) {
        py -3.11 -m venv (Join-Path $settings 'venv')
        if ($LASTEXITCODE) { throw 'Receiver environment creation failed' }
    }
    & $python -m pip install --disable-pip-version-check 'boto3>=1.36,<2' 'filelock>=3.13,<4' 'paramiko>=3.4,<6'
    if ($LASTEXITCODE) { throw 'Receiver dependency installation failed' }
    if ($Secret) {
        [PSCredential]::new($AccessKeyId,$Secret) | Export-Clixml -LiteralPath $credentialPath
    }
    $options = @{profile=$Profile; cpuHost=$CpuHostName; cpuPort=$CpuPort; cpuKey=$CpuKey; knownHosts=$KnownHosts}
    $options | ConvertTo-Json | Set-Content -Encoding UTF8 -LiteralPath $configPath
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "' + $PSCommandPath + '"')
    $user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
    $policy = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName 'BirdCam RunPod Receiver' -Action $action -Trigger $trigger -Settings $policy -User $user -Force | Out-Null
    Start-ScheduledTask -TaskName 'BirdCam RunPod Receiver'
    return
}
$cfg = Get-Content -Raw $configPath | ConvertFrom-Json
if ($cfg.profile) { $env:AWS_PROFILE = $cfg.profile }
elseif (Test-Path $credentialPath) {
    $saved = Import-Clixml -LiteralPath $credentialPath
    $env:AWS_ACCESS_KEY_ID = $saved.UserName
    $env:AWS_SECRET_ACCESS_KEY = $saved.GetNetworkCredential().Password
    Remove-Item Env:AWS_PROFILE -ErrorAction SilentlyContinue
}
$output = Join-Path $project 'bird_baseline\experiments\runpod-advanced-kd-50-s42'
$arguments = @('-u', (Join-Path $PSScriptRoot 'pod_factorial_receiver.py'), '--output', $output)
if ($cfg.cpuHost) {
    $arguments += @('--cpu-host', $cfg.cpuHost, '--cpu-port', $cfg.cpuPort)
    if ($cfg.cpuKey) { $arguments += @('--cpu-key', $cfg.cpuKey) }
    if ($cfg.knownHosts) { $arguments += @('--known-hosts', $cfg.knownHosts) }
}
if ($Status) { & $python @arguments --status }
elseif ($Once) { & $python @arguments }
else { & $python @arguments --watch *> (Join-Path $settings 'receiver.log') }
exit $LASTEXITCODE
