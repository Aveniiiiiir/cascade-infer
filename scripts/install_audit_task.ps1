param(
    [string]$Repo = "C:\Users\yuhuang.liu\projects\cascade-infer",
    [string]$TaskName = "CascadeDailyAudit"
)

$ErrorActionPreference = "Stop"
$Script = Join-Path $Repo "scripts\audit_daily.ps1"
if (-not (Test-Path $Script)) { throw "missing $Script" }

$Action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument ('-NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $Script)
$Daily = New-ScheduledTaskTrigger -Daily -At 00:07
$Logon = New-ScheduledTaskTrigger -AtLogOn
$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3)
$Principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName `
    -Action $Action `
    -Trigger @($Daily, $Logon) `
    -Settings $Settings `
    -Principal $Principal `
    -Description "Cascade daily high-rate audit; stops on quota exhaustion" `
    -Force | Out-Null

Get-ScheduledTask -TaskName $TaskName |
    Select-Object TaskName, State, TaskPath |
    Format-List
Get-ScheduledTaskInfo -TaskName $TaskName |
    Select-Object LastRunTime, LastTaskResult, NextRunTime |
    Format-List