param(
    [switch]$DryRun,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
# PowerShell 5.1 默认按 OEM/GBK 解码 native stdout，会把 Claude 的 UTF-8
# 中文写成乱码；切控制台代码页 + .NET 解码器（脚本进程内生效）。
chcp 65001 > $null
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false
$OutputEncoding = [Console]::OutputEncoding
$Repo = "C:\Users\yuhuang.liu\projects\cascade-infer"
$ReportDir = Join-Path $Repo "reports\audit"
$Today = Get-Date -Format "yyyy-MM-dd"
$Report = Join-Path $ReportDir "$Today.md"
$Latest = Join-Path $ReportDir "LATEST.md"
$Index = Join-Path $ReportDir "index.md"
$Lock = Join-Path $ReportDir ".running"
$PromptFile = Join-Path $Repo "scripts\audit_prompt.md"

New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null

$Claude = (Get-Command claude.exe -ErrorAction SilentlyContinue).Source
if (-not $Claude) {
    $ClaudeExe = "C:\Users\yuhuang.liu\nodejs\node_modules\@anthropic-ai\claude-code\bin\claude.exe"
    if (Test-Path $ClaudeExe) { $Claude = $ClaudeExe }
}
if (-not $Claude) {
    $Claude = (Get-Command claude.cmd -ErrorAction SilentlyContinue).Source
}
if (-not $Claude) {
    $Claude = (Get-Command claude -ErrorAction SilentlyContinue).Source
}
if (-not $Claude -and (Test-Path "C:\Users\yuhuang.liu\nodejs\claude.cmd")) {
    $Claude = "C:\Users\yuhuang.liu\nodejs\claude.cmd"
}
if (-not $Claude) {
    Set-Content -Path $Report -Value "# Cascade 每日审计`n`n未找到 claude CLI，未执行。" -Encoding UTF8
    exit 1
}

if ($DryRun) {
    Write-Output "repo=$Repo"
    Write-Output "claude=$Claude"
    Write-Output "prompt=$PromptFile"
    Write-Output "report=$Report"
    exit 0
}

Write-Host "[Cascade] starting audit"
Write-Host "[Cascade] model=kimi-k3.1-pro"
Write-Host "[Cascade] report=$Report"

# 锁记录的是 PowerShell PID：上次进程被终止（包括 Ctrl+C/会话清理）后，
# PID 不存在就立即释放，不必等固定超时。旧的“时间戳”锁仍按 2 小时兜底。
if (Test-Path $Lock) {
    $lockRaw = (Get-Content -Raw -Path $Lock).Trim()
    $lockAlive = $false
    if ($lockRaw -match '^\d+$') {
        $lockAlive = [bool](Get-Process -Id ([int]$lockRaw) -ErrorAction SilentlyContinue)
    } else {
        $age = (Get-Date) - (Get-Item $Lock).LastWriteTime
        $lockAlive = $age.TotalHours -lt 2
    }
    if ($lockAlive) { exit 0 }
    Remove-Item $Lock -Force
}

# 同一天只跑一次；手动 -Force 时先把旧报告归档，再跑新一轮。
if (Test-Path $Report) {
    if (-not $Force) { exit 0 }
    $n = 1
    while (Test-Path (Join-Path $ReportDir "$Today-run$n.md")) { $n++ }
    Move-Item -Path $Report -Destination (Join-Path $ReportDir "$Today-run$n.md")
}
if (-not (Test-Path $PromptFile)) {
    Set-Content -Path $Report -Value "# Cascade 每日审计`n`n缺少 $PromptFile。" -Encoding UTF8
    exit 1
}

Set-Content -Path $Lock -Value $PID -Encoding ASCII
Push-Location $Repo
try {
    $Prompt = Get-Content -Raw -Path $PromptFile
    # 只放开只读审查需要的工具；不放开 Write/Edit，脚本无法改代码。
    $ClaudeArgs = @(
        "--model", "kimi-k3.1-pro",
        "-p", $Prompt,
        "--name", "Cascade Audit $Today",
        "--allowedTools", "Read,Grep,Glob,Skill,Agent,Bash,TodoWrite",
        "--permission-mode", "dontAsk"
    )
    $ErrFile = Join-Path $ReportDir ".stderr"
    $OutFile = Join-Path $ReportDir ".stdout"
    $OldEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    # 让 claude 自己把结果写到文件，避免 PowerShell 的编码/参数问题。
    # 用 --output-format json 把最终文本写进 JSON，脚本再提取。
    $JsonFile = Join-Path $ReportDir ".result.json"
    $ArgString = ($ClaudeArgs | ForEach-Object {
        $a = $_ -replace '"', '\"'
        '"' + $a + '"'
    }) -join " "
    $ArgString = $ArgString + ' --output-format json'
    Write-Host "[Cascade] running headless review (usually 10-20 min, output buffered until done)..."
    $Proc = Start-Process -FilePath $Claude -ArgumentList $ArgString `
        -RedirectStandardOutput $JsonFile -RedirectStandardError $ErrFile `
        -NoNewWindow -Wait -PassThru
    $ExitCode = $Proc.ExitCode
    $ErrorActionPreference = $OldEAP
    Write-Host "[Cascade] claude exited with $ExitCode"
    $Text = ""
    if (Test-Path $JsonFile) {
        $Json = Get-Content -Raw -Encoding UTF8 -Path $JsonFile | ConvertFrom-Json
        if ($Json.result) { $Text = $Json.result }
        Remove-Item $JsonFile -Force -ErrorAction SilentlyContinue
    }
    if (-not $Text -and (Test-Path $OutFile)) {
        $Text = (Get-Content -Raw -Encoding UTF8 -Path $OutFile).Trim()
        Remove-Item $OutFile -Force -ErrorAction SilentlyContinue
    }
    $ErrText = ""
    if (Test-Path $ErrFile) {
        $ErrRaw = Get-Content -Raw -Encoding UTF8 -Path $ErrFile
        if ($ErrRaw) { $ErrText = $ErrRaw.Trim() }
        Remove-Item $ErrFile -Force -ErrorAction SilentlyContinue
    }
    if (-not $Text) { $Text = "（无输出）" }
    if ($ErrText) { $Text = $Text + "`n`n## stderr`n`n" + $ErrText }
    $Header = @(
        "# Cascade 每日高倍率审计 — $Today",
        "",
        "- 开始时间：$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
        "- 退出码：$ExitCode",
        "",
        "---",
        ""
    ) -join "`n"
    Set-Content -Path $Report -Value ($Header + $Text) -Encoding UTF8
    Copy-Item -Path $Report -Destination $Latest -Force
    Add-Content -Path $Index -Value "- [$Today]($Today.md) — exit=$ExitCode" -Encoding UTF8
    Write-Host "[Cascade] report written: $Report"
} catch {
    $Msg = @(
        "# Cascade 每日高倍率审计 — $Today",
        "",
        "执行异常：$($_.Exception.Message)",
        "",
        "本轮未完成、非 PASS。"
    ) -join "`n"
    Set-Content -Path $Report -Value $Msg -Encoding UTF8
    Copy-Item -Path $Report -Destination $Latest -Force
    Add-Content -Path $Index -Value "- [$Today]($Today.md) — exception" -Encoding UTF8
    exit 1
} finally {
    Remove-Item $Lock -Force -ErrorAction SilentlyContinue
    Pop-Location
}
