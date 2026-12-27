[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Root,
    [string]$Session,
    [int]$Port = 18762,
    [int]$LlmPort = 18081,
    [int]$TtsPort = 18761
)
$ErrorActionPreference = 'Stop'
$rootPath = (Resolve-Path -LiteralPath $Root).Path
$python = Join-Path $rootPath 'asr-venv\Scripts\python.exe'
$entry = Join-Path $PSScriptRoot 'run_sigma_live.py'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'ASR virtual environment not found. See docs/SIGMA_LIVE.md.'
}
if (!(Test-Path -LiteralPath $entry -PathType Leaf)) {
    throw 'SIGMA Live entry point not found.'
}
$arguments = @('-B', $entry, '--root', $rootPath, '--port', $Port, '--llm-port', $LlmPort, '--tts-port', $TtsPort)
if ($Session) {
    $sessionPath = (Resolve-Path -LiteralPath $Session).Path
    if (!(Test-Path -LiteralPath (Join-Path $sessionPath 'local-api-key.txt') -PathType Leaf)) {
        throw 'Qwen session marker not found.'
    }
    $arguments += @('--session', $sessionPath)
}
Write-Host 'SIGMA Live reuses running loopback services; it does not start Qwen or Pocket TTS.'
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "SIGMA Live exited with code $LASTEXITCODE" }
