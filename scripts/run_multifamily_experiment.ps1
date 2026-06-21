[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Families = "Solomon,B,E,F,Set A,X,Golden",
    [int]$TrainMaxInstancesPerFamily = 4,
    [int]$BenchmarkMaxInstancesPerFamily = 0,
    [string]$Seeds = "42,43,44",
    [string]$Python = "C:\Users\pedro\AppData\Local\Programs\Python\Python311\python.exe",
    [string]$OutputRoot = "resultados multi-family",
    [switch]$Use3Opt,
    [int]$TimeoutSec = 0,
    [int]$BenchmarkWorkers = 1
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

& $Python "scripts/check_cuda.py"
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$OutRoot = Join-Path $RepoRoot $OutputRoot
$TrainDir = Join-Path $OutRoot "results_train"
$BenchDir = Join-Path $OutRoot "benchmarks\multifamily_model_no_rollout"
New-Item -ItemType Directory -Force -Path $TrainDir | Out-Null
New-Item -ItemType Directory -Force -Path $BenchDir | Out-Null

$trainArgs = @(
    "-ExecutionPolicy", "Bypass",
    "-File", "scripts/train_cuda.ps1",
    "-Kind", "global",
    "-Families", $Families,
    "-MaxInstancesPerFamily", "$TrainMaxInstancesPerFamily",
    "-OutputRoot", $OutputRoot,
    "-Python", $Python,
    "-No3Opt"
)

if ($Use3Opt) {
    $trainArgs = $trainArgs | Where-Object { $_ -ne "-No3Opt" }
    $trainArgs += "-Use3Opt"
}

Write-Host "Treino multi-family CUDA"
Write-Host "Executando: powershell $($trainArgs -join ' ')"
& powershell @trainArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$ModelPath = Join-Path $TrainDir "modelo_dqn_cuda.pth"
if (-not (Test-Path $ModelPath)) {
    throw "Modelo multi-family nao encontrado: $ModelPath"
}

$benchArgs = @(
    "scripts/run_benchmark_matrix.py",
    "--families", $Families,
    "--max-instances-per-family", "$BenchmarkMaxInstancesPerFamily",
    "--seeds", $Seeds,
    "--model-path", $ModelPath,
    "--alns-params-mode", "family",
    "--output-dir", $BenchDir,
    "--workers", "$BenchmarkWorkers",
    "--execute"
)

if ($Use3Opt) {
    $benchArgs += "--use-3opt"
}
if ($TimeoutSec -gt 0) {
    $benchArgs += @("--timeout-sec", "$TimeoutSec")
}

Write-Host ""
Write-Host "Benchmark multi-family CUDA sem rollout"
Write-Host "Executando: $Python $($benchArgs -join ' ')"
& $Python @benchArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Concluido. Resultados em: $OutRoot"
