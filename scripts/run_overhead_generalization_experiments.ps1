[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Families = "Solomon,B,E,F,Set A,X,Golden",
    [int]$MaxInstancesPerFamily = 0,
    [string]$Seeds = "42,43,44",
    [string]$Python = "python",
    [string]$OutputRoot = "resultados_cuda",
    [string]$SolomonOnlyModel = "results/results_train/modelo_dqn.pth",
    [string]$MultiFamilyModel = "resultados_cuda/results_train/modelo_dqn_cuda.pth",
    [int]$TrainMaxInstancesPerFamily = 4,
    [switch]$SkipTrain,
    [switch]$Use3Opt,
    [int]$TimeoutSec = 0
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

& $Python "scripts/check_cuda.py"
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$OutRoot = Join-Path $RepoRoot $OutputRoot
$BenchRoot = Join-Path $OutRoot "benchmarks"
New-Item -ItemType Directory -Force -Path $BenchRoot | Out-Null

function Invoke-Benchmark {
    param(
        [string]$Name,
        [string]$ModelPath
    )

    $OutDir = Join-Path $BenchRoot $Name
    $cmdArgs = @(
        "scripts/run_benchmark_matrix.py",
        "--families", $Families,
        "--max-instances-per-family", "$MaxInstancesPerFamily",
        "--seeds", $Seeds,
        "--model-path", $ModelPath,
        "--alns-params-mode", "family",
        "--output-dir", $OutDir,
        "--execute"
    )

    if ($Use3Opt) {
        $cmdArgs += "--use-3opt"
    }
    if ($TimeoutSec -gt 0) {
        $cmdArgs += @("--timeout-sec", "$TimeoutSec")
    }

    Write-Host ""
    Write-Host "Benchmark: $Name"
    Write-Host "Executando: $Python $($cmdArgs -join ' ')"
    & $Python @cmdArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

if (-not (Test-Path $SolomonOnlyModel)) {
    throw "Modelo Solomon-only nao encontrado: $SolomonOnlyModel"
}

Invoke-Benchmark -Name "01_solomon_only_model_no_rollout" -ModelPath $SolomonOnlyModel

if (-not $SkipTrain) {
    $trainArgs = @(
        "-ExecutionPolicy", "Bypass",
        "-File", "scripts/train_cuda.ps1",
        "-Kind", "global",
        "-Families", $Families,
        "-MaxInstancesPerFamily", "$TrainMaxInstancesPerFamily",
        "-No3Opt"
    )
    if ($Use3Opt) {
        $trainArgs = $trainArgs | Where-Object { $_ -ne "-No3Opt" }
        $trainArgs += "-Use3Opt"
    }

    Write-Host ""
    Write-Host "Treino multi-family CUDA"
    Write-Host "Executando: powershell $($trainArgs -join ' ')"
    & powershell @trainArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

if (-not (Test-Path $MultiFamilyModel)) {
    throw "Modelo multi-family nao encontrado: $MultiFamilyModel"
}

Invoke-Benchmark -Name "02_multifamily_model_no_rollout" -ModelPath $MultiFamilyModel

Write-Host ""
Write-Host "Concluido. Compare os CSVs em: $BenchRoot"
