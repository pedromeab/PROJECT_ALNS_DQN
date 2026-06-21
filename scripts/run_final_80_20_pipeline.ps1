[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Python = "python",
    [int]$Workers = 4,
    [int]$BenchmarkTimeoutSec = 1800,
    [switch]$RunAllInstances
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

$OutputRoot = Join-Path $RepoRoot "resultados_experimento_final_80_20_sem_xl"
$SplitDir = Join-Path $OutputRoot "split"
$TrainDir = Join-Path $OutputRoot "results_train"
$BenchmarkTestDir = Join-Path $OutputRoot "benchmark_test"
$BenchmarkAllDir = Join-Path $OutputRoot "benchmark_all_instances"
New-Item -ItemType Directory -Force -Path $TrainDir | Out-Null
New-Item -ItemType Directory -Force -Path $BenchmarkTestDir | Out-Null
New-Item -ItemType Directory -Force -Path $BenchmarkAllDir | Out-Null

$TrainInstances = Join-Path $SplitDir "train_instances.csv"
$TestInstances = Join-Path $SplitDir "test_instances.csv"
$AllInstances = Join-Path $SplitDir "all_instances.csv"

$ModelPath = Join-Path $TrainDir "modelo_dqn_final_80_20.pth"
$BestModelPath = Join-Path $TrainDir "modelo_dqn_final_80_20_best.pth"
$LatestModelPath = Join-Path $TrainDir "modelo_dqn_final_80_20_latest.pth"
$TrainCsv = Join-Path $TrainDir "log_treino_final_80_20.csv"
$ValidationCsv = Join-Path $TrainDir "log_treino_final_80_20_validation.csv"
$TrainLog = Join-Path $TrainDir "stdout_train_final_80_20_resilient.log"
$TrainErrLog = Join-Path $TrainDir "stderr_train_final_80_20_resilient.log"
$PipelineLog = Join-Path $OutputRoot "pipeline_final_80_20.log"

function Write-PipelineLog {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    $line | Tee-Object -FilePath $PipelineLog -Append
}

function Assert-File {
    param([string]$Path, [string]$Label)
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "$Label nao encontrado: $Path"
    }
}

function Invoke-NativeProcess {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$StdoutPath,
        [string]$StderrPath
    )

    $proc = Start-Process `
        -FilePath $FilePath `
        -ArgumentList $Arguments `
        -WorkingDirectory $RepoRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput $StdoutPath `
        -RedirectStandardError $StderrPath `
        -Wait `
        -PassThru
    return [int]$proc.ExitCode
}

Assert-File $TrainInstances "Arquivo de treino"
Assert-File $TestInstances "Arquivo de teste"

$trainRows = Import-Csv -LiteralPath $TrainInstances
$testRows = Import-Csv -LiteralPath $TestInstances
$trainRows + $testRows | Export-Csv -LiteralPath $AllInstances -NoTypeInformation -Encoding UTF8
Write-PipelineLog "Arquivo all_instances.csv atualizado com $((@($trainRows).Count + @($testRows).Count)) instancias."

Write-PipelineLog "Iniciando pipeline final 80/20."
Write-PipelineLog "Treino: $TrainInstances"
Write-PipelineLog "Teste: $TestInstances"
Write-PipelineLog "Modelo final: $ModelPath"

if (Test-Path -LiteralPath $ModelPath) {
    Write-PipelineLog "Modelo final ja existe. Treino sera pulado e o benchmark sera iniciado."
} else {
    $trainArgs = @(
        "-u",
        "scripts/train-dqn.py",
        "--multi-instance",
        "--instances-file", $TrainInstances,
        "--seed", "42",
        "--episodes-total", "1200",
        "--max-steps-per-episode", "24",
        "--num-iteracoes-train", "50",
        "--validation-ratio", "0.15",
        "--validation-interval-episodes", "120",
        "--validation-patience", "8",
        "--validation-max-instances", "5",
        "--validation-num-iteracoes", "30",
        "--early-stop-min-episodes", "480",
        "--checkpoint-interval-episodes", "10",
        "--checkpoint-path", $LatestModelPath,
        "--train-order", "size_asc",
        "--test-episodes", "0",
        "--no-3opt",
        "--model-path", $ModelPath,
        "--best-model-path", $BestModelPath,
        "--log-csv", $TrainCsv,
        "--validation-csv", $ValidationCsv
    )

    if (Test-Path -LiteralPath $LatestModelPath) {
        $resumeTag = Get-Date -Format "yyyyMMdd_HHmmss"
        $TrainLog = Join-Path $TrainDir "stdout_train_final_80_20_resume_$resumeTag.log"
        $TrainErrLog = Join-Path $TrainDir "stderr_train_final_80_20_resume_$resumeTag.log"
        $trainArgs += @("--resume-model-path", $LatestModelPath, "--resume-from-log")
        Write-PipelineLog "Retomada ativada a partir do checkpoint latest: $LatestModelPath"
        Write-PipelineLog "Retomada por log ativada: $TrainCsv"
        Write-PipelineLog "Logs desta retomada: $TrainLog | $TrainErrLog"
    }

    Write-PipelineLog "Comando de treino: $Python $($trainArgs -join ' ')"
    $trainExit = Invoke-NativeProcess `
        -FilePath $Python `
        -Arguments $trainArgs `
        -StdoutPath $TrainLog `
        -StderrPath $TrainErrLog
    Write-PipelineLog "Treino terminou com exit code $trainExit."
    if ($trainExit -ne 0) {
        throw "Treino falhou com exit code $trainExit. Benchmark nao sera iniciado."
    }
}
Assert-File $ModelPath "Modelo final"

$benchTestArgs = @(
    "scripts/run_benchmark_matrix.py",
    "--instances-file", $TestInstances,
    "--seeds", "42,43,44",
    "--model-path", $ModelPath,
    "--alns-params-mode", "default",
    "--dqn-policy-mode", "auto",
    "--output-dir", $BenchmarkTestDir,
    "--execute",
    "--workers", "$Workers",
    "--timeout-sec", "$BenchmarkTimeoutSec"
)

Write-PipelineLog "Iniciando benchmark do teste 20%."
Write-PipelineLog "Comando benchmark teste: $Python $($benchTestArgs -join ' ')"
$benchTestExit = Invoke-NativeProcess `
    -FilePath $Python `
    -Arguments $benchTestArgs `
    -StdoutPath (Join-Path $BenchmarkTestDir "stdout_benchmark_test.log") `
    -StderrPath (Join-Path $BenchmarkTestDir "stderr_benchmark_test.log")
Write-PipelineLog "Benchmark teste terminou com exit code $benchTestExit."
if ($benchTestExit -ne 0) {
    throw "Benchmark teste falhou com exit code $benchTestExit."
}

if ($RunAllInstances) {
    $benchAllArgs = @(
        "scripts/run_benchmark_matrix.py",
        "--instances-file", $AllInstances,
        "--seeds", "42,43,44",
        "--model-path", $ModelPath,
        "--alns-params-mode", "default",
        "--dqn-policy-mode", "auto",
        "--output-dir", $BenchmarkAllDir,
        "--execute",
        "--workers", "$Workers",
        "--timeout-sec", "$BenchmarkTimeoutSec"
    )

    Write-PipelineLog "Iniciando benchmark em todas as instancias selecionadas."
    Write-PipelineLog "Comando benchmark all: $Python $($benchAllArgs -join ' ')"
    $benchAllExit = Invoke-NativeProcess `
        -FilePath $Python `
        -Arguments $benchAllArgs `
        -StdoutPath (Join-Path $BenchmarkAllDir "stdout_benchmark_all.log") `
        -StderrPath (Join-Path $BenchmarkAllDir "stderr_benchmark_all.log")
    Write-PipelineLog "Benchmark all terminou com exit code $benchAllExit."
    if ($benchAllExit -ne 0) {
        throw "Benchmark all falhou com exit code $benchAllExit."
    }
}

Write-PipelineLog "Pipeline final concluido."
