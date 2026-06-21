[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet("global", "families")]
    [string]$Kind = "global",

    [string]$Families = "E,Solomon,B,F,Set A",
    [int]$MaxInstancesPerFamily = 4,
    [int]$Seed = 42,
    [int]$EpisodesTotal = 0,
    [int]$MaxStepsPerEpisode = 0,
    [int]$NumIteracoesTrain = 0,
    [int]$TestEpisodes = 0,

    [switch]$Use3Opt,
    [switch]$No3Opt,

    [string]$Python = "python",
    [string]$OutputRoot = "resultados_cuda",

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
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
New-Item -ItemType Directory -Force -Path $TrainDir | Out-Null

if ($Kind -eq "global") {
    $cmdArgs = @(
        "run.py",
        "train",
        "--multi-instance",
        "--families", $Families,
        "--max-instances-per-family", "$MaxInstancesPerFamily",
        "--seed", "$Seed",
        "--model-path", (Join-Path $TrainDir "modelo_dqn_cuda.pth"),
        "--best-model-path", (Join-Path $TrainDir "modelo_dqn_cuda_best.pth"),
        "--log-csv", (Join-Path $TrainDir "log_treino_cuda.csv"),
        "--validation-csv", (Join-Path $TrainDir "log_treino_cuda_validation.csv")
    )
}
else {
    $FamiliesDir = Join-Path $TrainDir "models_by_family"
    $cmdArgs = @(
        "run.py",
        "train_families",
        "--families", $Families,
        "--max-instances-per-family", "$MaxInstancesPerFamily",
        "--seed", "$Seed",
        "--output-dir", $FamiliesDir,
        "--summary-csv", (Join-Path $FamiliesDir "train_by_family_summary_cuda.csv")
    )
}

if ($EpisodesTotal -gt 0) {
    $cmdArgs += @("--episodes-total", "$EpisodesTotal")
}
if ($MaxStepsPerEpisode -gt 0) {
    $cmdArgs += @("--max-steps-per-episode", "$MaxStepsPerEpisode")
}
if ($NumIteracoesTrain -gt 0) {
    $cmdArgs += @("--num-iteracoes-train", "$NumIteracoesTrain")
}
if ($TestEpisodes -gt 0) {
    $cmdArgs += @("--test-episodes", "$TestEpisodes")
}
if ($Use3Opt) {
    $cmdArgs += "--use-3opt"
}
if ($No3Opt) {
    $cmdArgs += "--no-3opt"
}
if ($ExtraArgs) {
    $cmdArgs += $ExtraArgs
}

Write-Host "Executando: $Python $($cmdArgs -join ' ')"
& $Python @cmdArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
