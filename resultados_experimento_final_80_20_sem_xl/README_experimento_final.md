# Final 80/20 multi-family experiment

This experiment uses a deterministic 80/20 split by family, retaining the families requested for the final evaluation:

- Solomon
- General families: B, E, F, M, P, Set A
- Large-scale families: DIMACS, Golden, X

## Split

| Split | Instances |
|---|---:|
| Training pool before internal validation | 203 |
| Held-out test pool | 51 |

The held-out test pool contains 46 instances with `.sol` reference files. The 5 instances without `.sol` are Solomon instances.

Split files:

- `split/train_instances.csv`
- `split/test_instances.csv`
- `split/split_summary.csv`

## Automated Training And Benchmark Command

The final pipeline trains the DQN with periodic checkpoints, then runs the held-out benchmark and the all-selected-instances benchmark:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_final_80_20_pipeline.ps1 `
  -Workers 4 `
  -BenchmarkTimeoutSec 1800 `
  -RunAllInstances
```

The training command used internally includes `--train-order size_asc` and `--checkpoint-interval-episodes 10`, so the model is saved periodically while training progresses from smaller to larger instances.

Expected model outputs:

- `results_train/modelo_dqn_final_80_20.pth`
- `results_train/modelo_dqn_final_80_20_best.pth`
- `results_train/modelo_dqn_final_80_20_latest.pth`

## Planned Held-Out Benchmark

After training finishes, run the held-out test benchmark with:

```powershell
python scripts\run_benchmark_matrix.py `
  --instances-file resultados_experimento_final_80_20_sem_xl\split\test_instances.csv `
  --seeds 42,43,44 `
  --model-path resultados_experimento_final_80_20_sem_xl\results_train\modelo_dqn_final_80_20.pth `
  --alns-params-mode default `
  --dqn-policy-mode auto `
  --output-dir resultados_experimento_final_80_20_sem_xl\benchmark_test `
  --execute `
  --workers 4 `
  --timeout-sec 1800
```

This benchmark evaluates ALNS-only and ALNS+DQN on the held-out 20% test split.

## Planned Full-Instance Benchmark

After the held-out benchmark, the trained model is also evaluated on all selected instances from the same family set:

```powershell
python scripts\run_benchmark_matrix.py `
  --instances-file resultados_experimento_final_80_20_sem_xl\split\all_instances.csv `
  --seeds 42,43,44 `
  --model-path resultados_experimento_final_80_20_sem_xl\results_train\modelo_dqn_final_80_20.pth `
  --alns-params-mode default `
  --dqn-policy-mode auto `
  --output-dir resultados_experimento_final_80_20_sem_xl\benchmark_all_instances `
  --execute `
  --workers 4 `
  --timeout-sec 1800
```

This second benchmark should be used to compare `.sol`, ALNS-only, and ALNS+DQN across all available instances where reference solutions exist.
