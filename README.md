# PROJECT_ALNS_DQN

Clean reproducibility package for the ALNS+DQN vehicle-routing experiments.

This folder contains the code, benchmark data, trained DQN checkpoints, final
CSV summaries, and final figures needed to reproduce and inspect the reported
experiments. Manuscript/article files, bibliography PDFs, Word documents, and
LaTeX thesis files are intentionally not included.

## Repository Layout

- `src/alns_dqn/`: ALNS solver, VRP instance handling, heuristics, local search,
  and DQN components.
- `scripts/`: training, benchmark, CUDA check, split generation, and plotting
  scripts.
- `data/`: extracted Solomon, general VRPLIB/CVRPLIB, and large-scale instance
  folders used by the experiments.
- `resultados_experimento_final_80_20_sem_xl/`: final experiment artifacts,
  including the 80/20 split, trained checkpoints, consolidated benchmark CSVs,
  BKS references, and training logs.
- `figures/`: the 11 figures used in the final article, named by article order.
- `figures/generated_full_set/`: high-resolution exports of the same 11 article
  figures in PNG, PDF, and EPS formats.
- `tests/`: lightweight robustness tests.
- `run.py` and `run_compare.py`: command-line entry points used by the scripts.

The detailed per-instance `compare_runs` folders were not copied into this clean
package because they contain thousands of intermediate files. The consolidated
CSV files in `benchmark_test/` and `benchmark_all_instances/` preserve the
benchmark outputs needed for analysis.

## Setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU execution, install a CUDA-enabled PyTorch build compatible with your
NVIDIA driver. After installation, verify CUDA with:

```powershell
python scripts\check_cuda.py
```

## Quick Validation

These commands should run without starting a long experiment:

```powershell
python run.py --help
python scripts\run_benchmark_matrix.py --help
python scripts\plot_final_benchmark_figures.py --help
python -m unittest discover -s tests
```

## Reproduce The Final 80/20 Pipeline

The final pipeline trains the DQN if the final model is missing, then runs the
held-out benchmark and optionally the benchmark over all selected instances.
Because this package already includes the final checkpoints, the training step
is skipped unless the model files are removed or renamed.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_final_80_20_pipeline.ps1 `
  -Workers 4 `
  -BenchmarkTimeoutSec 1800 `
  -RunAllInstances
```

Main model files:

- `resultados_experimento_final_80_20_sem_xl/results_train/modelo_dqn_final_80_20.pth`
- `resultados_experimento_final_80_20_sem_xl/results_train/modelo_dqn_final_80_20_best.pth`
- `resultados_experimento_final_80_20_sem_xl/results_train/modelo_dqn_final_80_20_latest.pth`

Main benchmark outputs:

- `resultados_experimento_final_80_20_sem_xl/benchmark_test/benchmark_all_results_with_bks.csv`
- `resultados_experimento_final_80_20_sem_xl/benchmark_all_instances/benchmark_all_results_with_bks.csv`
- `resultados_experimento_final_80_20_sem_xl/benchmark_test/benchmark_summary.csv`
- `resultados_experimento_final_80_20_sem_xl/benchmark_all_instances/benchmark_summary.csv`

## Regenerate All Experimental Figure Candidates

```powershell
python scripts\plot_final_benchmark_figures.py `
  --experiment-dir resultados_experimento_final_80_20_sem_xl `
  --output-dir figures\generated_all_candidates `
  --dpi 600 `
  --formats png,pdf,eps
```

Use `--dpi 600` for high-resolution PNG output. The PDF and EPS files are
exported as vector graphics whenever the figure elements are Matplotlib vector
artists. The folder `figures/generated_full_set/` is intentionally reserved for
the 11 figures used in the article.

## Run A Single Instance

Example using a trained DQN checkpoint:

```powershell
python run.py execute_instance `
  --instance-name "B-n31-k5.vrp" `
  --model-path resultados_experimento_final_80_20_sem_xl\results_train\modelo_dqn_final_80_20.pth
```

## Notes

- The final experiment used a deterministic family-stratified 80/20 split.
- The final benchmark uses seeds `42,43,44`.
- Runtime depends strongly on CPU, GPU, worker count, and instance size.
- CUDA accelerates neural-network training/inference, but the ALNS neighborhood
  operations remain largely CPU-bound.
