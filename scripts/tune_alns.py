"""Hyperparameter tuning for ALNS using Optuna.

This script tunes ALNS (without DQN) and writes one best_config.json per
instance family under results/results_tuning/.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import multiprocessing as mp
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

import sys

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import alns_dqn.alns.engine as engine_mod
from alns_dqn.alns.engine import ALNS, ApoioALNS
from alns_dqn.config import (
    ALNS_GAMMA_DECAY_ON_IMPROVEMENT,
    ALNS_GAMMA_GROWTH_ON_NO_IMPROVEMENT,
    ALNS_GAMMA_INIT_RATIO,
    ALNS_GAMMA_MAX_RATIO,
    ALNS_GAMMA_MIN_RATIO,
    ALNS_NUM_ITERACOES_MAIN,
    ALNS_PAIR_SELECTION_TAU,
    ALNS_PAIR_WEIGHT_NONUSE_BETA,
    ALNS_PAIR_WEIGHT_RHO,
    ALNS_PHI,
    DEFAULT_CAPACIDADE_VEICULO,
    DEFAULT_GAMMA_BASE,
    DEFAULT_PRECOMPUTE_KNN,
    DEFAULT_TEMPO_MAXIMO_ROTA,
    FATOR_RESFRIAMENTO,
    HEURISTICS_ENABLE_EXTENDED_DESTROYS,
    HEURISTICS_ENABLE_EXTENDED_REPAIRS,
    INSTANCIAS_GERAIS_DIR,
    INSTANCIAS_SOLOMON_DIR,
    ITERACOES_SEM_MELHORIA_LIMIT,
    RESULTS_DIR,
    TAXA_REINICIALIZACAO,
    TEMPERATURA_INICIAL,
)
from alns_dqn.core.costs import CalculadorDeCustos
from alns_dqn.core.vrp_instance import VRP_instance
from alns_dqn.factory.heuristics_factory import build_heuristics
from alns_dqn.io.instance_reader import ler_instancia_arquivo
from alns_dqn.seeds import set_global_determinism


logger = logging.getLogger("tune_alns")


_MODE_PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "families": "E",
        "n_trials": 8,
        "max_instances_per_family": 2,
        "validation_ratio": 0.20,
        "seeds": "42",
        "num_iteracoes": 40,
        "use_3opt": False,
        "sampler": "random",
        "n_startup_trials": 4,
        "pruner_warmup_steps": 2,
        "top_k_report": 2,
        "timeout_sec": 1800,
        "eval_workers": 1,
        "trial_workers": 1,
    },
    "medium": {
        "families": "E,Solomon,B,F,Set A",
        "n_trials": 25,
        "max_instances_per_family": 4,
        "validation_ratio": 0.25,
        "seeds": "42,43",
        "num_iteracoes": 120,
        "use_3opt": False,
        "sampler": "tpe",
        "n_startup_trials": 10,
        "pruner_warmup_steps": 6,
        "top_k_report": 5,
        "timeout_sec": 7200,
        "eval_workers": 0,
        "trial_workers": 1,
    },
    "full": {
        "families": "all",
        "n_trials": 80,
        "max_instances_per_family": 8,
        "validation_ratio": 0.30,
        "seeds": "42,43,44",
        "num_iteracoes": 300,
        "use_3opt": True,
        "sampler": "tpe",
        "n_startup_trials": 20,
        "pruner_warmup_steps": 10,
        "top_k_report": 10,
        "timeout_sec": 0,
        "eval_workers": 0,
        "trial_workers": 1,
    },
}


def _collect_explicit_destinations(parser: argparse.ArgumentParser) -> set[str]:
    """Return argument destinations explicitly provided on command line."""
    explicit_flags = set()
    for token in sys.argv[1:]:
        if not token.startswith("--"):
            continue
        if "=" in token:
            explicit_flags.add(token.split("=", 1)[0])
        else:
            explicit_flags.add(token)

    explicit_dests: set[str] = set()
    for action in parser._actions:
        if any(opt in explicit_flags for opt in action.option_strings):
            explicit_dests.add(action.dest)
    return explicit_dests


def _apply_mode_preset(args: argparse.Namespace, parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Apply mode preset values, preserving explicitly provided CLI arguments."""
    if args.mode == "custom":
        return args

    preset = _MODE_PRESETS.get(args.mode, {})
    explicit_dests = _collect_explicit_destinations(parser)
    for dest, value in preset.items():
        if dest not in explicit_dests:
            setattr(args, dest, value)
    return args


def _resolve_worker_count(requested: int) -> int:
    """Resolve worker count where values <= 0 map to ``cpu_count - 1``."""
    if requested <= 0:
        cpu = os.cpu_count() or 2
        return max(1, cpu - 1)
    return max(1, requested)


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for ALNS hyperparameter tuning."""
    parser = argparse.ArgumentParser(description="Tune ALNS hyperparameters with Optuna.")
    parser.add_argument(
        "--mode",
        type=str,
        default="custom",
        choices=["custom", "fast", "medium", "full"],
        help="Preset mode. Explicitly provided CLI args override preset values.",
    )
    parser.add_argument("--families", type=str, default="all", help="Comma-separated families or 'all'.")
    parser.add_argument("--n-trials", type=int, default=40, help="Optuna trials per family.")
    parser.add_argument("--timeout-sec", type=int, default=0, help="Optional timeout per family (0 disables).")
    parser.add_argument("--max-instances-per-family", type=int, default=6, help="Sample size per family.")
    parser.add_argument("--validation-ratio", type=float, default=0.30, help="Fraction of sampled instances used as validation.")
    parser.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated seeds.")
    parser.add_argument("--num-iteracoes", type=int, default=ALNS_NUM_ITERACOES_MAIN, help="ALNS iterations per run.")
    parser.add_argument("--use-3opt", action="store_true", help="Enable 3-opt during tuning.")
    parser.add_argument("--time-weight", type=float, default=0.05, help="Weight for time ratio in objective.")
    parser.add_argument("--std-weight", type=float, default=0.10, help="Weight for stability (std gap).")
    parser.add_argument("--failure-penalty", type=float, default=10.0, help="Penalty added per failed evaluation.")
    parser.add_argument("--sampler", type=str, default="tpe", choices=["tpe", "random"], help="Optuna sampler.")
    parser.add_argument("--n-startup-trials", type=int, default=12, help="Startup random trials for TPE.")
    parser.add_argument("--pruner-warmup-steps", type=int, default=8, help="Warmup steps for median pruner.")
    parser.add_argument("--top-k-report", type=int, default=10, help="How many top configurations to export.")
    parser.add_argument("--eval-workers", type=int, default=0, help="Parallel workers per evaluation (<=0 means cpu_count-1).")
    parser.add_argument("--trial-workers", type=int, default=1, help="Parallel Optuna trials (threads).")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(RESULTS_DIR / "results_tuning"),
        help="Directory for tuning artifacts.",
    )
    parser.add_argument("--study-prefix", type=str, default="alns_tune", help="Optuna study name prefix.")
    parser.add_argument("--seed", type=int, default=42, help="Global tuning seed.")
    args = parser.parse_args()
    args = _apply_mode_preset(args, parser)
    args.eval_workers = _resolve_worker_count(int(args.eval_workers))
    args.trial_workers = _resolve_worker_count(int(args.trial_workers))
    return args


def _safe_name(name: str) -> str:
    """Return a filesystem-safe name for folders and study identifiers."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "family"


def _discover_families() -> Dict[str, List[Path]]:
    """Discover instance families from Solomon and Instancias Gerais directories."""
    families: Dict[str, List[Path]] = {}
    if INSTANCIAS_SOLOMON_DIR.exists():
        sol = sorted(p for p in INSTANCIAS_SOLOMON_DIR.rglob("*.txt") if p.is_file())
        if sol:
            families["Solomon"] = sol

    if INSTANCIAS_GERAIS_DIR.exists():
        for child in sorted(INSTANCIAS_GERAIS_DIR.iterdir()):
            if not child.is_dir():
                continue
            files = sorted(
                p
                for p in child.rglob("*")
                if p.is_file() and p.suffix.lower() in {".vrp", ".txt"}
            )
            if files:
                families[child.name] = files

    return families


def _sample_instances(paths: List[Path], max_n: int, seed: int) -> List[Path]:
    """Select a deterministic random subset of instance paths."""
    if max_n <= 0 or len(paths) <= max_n:
        return list(paths)
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(len(paths)), max_n))
    return [paths[i] for i in idxs]


def _split_train_validation(paths: List[Path], validation_ratio: float, seed: int) -> Tuple[List[Path], List[Path]]:
    """Split sampled instances into train and validation subsets."""
    if len(paths) < 2 or validation_ratio <= 0.0:
        return list(paths), []

    n_val = int(round(len(paths) * validation_ratio))
    n_val = max(1, n_val)
    n_val = min(n_val, len(paths) - 1)

    rng = random.Random(seed)
    val_idxs = set(rng.sample(range(len(paths)), n_val))
    train = [p for i, p in enumerate(paths) if i not in val_idxs]
    val = [p for i, p in enumerate(paths) if i in val_idxs]
    return train, val


def _build_instance(path: Path) -> VRP_instance:
    """Load one instance file and create a configured ``VRP_instance`` object."""
    data = ler_instancia_arquivo(str(path))
    num_clientes = len(data["ids_clientes"])
    num_depositos = len(data["ids_depositos"])
    capacidade = int(data.get("capacidade_veiculo", DEFAULT_CAPACIDADE_VEICULO))
    tempo_max = float(data.get("tempo_maximo_rota", DEFAULT_TEMPO_MAXIMO_ROTA))

    vrp = VRP_instance(
        num_clientes=num_clientes,
        num_depositos=num_depositos,
        capacidade_veiculo=capacidade,
        posicoes_clientes=data["posicoes_clientes"],
        demandas=data["demandas"],
        janelas_tempo=data["janelas_tempo"],
        tempos_servico=data["tempos_servico"],
        posicoes_depositos=data["posicoes_depositos"],
        ids_clientes=data["ids_clientes"],
        ids_depositos=data["ids_depositos"],
        tempo_maximo_rota=tempo_max,
        distancias_override=data.get("distancias_override"),
    )
    vrp.precompute_knn(k=DEFAULT_PRECOMPUTE_KNN)
    return vrp


def _default_params() -> Dict[str, float]:
    """Return the baseline ALNS parameter set from project config constants."""
    return {
        "temp_init": float(TEMPERATURA_INICIAL),
        "cooling": float(FATOR_RESFRIAMENTO),
        "iter_no_improvement_limit": int(ITERACOES_SEM_MELHORIA_LIMIT),
        "reinit_rate": float(TAXA_REINICIALIZACAO),
        "gamma_init_ratio": float(ALNS_GAMMA_INIT_RATIO),
        "gamma_min_ratio": float(ALNS_GAMMA_MIN_RATIO),
        "gamma_max_ratio": float(ALNS_GAMMA_MAX_RATIO),
        "gamma_decay_on_improvement": float(ALNS_GAMMA_DECAY_ON_IMPROVEMENT),
        "gamma_growth_on_no_improvement": float(ALNS_GAMMA_GROWTH_ON_NO_IMPROVEMENT),
        "phi": int(ALNS_PHI),
        "pair_weight_rho": float(ALNS_PAIR_WEIGHT_RHO),
        "pair_nonuse_beta": float(ALNS_PAIR_WEIGHT_NONUSE_BETA),
        "pair_selection_tau": float(ALNS_PAIR_SELECTION_TAU),
    }


def _params_to_columns(params: Dict[str, float]) -> Dict[str, float]:
    """Flatten parameter dictionary into CSV-friendly columns."""
    return {f"param_{k}": params.get(k) for k in sorted(params.keys())}


def _compute_objective(
    rel_gaps: List[float],
    time_ratios: List[float],
    time_weight: float,
    std_weight: float,
    failures: int,
    failure_penalty: float,
) -> float:
    """Compute scalar objective combining quality, runtime, stability and failures."""
    if not rel_gaps:
        return 1e9 + failures * failure_penalty

    return (
        float(np.mean(rel_gaps))
        + float(time_weight) * float(np.mean(time_ratios))
        + float(std_weight) * float(np.std(rel_gaps))
        + failures * float(failure_penalty)
    )


def _write_csv(path: Path, rows: List[Dict[str, Any]], preferred_cols: List[str] | None = None) -> None:
    """Write rows to CSV with stable headers."""
    path.parent.mkdir(parents=True, exist_ok=True)

    pref = preferred_cols or []
    all_keys = set(pref)
    for row in rows:
        all_keys.update(row.keys())

    if not all_keys:
        path.write_text("", encoding="utf-8")
        return

    extra = sorted(k for k in all_keys if k not in pref)
    headers = pref + extra

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({h: row.get(h, "") for h in headers})


@contextmanager
def _patched_engine_constants(params: Dict[str, float]):
    """Temporarily override ALNS constants in ``engine_mod`` for one evaluation."""
    names = [
        "TEMPERATURA_INICIAL",
        "FATOR_RESFRIAMENTO",
        "ITERACOES_SEM_MELHORIA_LIMIT",
        "TAXA_REINICIALIZACAO",
        "ALNS_GAMMA_INIT_RATIO",
        "ALNS_GAMMA_MIN_RATIO",
        "ALNS_GAMMA_MAX_RATIO",
        "ALNS_GAMMA_DECAY_ON_IMPROVEMENT",
        "ALNS_GAMMA_GROWTH_ON_NO_IMPROVEMENT",
        "ALNS_PHI",
        "ALNS_PAIR_WEIGHT_RHO",
        "ALNS_PAIR_WEIGHT_NONUSE_BETA",
        "ALNS_PAIR_SELECTION_TAU",
    ]
    old = {k: getattr(engine_mod, k) for k in names}
    try:
        engine_mod.TEMPERATURA_INICIAL = float(params["temp_init"])
        engine_mod.FATOR_RESFRIAMENTO = float(params["cooling"])
        engine_mod.ITERACOES_SEM_MELHORIA_LIMIT = int(params["iter_no_improvement_limit"])
        engine_mod.TAXA_REINICIALIZACAO = float(params["reinit_rate"])
        engine_mod.ALNS_GAMMA_INIT_RATIO = float(params["gamma_init_ratio"])
        engine_mod.ALNS_GAMMA_MIN_RATIO = float(params["gamma_min_ratio"])
        engine_mod.ALNS_GAMMA_MAX_RATIO = float(params["gamma_max_ratio"])
        engine_mod.ALNS_GAMMA_DECAY_ON_IMPROVEMENT = float(params["gamma_decay_on_improvement"])
        engine_mod.ALNS_GAMMA_GROWTH_ON_NO_IMPROVEMENT = float(params["gamma_growth_on_no_improvement"])
        engine_mod.ALNS_PHI = int(params["phi"])
        engine_mod.ALNS_PAIR_WEIGHT_RHO = float(params["pair_weight_rho"])
        engine_mod.ALNS_PAIR_WEIGHT_NONUSE_BETA = float(params["pair_nonuse_beta"])
        engine_mod.ALNS_PAIR_SELECTION_TAU = float(params["pair_selection_tau"])
        yield
    finally:
        for k, v in old.items():
            setattr(engine_mod, k, v)


def _run_one(path: Path, seed: int, params: Dict[str, float], num_iteracoes: int, use_3opt: bool) -> Tuple[float, float]:
    """Run one deterministic ALNS solve and return ``(best_cost, elapsed_seconds)``."""
    set_global_determinism(seed)
    with _patched_engine_constants(params):
        vrp = _build_instance(path)
        calc = CalculadorDeCustos(vrp)
        apoio = ApoioALNS(vrp, calc, {"gamma_base": DEFAULT_GAMMA_BASE})
        destr, constr = build_heuristics(vrp, calc, apoio)

        alns = ALNS(
            problema_vrp=vrp,
            calculador_de_costos=calc,
            heuristicas_destrutivas=destr,
            heuristicas_construtivas=constr,
            num_iteracoes=num_iteracoes,
            use_3opt=use_3opt,
            use_dqn=False,
            state_dim=engine_mod.ALNS_STATE_DIM_MAIN,
        )
        t0 = time.perf_counter()
        best_sol = alns.executar()
        elapsed = time.perf_counter() - t0
        return float(calc.calcular_custo_total(best_sol)), float(elapsed)


def _run_one_safe(instance_path: str, seed: int, params: Dict[str, float], num_iteracoes: int, use_3opt: bool) -> Dict[str, Any]:
    """Execute one ALNS run and return a serializable success/error payload."""
    try:
        cost, elapsed = _run_one(Path(instance_path), seed, params, num_iteracoes, use_3opt)
        return {"status": "ok", "cost": float(cost), "time_sec": float(elapsed)}
    except Exception as exc:
        return {"status": "error", "error": f"{exc.__class__.__name__}: {exc}"}


def _execute_pair_runs(
    pair_keys: List[Tuple[str, int]],
    params: Dict[str, float],
    num_iteracoes: int,
    use_3opt: bool,
    eval_workers: int,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Run all instance/seed pairs, optionally in parallel processes."""
    if eval_workers <= 1 or len(pair_keys) <= 1:
        results: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for inst_str, seed in pair_keys:
            results[(inst_str, seed)] = _run_one_safe(inst_str, seed, params, num_iteracoes, use_3opt)
        return results

    results = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=eval_workers, mp_context=ctx) as executor:
        futures = {
            executor.submit(_run_one_safe, inst_str, seed, params, num_iteracoes, use_3opt): (inst_str, seed)
            for inst_str, seed in pair_keys
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                results[key] = future.result()
            except Exception as exc:
                results[key] = {"status": "error", "error": f"{exc.__class__.__name__}: {exc}"}
    return results


def _sample_trial_params(trial: Any) -> Dict[str, float]:
    """Sample one Optuna trial configuration for ALNS hyperparameters."""
    gamma_min = trial.suggest_float("gamma_min_ratio", 0.02, 0.20)
    gamma_max = trial.suggest_float("gamma_max_ratio", max(0.25, gamma_min + 0.05), 0.80)
    return {
        "temp_init": trial.suggest_float("temp_init", 5.0, 300.0, log=True),
        "cooling": trial.suggest_float("cooling", 0.985, 0.9995),
        "iter_no_improvement_limit": trial.suggest_int("iter_no_improvement_limit", 30, 400),
        "reinit_rate": trial.suggest_float("reinit_rate", 0.05, 0.60),
        "gamma_init_ratio": trial.suggest_float("gamma_init_ratio", gamma_min, gamma_max),
        "gamma_min_ratio": gamma_min,
        "gamma_max_ratio": gamma_max,
        "gamma_decay_on_improvement": trial.suggest_float("gamma_decay_on_improvement", 0.80, 0.99),
        "gamma_growth_on_no_improvement": trial.suggest_float("gamma_growth_on_no_improvement", 1.01, 1.40),
        "phi": trial.suggest_int("phi", 20, 220),
        "pair_weight_rho": trial.suggest_float("pair_weight_rho", 0.50, 0.95),
        "pair_nonuse_beta": trial.suggest_float("pair_nonuse_beta", 0.00, 0.20),
        "pair_selection_tau": trial.suggest_float("pair_selection_tau", 0.20, 2.00),
    }


def _build_baseline(
    family: str,
    instances: Iterable[Path],
    seeds: List[int],
    baseline_params: Dict[str, float],
    num_iteracoes: int,
    use_3opt: bool,
    phase: str,
    eval_workers: int,
) -> Tuple[Dict[Tuple[str, int], Tuple[float, float]], List[Dict[str, Any]]]:
    """Run baseline configuration for all instance/seed pairs and log results."""
    baseline: Dict[Tuple[str, int], Tuple[float, float]] = {}
    rows: List[Dict[str, Any]] = []

    pair_keys = [(str(inst), seed) for inst in instances for seed in seeds]
    raw = _execute_pair_runs(
        pair_keys=pair_keys,
        params=baseline_params,
        num_iteracoes=num_iteracoes,
        use_3opt=use_3opt,
        eval_workers=eval_workers,
    )
    for inst_str, seed in pair_keys:
        row: Dict[str, Any] = {
            "family": family,
            "phase": phase,
            "instance": inst_str,
            "seed": seed,
            "status": "ok",
        }
        item = raw.get((inst_str, seed), {"status": "error", "error": "MissingResult"})
        if item.get("status") == "ok":
            cost = float(item["cost"])
            elapsed = float(item["time_sec"])
            baseline[(inst_str, seed)] = (cost, elapsed)
            row["cost"] = cost
            row["time_sec"] = elapsed
        else:
            row["status"] = "error"
            row["error"] = item.get("error", "UnknownError")
        rows.append(row)

    return baseline, rows


def _evaluate_params_on_pairs(
    family: str,
    phase: str,
    trial_number: int,
    params: Dict[str, float],
    pair_keys: List[Tuple[str, int]],
    baseline: Dict[Tuple[str, int], Tuple[float, float]],
    num_iteracoes: int,
    use_3opt: bool,
    eval_workers: int,
    time_weight: float,
    std_weight: float,
    failure_penalty: float,
) -> Tuple[float, Dict[str, float], List[Dict[str, Any]]]:
    """Evaluate one parameter set on fixed pairs and return metrics plus run rows."""
    rel_gaps: List[float] = []
    time_ratios: List[float] = []
    failures = 0
    run_rows: List[Dict[str, Any]] = []
    flat = _params_to_columns(params)

    raw = _execute_pair_runs(
        pair_keys=pair_keys,
        params=params,
        num_iteracoes=num_iteracoes,
        use_3opt=use_3opt,
        eval_workers=eval_workers,
    )

    for inst_str, seed in pair_keys:
        b_cost, b_time = baseline[(inst_str, seed)]
        row: Dict[str, Any] = {
            "family": family,
            "phase": phase,
            "trial": trial_number,
            "instance": inst_str,
            "seed": seed,
            "baseline_cost": b_cost,
            "baseline_time_sec": b_time,
            "status": "ok",
            **flat,
        }
        item = raw.get((inst_str, seed), {"status": "error", "error": "MissingResult"})
        if item.get("status") == "ok":
            c_cost = float(item["cost"])
            c_time = float(item["time_sec"])
            rel_gap = (c_cost - b_cost) / max(abs(b_cost), 1e-9)
            time_ratio = c_time / max(b_time, 1e-9)
            rel_gaps.append(rel_gap)
            time_ratios.append(time_ratio)
            row["cost"] = c_cost
            row["time_sec"] = c_time
            row["rel_gap"] = rel_gap
            row["time_ratio"] = time_ratio
        else:
            failures += 1
            row["status"] = "error"
            row["error"] = item.get("error", "UnknownError")
        run_rows.append(row)

    objective = _compute_objective(
        rel_gaps=rel_gaps,
        time_ratios=time_ratios,
        time_weight=time_weight,
        std_weight=std_weight,
        failures=failures,
        failure_penalty=failure_penalty,
    )
    metrics: Dict[str, float] = {
        "objective": objective,
        "mean_rel_gap": float(np.mean(rel_gaps)) if rel_gaps else float("nan"),
        "std_rel_gap": float(np.std(rel_gaps)) if rel_gaps else float("nan"),
        "mean_time_ratio": float(np.mean(time_ratios)) if time_ratios else float("nan"),
        "failures": float(failures),
        "n_runs": float(len(pair_keys)),
    }
    return objective, metrics, run_rows


def main() -> None:
    """Execute robust family-wise Optuna tuning and persist detailed artifacts."""
    args = _parse_args()
    try:
        import optuna
        from optuna.trial import TrialState
    except ImportError as exc:
        raise SystemExit("Optuna nao instalado. Rode: pip install optuna") from exc

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("alns_dqn.alns.engine").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    if not HEURISTICS_ENABLE_EXTENDED_DESTROYS or not HEURISTICS_ENABLE_EXTENDED_REPAIRS:
        logger.warning("Tuning rodando sem todas as heuristicas ativas. Verifique config.py.")
    logger.info("Modo de tuning selecionado: %s", args.mode)
    logger.info("Workers: eval_workers=%d, trial_workers=%d", args.eval_workers, args.trial_workers)
    if args.eval_workers > 1 and args.trial_workers > 1:
        logger.warning(
            "Paralelismo aninhado ativo (eval_workers x trial_workers). "
            "Se houver sobrecarga, reduza um dos dois."
        )

    if args.validation_ratio < 0.0 or args.validation_ratio >= 1.0:
        raise SystemExit("--validation-ratio deve estar no intervalo [0.0, 1.0).")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("Informe ao menos uma seed em --seeds.")

    families = _discover_families()
    selected_names = (
        list(families.keys())
        if args.families.lower() == "all"
        else [x.strip() for x in args.families.split(",") if x.strip()]
    )
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []

    for fam_name in selected_names:
        if fam_name not in families:
            logger.warning("Familia '%s' nao encontrada. Pulando.", fam_name)
            continue

        sampled_instances = _sample_instances(families[fam_name], args.max_instances_per_family, args.seed)
        train_instances, val_instances = _split_train_validation(sampled_instances, args.validation_ratio, args.seed)

        logger.info(
            "Familia '%s': %d instancias (treino=%d, validacao=%d).",
            fam_name,
            len(sampled_instances),
            len(train_instances),
            len(val_instances),
        )
        fam_dir = output_root / _safe_name(fam_name)
        fam_dir.mkdir(parents=True, exist_ok=True)

        baseline_params = _default_params()
        baseline_train, baseline_train_rows = _build_baseline(
            family=fam_name,
            instances=train_instances,
            seeds=seeds,
            baseline_params=baseline_params,
            num_iteracoes=args.num_iteracoes,
            use_3opt=args.use_3opt,
            phase="baseline_train",
            eval_workers=args.eval_workers,
        )
        _write_csv(
            fam_dir / "baseline_train.csv",
            baseline_train_rows,
            ["family", "phase", "instance", "seed", "status", "cost", "time_sec", "error"],
        )
        if not baseline_train:
            logger.warning("Familia '%s' sem pares validos no baseline de treino. Pulando.", fam_name)
            continue
        train_keys = sorted(baseline_train.keys())

        baseline_val: Dict[Tuple[str, int], Tuple[float, float]] = {}
        val_keys: List[Tuple[str, int]] = []
        if val_instances:
            baseline_val, baseline_val_rows = _build_baseline(
                family=fam_name,
                instances=val_instances,
                seeds=seeds,
                baseline_params=baseline_params,
                num_iteracoes=args.num_iteracoes,
                use_3opt=args.use_3opt,
                phase="baseline_validation",
                eval_workers=args.eval_workers,
            )
            _write_csv(
                fam_dir / "baseline_validation.csv",
                baseline_val_rows,
                ["family", "phase", "instance", "seed", "status", "cost", "time_sec", "error"],
            )
            val_keys = sorted(baseline_val.keys())
            if not val_keys:
                logger.warning("Familia '%s' sem pares validos no baseline de validacao.", fam_name)

        trial_run_rows: List[Dict[str, Any]] = []
        trial_summary_rows: List[Dict[str, Any]] = []

        def objective(trial: Any) -> float:
            """Evaluate one sampled parameter set against baseline pairs for this family."""
            params = _sample_trial_params(trial)
            flat = _params_to_columns(params)
            rel_gaps: List[float] = []
            time_ratios: List[float] = []
            failures = 0
            t0 = time.perf_counter()
            if args.eval_workers <= 1:
                for step, (inst_str, seed) in enumerate(train_keys, start=1):
                    b_cost, b_time = baseline_train[(inst_str, seed)]
                    run_row: Dict[str, Any] = {
                        "family": fam_name,
                        "phase": "train_trial",
                        "trial": trial.number,
                        "instance": inst_str,
                        "seed": seed,
                        "baseline_cost": b_cost,
                        "baseline_time_sec": b_time,
                        "status": "ok",
                        **flat,
                    }
                    try:
                        c_cost, c_time = _run_one(Path(inst_str), seed, params, args.num_iteracoes, args.use_3opt)
                        rel_gap = (c_cost - b_cost) / max(abs(b_cost), 1e-9)
                        time_ratio = c_time / max(b_time, 1e-9)
                        rel_gaps.append(rel_gap)
                        time_ratios.append(time_ratio)
                        run_row["cost"] = c_cost
                        run_row["time_sec"] = c_time
                        run_row["rel_gap"] = rel_gap
                        run_row["time_ratio"] = time_ratio
                    except Exception as exc:
                        failures += 1
                        run_row["status"] = "error"
                        run_row["error"] = f"{exc.__class__.__name__}: {exc}"

                    partial_score = _compute_objective(
                        rel_gaps=rel_gaps,
                        time_ratios=time_ratios,
                        time_weight=args.time_weight,
                        std_weight=args.std_weight,
                        failures=failures,
                        failure_penalty=args.failure_penalty,
                    )
                    run_row["objective_partial"] = partial_score
                    trial_run_rows.append(run_row)

                    trial.report(partial_score, step=step)
                    if trial.should_prune():
                        duration = time.perf_counter() - t0
                        trial_summary_rows.append(
                            {
                                "family": fam_name,
                                "trial": trial.number,
                                "status": "pruned",
                                "objective": partial_score,
                                "mean_rel_gap": float(np.mean(rel_gaps)) if rel_gaps else float("nan"),
                                "std_rel_gap": float(np.std(rel_gaps)) if rel_gaps else float("nan"),
                                "mean_time_ratio": float(np.mean(time_ratios)) if time_ratios else float("nan"),
                                "failures": failures,
                                "n_runs": step,
                                "duration_sec": duration,
                                **flat,
                            }
                        )
                        raise optuna.TrialPruned(f"Pruned at step={step}")
            else:
                raw = _execute_pair_runs(
                    pair_keys=train_keys,
                    params=params,
                    num_iteracoes=args.num_iteracoes,
                    use_3opt=args.use_3opt,
                    eval_workers=args.eval_workers,
                )
                for step, (inst_str, seed) in enumerate(train_keys, start=1):
                    b_cost, b_time = baseline_train[(inst_str, seed)]
                    run_row = {
                        "family": fam_name,
                        "phase": "train_trial",
                        "trial": trial.number,
                        "instance": inst_str,
                        "seed": seed,
                        "baseline_cost": b_cost,
                        "baseline_time_sec": b_time,
                        "status": "ok",
                        **flat,
                    }
                    item = raw.get((inst_str, seed), {"status": "error", "error": "MissingResult"})
                    if item.get("status") == "ok":
                        c_cost = float(item["cost"])
                        c_time = float(item["time_sec"])
                        rel_gap = (c_cost - b_cost) / max(abs(b_cost), 1e-9)
                        time_ratio = c_time / max(b_time, 1e-9)
                        rel_gaps.append(rel_gap)
                        time_ratios.append(time_ratio)
                        run_row["cost"] = c_cost
                        run_row["time_sec"] = c_time
                        run_row["rel_gap"] = rel_gap
                        run_row["time_ratio"] = time_ratio
                    else:
                        failures += 1
                        run_row["status"] = "error"
                        run_row["error"] = item.get("error", "UnknownError")

                    partial_score = _compute_objective(
                        rel_gaps=rel_gaps,
                        time_ratios=time_ratios,
                        time_weight=args.time_weight,
                        std_weight=args.std_weight,
                        failures=failures,
                        failure_penalty=args.failure_penalty,
                    )
                    run_row["objective_partial"] = partial_score
                    trial_run_rows.append(run_row)

            objective_value = _compute_objective(
                rel_gaps=rel_gaps,
                time_ratios=time_ratios,
                time_weight=args.time_weight,
                std_weight=args.std_weight,
                failures=failures,
                failure_penalty=args.failure_penalty,
            )
            duration = time.perf_counter() - t0

            trial.set_user_attr("mean_rel_gap", float(np.mean(rel_gaps)) if rel_gaps else float("nan"))
            trial.set_user_attr("std_rel_gap", float(np.std(rel_gaps)) if rel_gaps else float("nan"))
            trial.set_user_attr("mean_time_ratio", float(np.mean(time_ratios)) if time_ratios else float("nan"))
            trial.set_user_attr("failures", int(failures))
            trial.set_user_attr("n_runs", int(len(train_keys)))
            trial.set_user_attr("duration_sec", float(duration))

            trial_summary_rows.append(
                {
                    "family": fam_name,
                    "trial": trial.number,
                    "status": "complete",
                    "objective": objective_value,
                    "mean_rel_gap": float(np.mean(rel_gaps)) if rel_gaps else float("nan"),
                    "std_rel_gap": float(np.std(rel_gaps)) if rel_gaps else float("nan"),
                    "mean_time_ratio": float(np.mean(time_ratios)) if time_ratios else float("nan"),
                    "failures": failures,
                    "n_runs": len(train_keys),
                    "duration_sec": duration,
                    **flat,
                }
            )
            return objective_value

        if args.sampler == "random":
            sampler = optuna.samplers.RandomSampler(seed=args.seed)
        else:
            sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=args.n_startup_trials)

        pruner = optuna.pruners.MedianPruner(n_warmup_steps=max(0, args.pruner_warmup_steps))
        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            pruner=pruner,
            study_name=f"{args.study_prefix}_{_safe_name(fam_name)}",
        )
        study.optimize(
            objective,
            n_trials=args.n_trials,
            timeout=(args.timeout_sec or None),
            n_jobs=args.trial_workers,
            show_progress_bar=True,
        )

        _write_csv(
            fam_dir / "trial_runs.csv",
            trial_run_rows,
            [
                "family",
                "phase",
                "trial",
                "instance",
                "seed",
                "status",
                "cost",
                "time_sec",
                "baseline_cost",
                "baseline_time_sec",
                "rel_gap",
                "time_ratio",
                "objective_partial",
                "error",
            ],
        )
        _write_csv(
            fam_dir / "trial_summary.csv",
            trial_summary_rows,
            [
                "family",
                "trial",
                "status",
                "objective",
                "mean_rel_gap",
                "std_rel_gap",
                "mean_time_ratio",
                "failures",
                "n_runs",
                "duration_sec",
            ],
        )

        optuna_rows: List[Dict[str, Any]] = []
        for tr in study.trials:
            row: Dict[str, Any] = {
                "family": fam_name,
                "trial": tr.number,
                "state": tr.state.name,
                "objective": tr.value,
            }
            row.update(_params_to_columns(tr.params))
            row["ua_mean_rel_gap"] = tr.user_attrs.get("mean_rel_gap")
            row["ua_std_rel_gap"] = tr.user_attrs.get("std_rel_gap")
            row["ua_mean_time_ratio"] = tr.user_attrs.get("mean_time_ratio")
            row["ua_failures"] = tr.user_attrs.get("failures")
            row["ua_n_runs"] = tr.user_attrs.get("n_runs")
            row["ua_duration_sec"] = tr.user_attrs.get("duration_sec")
            optuna_rows.append(row)
        _write_csv(
            fam_dir / "optuna_trials.csv",
            optuna_rows,
            [
                "family",
                "trial",
                "state",
                "objective",
                "ua_mean_rel_gap",
                "ua_std_rel_gap",
                "ua_mean_time_ratio",
                "ua_failures",
                "ua_n_runs",
                "ua_duration_sec",
            ],
        )

        complete_trials = [t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None]
        if not complete_trials:
            logger.warning("Familia '%s' sem trials completos.", fam_name)
            continue

        complete_sorted = sorted(complete_trials, key=lambda t: float(t.value))
        top_k = max(1, min(args.top_k_report, len(complete_sorted)))
        top_trials = complete_sorted[:top_k]

        top_rows: List[Dict[str, Any]] = []
        val_summary_rows: List[Dict[str, Any]] = []
        val_run_rows: List[Dict[str, Any]] = []

        for rank, tr in enumerate(top_trials, start=1):
            base_row: Dict[str, Any] = {
                "family": fam_name,
                "rank": rank,
                "trial": tr.number,
                "train_objective": float(tr.value),
                "train_mean_rel_gap": tr.user_attrs.get("mean_rel_gap"),
                "train_std_rel_gap": tr.user_attrs.get("std_rel_gap"),
                "train_mean_time_ratio": tr.user_attrs.get("mean_time_ratio"),
                "train_failures": tr.user_attrs.get("failures"),
                "validation_objective": "",
            }
            base_row.update(_params_to_columns(tr.params))

            if val_keys:
                val_obj, val_metrics, runs = _evaluate_params_on_pairs(
                    family=fam_name,
                    phase="validation_topk",
                    trial_number=tr.number,
                    params=tr.params,
                    pair_keys=val_keys,
                    baseline=baseline_val,
                    num_iteracoes=args.num_iteracoes,
                    use_3opt=args.use_3opt,
                    eval_workers=args.eval_workers,
                    time_weight=args.time_weight,
                    std_weight=args.std_weight,
                    failure_penalty=args.failure_penalty,
                )
                base_row["validation_objective"] = val_obj
                val_summary = {
                    "family": fam_name,
                    "rank": rank,
                    "trial": tr.number,
                    "validation_objective": val_obj,
                    "validation_mean_rel_gap": val_metrics["mean_rel_gap"],
                    "validation_std_rel_gap": val_metrics["std_rel_gap"],
                    "validation_mean_time_ratio": val_metrics["mean_time_ratio"],
                    "validation_failures": int(val_metrics["failures"]),
                    "validation_n_runs": int(val_metrics["n_runs"]),
                }
                val_summary.update(_params_to_columns(tr.params))
                val_summary_rows.append(val_summary)
                val_run_rows.extend(runs)

            top_rows.append(base_row)

        _write_csv(
            fam_dir / "top_configs.csv",
            top_rows,
            [
                "family",
                "rank",
                "trial",
                "train_objective",
                "validation_objective",
                "train_mean_rel_gap",
                "train_std_rel_gap",
                "train_mean_time_ratio",
                "train_failures",
            ],
        )
        _write_csv(
            fam_dir / "validation_topk_summary.csv",
            val_summary_rows,
            [
                "family",
                "rank",
                "trial",
                "validation_objective",
                "validation_mean_rel_gap",
                "validation_std_rel_gap",
                "validation_mean_time_ratio",
                "validation_failures",
                "validation_n_runs",
            ],
        )
        _write_csv(
            fam_dir / "validation_topk_runs.csv",
            val_run_rows,
            [
                "family",
                "phase",
                "trial",
                "instance",
                "seed",
                "status",
                "cost",
                "time_sec",
                "baseline_cost",
                "baseline_time_sec",
                "rel_gap",
                "time_ratio",
                "error",
            ],
        )

        trial_by_number = {t.number: t for t in complete_sorted}
        best_train_trial = complete_sorted[0]
        selection_mode = "train_objective"
        selected_trial = best_train_trial
        selected_validation_obj: float | None = None

        if val_summary_rows:
            best_val = min(val_summary_rows, key=lambda r: float(r["validation_objective"]))
            selected_trial = trial_by_number[int(best_val["trial"])]
            selected_validation_obj = float(best_val["validation_objective"])
            selection_mode = "validation_topk"

        best_payload: Dict[str, Any] = {
            "family": fam_name,
            "selection_mode": selection_mode,
            "best_trial": int(selected_trial.number),
            "best_train_objective": float(selected_trial.value),
            "best_validation_objective": selected_validation_obj,
            "best_params": selected_trial.params,
            "n_trials_requested": int(args.n_trials),
            "n_trials_total": int(len(study.trials)),
            "n_trials_complete": int(len(complete_sorted)),
            "instances_sampled": [str(p) for p in sampled_instances],
            "instances_train": [str(p) for p in train_instances],
            "instances_validation": [str(p) for p in val_instances],
            "seeds": seeds,
            "num_iteracoes": int(args.num_iteracoes),
            "use_3opt": bool(args.use_3opt),
            "eval_workers": int(args.eval_workers),
            "trial_workers": int(args.trial_workers),
            "time_weight": float(args.time_weight),
            "std_weight": float(args.std_weight),
            "failure_penalty": float(args.failure_penalty),
            "top_k_report": int(top_k),
            "top_configs": top_rows,
            "artifacts": {
                "baseline_train_csv": str((fam_dir / "baseline_train.csv").resolve()),
                "baseline_validation_csv": str((fam_dir / "baseline_validation.csv").resolve()) if val_instances else "",
                "trial_runs_csv": str((fam_dir / "trial_runs.csv").resolve()),
                "trial_summary_csv": str((fam_dir / "trial_summary.csv").resolve()),
                "optuna_trials_csv": str((fam_dir / "optuna_trials.csv").resolve()),
                "top_configs_csv": str((fam_dir / "top_configs.csv").resolve()),
                "validation_topk_summary_csv": str((fam_dir / "validation_topk_summary.csv").resolve()),
                "validation_topk_runs_csv": str((fam_dir / "validation_topk_runs.csv").resolve()),
            },
        }
        (fam_dir / "best_config.json").write_text(json.dumps(best_payload, indent=2), encoding="utf-8")
        summary[fam_name] = best_payload
        summary_rows.append(
            {
                "family": fam_name,
                "selection_mode": selection_mode,
                "best_trial": int(selected_trial.number),
                "best_train_objective": float(selected_trial.value),
                "best_validation_objective": selected_validation_obj,
                "n_trials_total": int(len(study.trials)),
                "n_trials_complete": int(len(complete_sorted)),
                "train_instances": len(train_instances),
                "validation_instances": len(val_instances),
                "seeds": ",".join(str(s) for s in seeds),
                "eval_workers": int(args.eval_workers),
                "trial_workers": int(args.trial_workers),
            }
        )

    (output_root / "tuning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_csv(
        output_root / "tuning_summary.csv",
        summary_rows,
        [
            "family",
            "selection_mode",
            "best_trial",
            "best_train_objective",
            "best_validation_objective",
            "n_trials_total",
            "n_trials_complete",
            "train_instances",
            "validation_instances",
            "seeds",
            "eval_workers",
            "trial_workers",
        ],
    )
    print(f"Tuning finalizado. Artefatos em: {output_root}")


if __name__ == "__main__":
    main()
