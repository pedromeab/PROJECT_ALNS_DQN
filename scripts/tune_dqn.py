
from __future__ import annotations

"""Tune DQN hyperparameters for ALNS and export robust comparison artifacts."""

import argparse
import csv
import json
import logging
import multiprocessing as mp
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alns_dqn.alns.engine import ALNS, ApoioALNS
from alns_dqn.config import (
    ALNS_NUM_ITERACOES_MAIN,
    ALNS_STATE_DIM_DQN,
    ALNS_STATE_DIM_MAIN,
    DEFAULT_CAPACIDADE_VEICULO,
    DEFAULT_GAMMA_BASE,
    DEFAULT_PRECOMPUTE_KNN,
    DEFAULT_TEMPO_MAXIMO_ROTA,
    DQN_TRAINER_BATCH_SIZE,
    DQN_TRAINER_BUFFER_CAPACITY,
    DQN_TRAINER_GAMMA,
    DQN_TRAINER_MAX_GRAD_NORM,
    DQN_TRAINER_OPTIMIZER_LR,
    DQN_TRAINER_TARGET_UPDATE_FREQ,
    DQN_TRAINER_TAU,
    HEURISTICS_ENABLE_EXTENDED_DESTROYS,
    HEURISTICS_ENABLE_EXTENDED_REPAIRS,
    INSTANCIAS_GERAIS_DIR,
    INSTANCIAS_SOLOMON_DIR,
    RESULTS_DIR,
    TRAIN_EPSILON_DECAY,
    TRAIN_EPSILON_FINAL,
    TRAIN_EPSILON_START,
    TRAIN_MAX_STEPS_PER_EPISODE,
    TRAIN_NUM_EPISODIOS,
)
from alns_dqn.core.costs import CalculadorDeCustos
from alns_dqn.core.vrp_instance import VRP_instance
from alns_dqn.factory.heuristics_factory import build_heuristics
from alns_dqn.io.instance_reader import ler_instancia_arquivo
from alns_dqn.rl.dqn import DQNTester, DQNTrainer
from alns_dqn.seeds import set_global_determinism, set_performance_mode

logger = logging.getLogger("tune_dqn")

PRESETS = {
    "fast": {
        "families": "E",
        "n_trials": 6,
        "max_instances_per_family": 2,
        "validation_ratio": 0.25,
        "seeds": "42",
        "num_iteracoes_eval": 60,
        "use_3opt": False,
        "sampler": "random",
        "n_startup_trials": 3,
        "pruner_warmup_steps": 2,
        "top_k_report": 2,
        "timeout_sec": 1800,
        "eval_workers": 1,
        "train_instances_per_trial": 1,
        "eval_pairs_per_trial": 4,
        "train_episodes_min": 120,
        "train_episodes_max": 420,
        "train_steps_min": 10,
        "train_steps_max": 20,
        "seed_mode": "performance",
        "omp_threads": 0,
        "quiet_runs": True,
    },
    "medium": {
        "families": "E,Solomon,B,F,Set A",
        "n_trials": 20,
        "max_instances_per_family": 4,
        "validation_ratio": 0.25,
        "seeds": "42,43",
        "num_iteracoes_eval": 120,
        "use_3opt": False,
        "sampler": "tpe",
        "n_startup_trials": 8,
        "pruner_warmup_steps": 6,
        "top_k_report": 5,
        "timeout_sec": 10800,
        "eval_workers": 3,
        "train_instances_per_trial": 2,
        "eval_pairs_per_trial": 0,
        "train_episodes_min": 240,
        "train_episodes_max": 1200,
        "train_steps_min": 12,
        "train_steps_max": 30,
        "seed_mode": "performance",
        "omp_threads": 0,
        "quiet_runs": True,
    },
    "full": {
        "families": "all",
        "n_trials": 60,
        "max_instances_per_family": 8,
        "validation_ratio": 0.30,
        "seeds": "42,43,44",
        "num_iteracoes_eval": 250,
        "use_3opt": True,
        "sampler": "tpe",
        "n_startup_trials": 15,
        "pruner_warmup_steps": 10,
        "top_k_report": 10,
        "timeout_sec": 0,
        "eval_workers": 4,
        "train_instances_per_trial": 0,
        "eval_pairs_per_trial": 0,
        "train_episodes_min": 600,
        "train_episodes_max": 2800,
        "train_steps_min": 15,
        "train_steps_max": 40,
        "seed_mode": "performance",
        "omp_threads": 0,
        "quiet_runs": True,
    },
}


def _explicit_dests(parser):
    """Identifica argumentos que foram fornecidos explicitamente na linha de comando."""
    flags = set()
    for t in sys.argv[1:]:
        if not t.startswith("--"):
            continue
        flags.add(t.split("=", 1)[0])
    dests = set()
    for a in parser._actions:
        if any(o in flags for o in a.option_strings):
            dests.add(a.dest)
    return dests


def _apply_preset(args, parser):
    """Aplica presets de configuracao sem sobrescrever argumentos explicitos."""
    if args.mode == "custom":
        return args
    preset = PRESETS[args.mode]
    explicit = _explicit_dests(parser)
    for k, v in preset.items():
        if k not in explicit:
            setattr(args, k, v)
    return args


def _resolve_worker_count(requested):
    """Resolve a quantidade efetiva de workers a partir da opcao informada."""
    if int(requested) <= 0:
        cpu = os.cpu_count() or 2
        return max(1, cpu - 1)
    return max(1, int(requested))


def parse_args():
    """Define e interpreta os argumentos de linha de comando do script."""
    p = argparse.ArgumentParser(description="Tune DQN hyperparameters with Optuna.")
    p.add_argument("--mode", choices=["custom", "fast", "medium", "full"], default="custom")
    p.add_argument("--families", default="all")
    p.add_argument("--n-trials", type=int, default=30)
    p.add_argument("--timeout-sec", type=int, default=0)
    p.add_argument("--max-instances-per-family", type=int, default=6)
    p.add_argument("--validation-ratio", type=float, default=0.30)
    p.add_argument("--seeds", default="42,43")
    p.add_argument("--num-iteracoes-eval", type=int, default=ALNS_NUM_ITERACOES_MAIN)
    p.add_argument("--use-3opt", action="store_true")
    p.add_argument("--train-instances-per-trial", type=int, default=0)
    p.add_argument("--eval-pairs-per-trial", type=int, default=0)
    p.add_argument("--train-episodes-min", type=int, default=200)
    p.add_argument("--train-episodes-max", type=int, default=1200)
    p.add_argument("--train-steps-min", type=int, default=12)
    p.add_argument("--train-steps-max", type=int, default=35)
    p.add_argument("--time-weight", type=float, default=0.05)
    p.add_argument("--std-weight", type=float, default=0.10)
    p.add_argument("--train-time-weight", type=float, default=0.05)
    p.add_argument("--failure-penalty", type=float, default=10.0)
    p.add_argument("--sampler", choices=["random", "tpe"], default="tpe")
    p.add_argument("--n-startup-trials", type=int, default=10)
    p.add_argument("--pruner-warmup-steps", type=int, default=5)
    p.add_argument("--top-k-report", type=int, default=8)
    p.add_argument("--eval-workers", type=int, default=1)
    p.add_argument("--seed-mode", choices=["deterministic", "performance"], default="performance")
    p.add_argument(
        "--omp-threads",
        type=int,
        default=0,
        help="OMP/MKL/Torch threads. <=0 uses auto(cpu_count-1).",
    )
    p.add_argument("--output-dir", default=str(RESULTS_DIR / "results_tuning_dqn"))
    p.add_argument("--study-prefix", default="dqn_tune")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--respect-config-heuristics", action="store_true")
    p.add_argument("--quiet-runs", action="store_true")
    args = p.parse_args()
    args = _apply_preset(args, p)
    args.eval_workers = _resolve_worker_count(args.eval_workers)
    if int(args.omp_threads) <= 0:
        cpu = os.cpu_count() or 2
        args.omp_threads = max(1, cpu // max(1, int(args.eval_workers)))
    return args


def safe_name(name: str) -> str:
    """Normaliza um nome para uso seguro em caminhos de arquivo."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "family"


def discover_families():
    """Descobre familias de instancias disponiveis nas pastas Solomon e gerais."""
    fams = {}
    if INSTANCIAS_SOLOMON_DIR.exists():
        sol = sorted(p for p in INSTANCIAS_SOLOMON_DIR.rglob("*.txt") if p.is_file())
        if sol:
            fams["Solomon"] = sol
    if INSTANCIAS_GERAIS_DIR.exists():
        for ch in sorted(INSTANCIAS_GERAIS_DIR.iterdir()):
            if not ch.is_dir():
                continue
            files = sorted(p for p in ch.rglob("*") if p.is_file() and p.suffix.lower() in {".vrp", ".txt"})
            if files:
                fams[ch.name] = files
    return fams


def sample_paths(paths, max_n, seed):
    """Amostra paths de forma reprodutivel para treino ou avaliacao."""
    if max_n <= 0 or len(paths) <= max_n:
        return list(paths)
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(paths)), max_n))
    return [paths[i] for i in idx]


def split_train_val(paths, val_ratio, seed):
    """Divide train val em subconjuntos usados pelo experimento."""
    if len(paths) < 2 or val_ratio <= 0:
        return list(paths), []
    n_val = max(1, min(len(paths) - 1, int(round(len(paths) * val_ratio))))
    rng = random.Random(seed)
    vidx = set(rng.sample(range(len(paths)), n_val))
    train = [p for i, p in enumerate(paths) if i not in vidx]
    val = [p for i, p in enumerate(paths) if i in vidx]
    return train, val


def sample_pairs(pairs, max_n, seed):
    """Amostra pairs de forma reprodutivel para treino ou avaliacao."""
    if max_n <= 0 or len(pairs) <= max_n:
        return list(pairs)
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(pairs)), max_n))
    return [pairs[i] for i in idx]


def write_csv(path: Path, rows, pref=None):
    """Grava linhas tabulares em CSV preservando uma ordem estavel de colunas."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pref = pref or []
    keys = set(pref)
    for r in rows:
        keys.update(r.keys())
    if not keys:
        path.write_text("", encoding="utf-8")
        return
    extra = sorted(k for k in keys if k not in pref)
    cols = pref + extra
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})

@contextmanager
def quiet_stdio(enabled):
    """Suprime stdout/stderr de execucoes ruidosas quando solicitado."""
    if not enabled:
        yield
        return
    with open(os.devnull, "w", encoding="utf-8") as dn:
        with redirect_stdout(dn), redirect_stderr(dn):
            yield


def apply_seed_runtime(seed, seed_mode, omp_threads):
    """Apply deterministic or performance runtime mode for one run context."""
    if str(seed_mode).lower() == "performance":
        set_performance_mode(seed=int(seed), omp_num_threads=int(omp_threads))
    else:
        threads = 1 if int(omp_threads) <= 0 else int(omp_threads)
        set_global_determinism(seed=int(seed), deterministic=True, omp_num_threads=threads)


def build_instance(path: Path):
    """Constroi instance usado no fluxo experimental."""
    d = ler_instancia_arquivo(str(path))
    vrp = VRP_instance(
        num_clientes=len(d["ids_clientes"]),
        num_depositos=len(d["ids_depositos"]),
        capacidade_veiculo=int(d.get("capacidade_veiculo", DEFAULT_CAPACIDADE_VEICULO)),
        posicoes_clientes=d["posicoes_clientes"],
        demandas=d["demandas"],
        janelas_tempo=d["janelas_tempo"],
        tempos_servico=d["tempos_servico"],
        posicoes_depositos=d["posicoes_depositos"],
        ids_clientes=d["ids_clientes"],
        ids_depositos=d["ids_depositos"],
        tempo_maximo_rota=float(d.get("tempo_maximo_rota", DEFAULT_TEMPO_MAXIMO_ROTA)),
        distancias_override=d.get("distancias_override"),
    )
    vrp.precompute_knn(k=DEFAULT_PRECOMPUTE_KNN)
    return vrp


def build_env(path: Path, num_iter, use_3opt, use_dqn, force_all, trainer=None):
    """Constroi env usado no fluxo experimental."""
    vrp = build_instance(path)
    calc = CalculadorDeCustos(vrp)
    apoio = ApoioALNS(vrp, calc, {"gamma_base": DEFAULT_GAMMA_BASE})
    if force_all:
        d, c = build_heuristics(vrp, calc, apoio, enable_extended_destroys=True, enable_extended_repairs=True)
    else:
        d, c = build_heuristics(vrp, calc, apoio)
    st_dim = ALNS_STATE_DIM_DQN if use_dqn else ALNS_STATE_DIM_MAIN
    env = ALNS(vrp, calc, d, c, num_iteracoes=num_iter, use_3opt=use_3opt, use_dqn=False, state_dim=st_dim, action_dim=len(d) * len(c))
    info = {"destroy_count": len(d), "repair_count": len(c), "action_dim": len(d) * len(c), "state_dim": int(env.state_dim)}
    if use_dqn:
        if trainer is None:
            raise ValueError("trainer required with use_dqn=True")
        if str(getattr(trainer, "policy_mode", "pair")) == "two_head":
            if int(getattr(trainer, "num_destroy_ops", -1)) != int(info["destroy_count"]) or int(
                getattr(trainer, "num_repair_ops", -1)
            ) != int(info["repair_count"]):
                raise ValueError(
                    "action mismatch two_head "
                    f"trainer=({trainer.num_destroy_ops},{trainer.num_repair_ops}) "
                    f"env=({info['destroy_count']},{info['repair_count']})"
                )
        elif int(trainer.action_dim) != int(info["action_dim"]):
            raise ValueError(f"action mismatch trainer={trainer.action_dim} env={info['action_dim']}")
        env.use_dqn = True
        env.dqn_trainer = trainer
        env.dqn_tester = DQNTester(trainer)
    return env, calc, info


def build_trainer(params, state_dim, action_dim, destroy_count, repair_count):
    """Constroi trainer usado no fluxo experimental."""
    tr = DQNTrainer(
        state_dim=state_dim,
        action_dim=action_dim,
        gamma=float(params["gamma"]),
        buffer_capacity=int(params["buffer_capacity"]),
        batch_size=int(params["batch_size"]),
        target_update_freq=int(params["target_update_freq"]),
        num_destroy_ops=int(destroy_count),
        num_repair_ops=int(repair_count),
    )
    lr = float(params["optimizer_lr"])
    for g in tr.optimizer.param_groups:
        g["lr"] = lr
    tr.tau = float(params["tau"])
    tr.max_grad_norm = float(params["max_grad_norm"])
    return tr


def run_baseline(
    inst_path,
    seed,
    num_iter,
    use_3opt,
    force_all,
    quiet,
    seed_mode="deterministic",
    omp_threads=1,
):
    """Executa baseline e devolve metricas estruturadas."""
    apply_seed_runtime(seed=seed, seed_mode=seed_mode, omp_threads=omp_threads)
    t0 = time.perf_counter()
    env, calc, info = build_env(Path(inst_path), num_iter, use_3opt, False, force_all)
    with quiet_stdio(quiet):
        sol = env.executar()
    return float(calc.calcular_custo_total(sol)), float(time.perf_counter() - t0), info


def build_baseline(family, instances, seeds, args, force_all, phase, progress_callback=None):
    """Constroi baseline usado no fluxo experimental."""
    base = {}
    rows = []
    info_ref = {"destroy_count": 0, "repair_count": 0, "action_dim": 0, "state_dim": 0}
    pair_keys = [(str(inst), int(seed)) for inst in instances for seed in seeds]
    total_pairs = len(pair_keys)

    def _notify_progress(done, inst, seed, item):
        """Registra progresso parcial de uma etapa longa de avaliacao."""
        if progress_callback is None:
            return
        try:
            progress_callback(int(done), int(total_pairs), str(inst), int(seed), dict(item))
        except Exception:
            # Progress reporting must never interfere with baseline computation.
            pass

    if args.eval_workers <= 1 or len(pair_keys) <= 1:
        raw = {}
        done = 0
        for inst, seed in pair_keys:
            item = _run_baseline_safe(
                inst_path=inst,
                seed=seed,
                num_iter=args.num_iteracoes_eval,
                use_3opt=args.use_3opt,
                force_all=force_all,
                quiet=args.quiet_runs,
                seed_mode=args.seed_mode,
                omp_threads=args.omp_threads,
            )
            raw[(inst, seed)] = item
            done += 1
            _notify_progress(done, inst, seed, item)
    else:
        raw = {}
        done = 0
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.eval_workers, mp_context=ctx) as ex:
            fut = {
                ex.submit(
                    _run_baseline_safe,
                    inst,
                    seed,
                    int(args.num_iteracoes_eval),
                    bool(args.use_3opt),
                    bool(force_all),
                    bool(args.quiet_runs),
                    str(args.seed_mode),
                    int(args.omp_threads),
                ): (inst, seed)
                for inst, seed in pair_keys
            }
            for f in as_completed(fut):
                key = fut[f]
                try:
                    raw[key] = f.result()
                except Exception as e:
                    raw[key] = {"status": "error", "error": f"{e.__class__.__name__}: {e}"}
                done += 1
                _notify_progress(done, key[0], key[1], raw[key])

    for inst, seed in pair_keys:
        row = {"family": family, "phase": phase, "instance": str(inst), "seed": int(seed), "status": "ok"}
        item = raw.get((inst, seed), {"status": "error", "error": "MissingResult"})
        if item.get("status") == "ok":
            cost = float(item["cost"])
            tsec = float(item["time_sec"])
            info = {
                "destroy_count": int(item.get("destroy_count", 0)),
                "repair_count": int(item.get("repair_count", 0)),
                "action_dim": int(item.get("action_dim", 0)),
                "state_dim": int(item.get("state_dim", 0)),
            }
            base[(inst, seed)] = (cost, tsec)
            row.update({"cost": cost, "time_sec": tsec, **info})
            if info_ref["action_dim"] == 0:
                info_ref = dict(info)
        else:
            row["status"] = "error"
            row["error"] = item.get("error", "UnknownError")
        rows.append(row)
    return base, rows, info_ref


def train_trainer(trainer, train_instances, params, args, force_all, seed_base):
    """Treina um DQN candidato nas instancias selecionadas para o trial."""
    if not train_instances:
        raise ValueError("sem instancias de treino")
    ep_total = max(1, int(params["train_episodes_total"]))
    ep_per_inst = max(1, int(round(ep_total / len(train_instances))))
    max_steps = max(1, int(params["train_max_steps"]))
    eps_start = float(params["epsilon_start"])
    eps_final = float(params["epsilon_final"])
    eps_decay = float(params["epsilon_decay"])
    t0 = time.perf_counter()
    last = {}
    adim = trainer.action_dim
    sdim = trainer.state_dim
    for i, inst in enumerate(train_instances):
        apply_seed_runtime(
            seed=seed_base + i * 10007,
            seed_mode=args.seed_mode,
            omp_threads=args.omp_threads,
        )
        env, _, info = build_env(inst, args.num_iteracoes_eval, args.use_3opt, True, force_all, trainer=trainer)
        adim, sdim = info["action_dim"], info["state_dim"]
        with quiet_stdio(args.quiet_runs):
            logs = trainer.treinar_com_ambiente(
                env=env,
                num_episodios=ep_per_inst,
                max_steps_per_episode=max_steps,
                epsilon_start=eps_start,
                epsilon_final=eps_final,
                epsilon_decay=eps_decay,
                log_csv=None,
                log_every=max(ep_per_inst + 1, 10**9),
            )
        if logs:
            last = logs[-1]
    return {
        "train_time_sec": float(time.perf_counter() - t0),
        "episodes_total": int(ep_per_inst * len(train_instances)),
        "episodes_per_instance": int(ep_per_inst),
        "train_instances_used": int(len(train_instances)),
        "action_dim": int(adim),
        "state_dim": int(sdim),
        "last_total_reward": float(last.get("total_reward", 0.0)) if last else "",
        "last_best_ep_cost": float(last.get("best_ep_cost", 0.0)) if last else "",
        "last_final_step_cost": float(last.get("final_step_cost", 0.0)) if last else "",
        "last_avg_loss": float(last.get("avg_loss", 0.0)) if last else "",
    }


def run_eval_pair(
    inst_path,
    seed,
    trainer,
    args,
    force_all,
    seed_mode="deterministic",
    omp_threads=1,
):
    """Executa eval pair e devolve metricas estruturadas."""
    apply_seed_runtime(seed=seed, seed_mode=seed_mode, omp_threads=omp_threads)
    t0 = time.perf_counter()
    env, calc, _ = build_env(Path(inst_path), args.num_iteracoes_eval, args.use_3opt, True, force_all, trainer=trainer)
    env.set_modo_treino(False, fix_gamma=None, sem_SA=False)
    with quiet_stdio(args.quiet_runs):
        sol = env.executar()
    return float(calc.calcular_custo_total(sol)), float(time.perf_counter() - t0)


def _run_baseline_safe(
    inst_path,
    seed,
    num_iter,
    use_3opt,
    force_all,
    quiet,
    seed_mode,
    omp_threads,
):
    """Executa baseline safe e devolve metricas estruturadas."""
    try:
        cost, tsec, info = run_baseline(
            inst_path=inst_path,
            seed=seed,
            num_iter=num_iter,
            use_3opt=use_3opt,
            force_all=force_all,
            quiet=quiet,
            seed_mode=seed_mode,
            omp_threads=omp_threads,
        )
        return {"status": "ok", "cost": float(cost), "time_sec": float(tsec), **info}
    except Exception as e:
        return {"status": "error", "error": f"{e.__class__.__name__}: {e}"}


def _run_eval_pair_model_safe(
    inst_path,
    seed,
    model_path,
    params,
    action_dim,
    state_dim,
    destroy_count,
    repair_count,
    num_iteracoes_eval,
    use_3opt,
    force_all,
    quiet,
    seed_mode,
    omp_threads,
):
    """Executa eval pair model safe e devolve metricas estruturadas."""
    try:
        tr = build_trainer(
            params,
            int(state_dim),
            int(action_dim),
            int(destroy_count),
            int(repair_count),
        )
        tr.carregar_modelo(str(model_path))
        args_local = SimpleNamespace(
            num_iteracoes_eval=int(num_iteracoes_eval),
            use_3opt=bool(use_3opt),
            quiet_runs=bool(quiet),
        )
        cost, tsec = run_eval_pair(
            inst_path=inst_path,
            seed=seed,
            trainer=tr,
            args=args_local,
            force_all=force_all,
            seed_mode=seed_mode,
            omp_threads=omp_threads,
        )
        return {"status": "ok", "cost": float(cost), "time_sec": float(tsec)}
    except Exception as e:
        return {"status": "error", "error": f"{e.__class__.__name__}: {e}"}


def _execute_eval_pairs_model(
    pairs,
    model_path,
    params,
    action_dim,
    state_dim,
    destroy_count,
    repair_count,
    args,
    force_all,
):
    """Evaluate (instance, seed) pairs with one model, optionally in parallel."""
    if args.eval_workers <= 1 or len(pairs) <= 1:
        tr = build_trainer(
            params,
            int(state_dim),
            int(action_dim),
            int(destroy_count),
            int(repair_count),
        )
        tr.carregar_modelo(str(model_path))
        out = {}
        for inst, seed in pairs:
            try:
                c, t = run_eval_pair(
                    inst_path=inst,
                    seed=seed,
                    trainer=tr,
                    args=args,
                    force_all=force_all,
                    seed_mode=args.seed_mode,
                    omp_threads=args.omp_threads,
                )
                out[(inst, seed)] = {"status": "ok", "cost": float(c), "time_sec": float(t)}
            except Exception as e:
                out[(inst, seed)] = {"status": "error", "error": f"{e.__class__.__name__}: {e}"}
        return out

    out = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.eval_workers, mp_context=ctx) as ex:
        fut = {
            ex.submit(
                _run_eval_pair_model_safe,
                inst,
                seed,
                str(model_path),
                params,
                int(action_dim),
                int(state_dim),
                int(destroy_count),
                int(repair_count),
                int(args.num_iteracoes_eval),
                bool(args.use_3opt),
                bool(force_all),
                bool(args.quiet_runs),
                str(args.seed_mode),
                int(args.omp_threads),
            ): (inst, seed)
            for inst, seed in pairs
        }
        for f in as_completed(fut):
            key = fut[f]
            try:
                out[key] = f.result()
            except Exception as e:
                out[key] = {"status": "error", "error": f"{e.__class__.__name__}: {e}"}
    return out


def compute_obj(rel_gaps, time_ratios, train_time_ratio, args, failures):
    """Calcula obj a partir das metricas coletadas."""
    if not rel_gaps:
        return 1e9 + failures * float(args.failure_penalty)
    return (
        float(np.mean(rel_gaps))
        + float(args.time_weight) * float(np.mean(time_ratios))
        + float(args.std_weight) * float(np.std(rel_gaps))
        + float(args.train_time_weight) * float(train_time_ratio)
        + failures * float(args.failure_penalty)
    )


def params_to_cols(params):
    """Converte parametros do trial em colunas planas para CSV."""
    return {f"param_{k}": params.get(k) for k in sorted(params.keys())}


def default_params():
    """Retorna a configuracao DQN padrao usada como ponto de referencia."""
    return {
        "optimizer_lr": float(DQN_TRAINER_OPTIMIZER_LR),
        "gamma": float(DQN_TRAINER_GAMMA),
        "buffer_capacity": int(DQN_TRAINER_BUFFER_CAPACITY),
        "batch_size": int(DQN_TRAINER_BATCH_SIZE),
        "target_update_freq": int(DQN_TRAINER_TARGET_UPDATE_FREQ),
        "tau": float(DQN_TRAINER_TAU),
        "max_grad_norm": float(DQN_TRAINER_MAX_GRAD_NORM),
        "epsilon_start": float(TRAIN_EPSILON_START),
        "epsilon_final": float(TRAIN_EPSILON_FINAL),
        "epsilon_decay": float(TRAIN_EPSILON_DECAY),
        "train_episodes_total": int(min(1500, TRAIN_NUM_EPISODIOS)),
        "train_max_steps": int(TRAIN_MAX_STEPS_PER_EPISODE),
    }


def sample_params(trial, args):
    """Amostra params de forma reprodutivel para treino ou avaliacao."""
    ef = trial.suggest_float("epsilon_final", 0.01, 0.15)
    es = trial.suggest_float("epsilon_start", max(0.60, ef + 0.05), 1.00)
    emin = max(20, int(args.train_episodes_min))
    emax = max(emin, int(args.train_episodes_max))
    smin = max(2, int(args.train_steps_min))
    smax = max(smin, int(args.train_steps_max))
    return {
        "optimizer_lr": trial.suggest_float("optimizer_lr", 1e-5, 5e-3, log=True),
        "gamma": trial.suggest_float("gamma", 0.90, 0.999),
        "buffer_capacity": trial.suggest_categorical("buffer_capacity", [5000, 10000, 20000, 50000]),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 96, 128]),
        "target_update_freq": trial.suggest_int("target_update_freq", 50, 500),
        "tau": trial.suggest_float("tau", 1e-3, 2e-2, log=True),
        "max_grad_norm": trial.suggest_float("max_grad_norm", 2.0, 20.0),
        "epsilon_start": es,
        "epsilon_final": ef,
        "epsilon_decay": trial.suggest_float("epsilon_decay", 0.985, 0.9998),
        "train_episodes_total": trial.suggest_int("train_episodes_total", emin, emax),
        "train_max_steps": trial.suggest_int("train_max_steps", smin, smax),
    }


def eval_saved_model(
    family,
    phase,
    trial_no,
    model_path,
    params,
    pairs,
    baseline,
    args,
    force_all,
    train_time_ratio,
    adim,
    sdim,
    destroy_count,
    repair_count,
):
    """Avalia saved model e agrega as metricas resultantes."""
    rel_gaps, time_ratios, failures, rows = [], [], 0, []
    flat = params_to_cols(params)
    eval_raw = _execute_eval_pairs_model(
        pairs=pairs,
        model_path=model_path,
        params=params,
        action_dim=int(adim),
        state_dim=int(sdim),
        destroy_count=int(destroy_count),
        repair_count=int(repair_count),
        args=args,
        force_all=force_all,
    )
    for inst, seed in pairs:
        bcost, btime = baseline[(inst, seed)]
        row = {
            "family": family,
            "phase": phase,
            "trial": trial_no,
            "instance": inst,
            "seed": seed,
            "baseline_cost": bcost,
            "baseline_time_sec": btime,
            "status": "ok",
            **flat,
        }
        item = eval_raw.get((inst, seed), {"status": "error", "error": "MissingResult"})
        if item.get("status") == "ok":
            ccost = float(item["cost"])
            ctime = float(item["time_sec"])
            rg = (ccost - bcost) / max(abs(bcost), 1e-9)
            trt = ctime / max(btime, 1e-9)
            rel_gaps.append(rg)
            time_ratios.append(trt)
            row.update({"cost": ccost, "time_sec": ctime, "rel_gap": rg, "time_ratio": trt})
        else:
            failures += 1
            row["status"] = "error"
            row["error"] = item.get("error", "UnknownError")
        rows.append(row)
    obj = compute_obj(rel_gaps, time_ratios, train_time_ratio, args, failures)
    met = {
        "objective": float(obj),
        "mean_rel_gap": float(np.mean(rel_gaps)) if rel_gaps else float("nan"),
        "std_rel_gap": float(np.std(rel_gaps)) if rel_gaps else float("nan"),
        "mean_time_ratio": float(np.mean(time_ratios)) if time_ratios else float("nan"),
        "failures": float(failures),
        "n_runs": float(len(pairs)),
    }
    return obj, met, rows


def main():
    """Executa o fluxo principal do script a partir dos argumentos de linha de comando."""
    args = parse_args()
    try:
        import optuna
        from optuna.trial import TrialState
    except ImportError as e:
        raise SystemExit("Optuna nao instalado. Rode: pip install optuna") from e

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("alns_dqn.alns.engine").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    if args.validation_ratio < 0 or args.validation_ratio >= 1:
        raise SystemExit("--validation-ratio deve estar em [0.0, 1.0).")

    force_all = not bool(args.respect_config_heuristics)
    if force_all:
        logger.info("Heuristicas: forcar TODAS disponiveis.")
    else:
        logger.info(
            "Heuristicas: usar config (destroy=%s repair=%s)",
            HEURISTICS_ENABLE_EXTENDED_DESTROYS,
            HEURISTICS_ENABLE_EXTENDED_REPAIRS,
        )

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("Informe ao menos uma seed em --seeds.")

    families = discover_families()
    sel = list(families.keys()) if args.families.lower() == "all" else [x.strip() for x in args.families.split(",") if x.strip()]

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    summary = {}
    summary_rows = []

    for fam in sel:
        if fam not in families:
            logger.warning("Familia '%s' nao encontrada.", fam)
            continue

        sampled = sample_paths(families[fam], args.max_instances_per_family, args.seed)
        train_inst, val_inst = split_train_val(sampled, args.validation_ratio, args.seed)

        fam_dir = out_root / safe_name(fam)
        fam_dir.mkdir(parents=True, exist_ok=True)
        model_dir = fam_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Familia '%s': amostradas=%d treino=%d validacao=%d", fam, len(sampled), len(train_inst), len(val_inst))

        base_train, base_train_rows, hinfo = build_baseline(fam, train_inst, seeds, args, force_all, "baseline_train")
        write_csv(
            fam_dir / "baseline_train.csv",
            base_train_rows,
            ["family", "phase", "instance", "seed", "status", "cost", "time_sec", "destroy_count", "repair_count", "action_dim", "state_dim", "error"],
        )
        if not base_train:
            logger.warning("Familia '%s' sem baseline treino valido.", fam)
            continue

        base_val, val_keys = {}, []
        if val_inst:
            base_val, base_val_rows, _ = build_baseline(fam, val_inst, seeds, args, force_all, "baseline_validation")
            write_csv(
                fam_dir / "baseline_validation.csv",
                base_val_rows,
                ["family", "phase", "instance", "seed", "status", "cost", "time_sec", "destroy_count", "repair_count", "action_dim", "state_dim", "error"],
            )
            val_keys = sorted(base_val.keys())

        train_keys_all = sorted(base_train.keys())
        base_train_total_time = float(sum(v[1] for v in base_train.values()))
        if hinfo.get("action_dim", 0) <= 0:
            logger.warning("Familia '%s' com action_dim invalido no baseline.", fam)
            continue

        trial_runs = []
        trial_summary = []

        def objective(trial):
            """Calcula a funcao objetivo de um trial de otimizacao."""
            params = sample_params(trial, args)
            flat = params_to_cols(params)
            tseed = int(args.seed + trial.number * 1000)

            train_subset = sample_paths(train_inst, int(args.train_instances_per_trial), tseed)
            if not train_subset:
                train_subset = list(train_inst)

            eval_pairs = sample_pairs(train_keys_all, int(args.eval_pairs_per_trial), tseed + 17)
            if not eval_pairs:
                eval_pairs = list(train_keys_all)

            t0 = time.perf_counter()
            failures, rel_gaps, time_ratios = 0, [], []
            tr = build_trainer(
                params,
                int(hinfo["state_dim"]),
                int(hinfo["action_dim"]),
                int(hinfo["destroy_count"]),
                int(hinfo["repair_count"]),
            )

            train_meta = train_trainer(tr, train_subset, params, args, force_all, tseed)
            train_time_ratio = float(train_meta["train_time_sec"]) / max(1e-9, base_train_total_time)

            model_path = model_dir / f"trial_{trial.number}.pth"
            tr.salvar_modelo(str(model_path))
            eval_raw = _execute_eval_pairs_model(
                pairs=eval_pairs,
                model_path=model_path,
                params=params,
                action_dim=int(hinfo["action_dim"]),
                state_dim=int(hinfo["state_dim"]),
                destroy_count=int(hinfo["destroy_count"]),
                repair_count=int(hinfo["repair_count"]),
                args=args,
                force_all=force_all,
            )

            for step, (inst, seed) in enumerate(eval_pairs, start=1):
                bcost, btime = base_train[(inst, seed)]
                row = {
                    "family": fam,
                    "phase": "train_trial",
                    "trial": trial.number,
                    "instance": inst,
                    "seed": seed,
                    "baseline_cost": bcost,
                    "baseline_time_sec": btime,
                    "status": "ok",
                    "train_time_sec": train_meta["train_time_sec"],
                    "train_time_ratio": train_time_ratio,
                    "train_episodes_total": train_meta["episodes_total"],
                    "train_instances_used": train_meta["train_instances_used"],
                    "model_path": str(model_path),
                    **flat,
                }
                item = eval_raw.get((inst, seed), {"status": "error", "error": "MissingResult"})
                if item.get("status") == "ok":
                    ccost = float(item["cost"])
                    ctime = float(item["time_sec"])
                    rg = (ccost - bcost) / max(abs(bcost), 1e-9)
                    trt = ctime / max(btime, 1e-9)
                    rel_gaps.append(rg)
                    time_ratios.append(trt)
                    row.update({"cost": ccost, "time_sec": ctime, "rel_gap": rg, "time_ratio": trt})
                else:
                    failures += 1
                    row["status"] = "error"
                    row["error"] = item.get("error", "UnknownError")

                pscore = compute_obj(rel_gaps, time_ratios, train_time_ratio, args, failures)
                row["objective_partial"] = pscore
                trial_runs.append(row)

                trial.report(pscore, step=step)
                if trial.should_prune():
                    dur = time.perf_counter() - t0
                    trial_summary.append(
                        {
                            "family": fam,
                            "trial": trial.number,
                            "status": "pruned",
                            "objective": pscore,
                            "mean_rel_gap": float(np.mean(rel_gaps)) if rel_gaps else float("nan"),
                            "std_rel_gap": float(np.std(rel_gaps)) if rel_gaps else float("nan"),
                            "mean_time_ratio": float(np.mean(time_ratios)) if time_ratios else float("nan"),
                            "train_time_sec": float(train_meta["train_time_sec"]),
                            "train_time_ratio": float(train_time_ratio),
                            "failures": int(failures),
                            "n_runs": int(step),
                            "duration_sec": float(dur),
                            "model_path": str(model_path),
                            "train_instances_used": int(train_meta["train_instances_used"]),
                            "eval_pairs_used": int(len(eval_pairs)),
                            **flat,
                        }
                    )
                    raise optuna.TrialPruned(f"pruned at step={step}")

            obj = compute_obj(rel_gaps, time_ratios, train_time_ratio, args, failures)
            dur = time.perf_counter() - t0

            trial.set_user_attr("mean_rel_gap", float(np.mean(rel_gaps)) if rel_gaps else float("nan"))
            trial.set_user_attr("std_rel_gap", float(np.std(rel_gaps)) if rel_gaps else float("nan"))
            trial.set_user_attr("mean_time_ratio", float(np.mean(time_ratios)) if time_ratios else float("nan"))
            trial.set_user_attr("train_time_sec", float(train_meta["train_time_sec"]))
            trial.set_user_attr("train_time_ratio", float(train_time_ratio))
            trial.set_user_attr("failures", int(failures))
            trial.set_user_attr("n_runs", int(len(eval_pairs)))
            trial.set_user_attr("duration_sec", float(dur))
            trial.set_user_attr("model_path", str(model_path))
            trial.set_user_attr("train_instances_used", int(train_meta["train_instances_used"]))
            trial.set_user_attr("eval_pairs_used", int(len(eval_pairs)))
            trial.set_user_attr("action_dim", int(train_meta["action_dim"]))
            trial.set_user_attr("state_dim", int(train_meta["state_dim"]))

            trial_summary.append(
                {
                    "family": fam,
                    "trial": trial.number,
                    "status": "complete",
                    "objective": obj,
                    "mean_rel_gap": float(np.mean(rel_gaps)) if rel_gaps else float("nan"),
                    "std_rel_gap": float(np.std(rel_gaps)) if rel_gaps else float("nan"),
                    "mean_time_ratio": float(np.mean(time_ratios)) if time_ratios else float("nan"),
                    "train_time_sec": float(train_meta["train_time_sec"]),
                    "train_time_ratio": float(train_time_ratio),
                    "failures": int(failures),
                    "n_runs": int(len(eval_pairs)),
                    "duration_sec": float(dur),
                    "model_path": str(model_path),
                    "train_instances_used": int(train_meta["train_instances_used"]),
                    "eval_pairs_used": int(len(eval_pairs)),
                    "last_total_reward": train_meta.get("last_total_reward"),
                    "last_best_ep_cost": train_meta.get("last_best_ep_cost"),
                    "last_final_step_cost": train_meta.get("last_final_step_cost"),
                    "last_avg_loss": train_meta.get("last_avg_loss"),
                    **flat,
                }
            )
            return float(obj)

        if args.sampler == "random":
            sampler = optuna.samplers.RandomSampler(seed=args.seed)
        else:
            sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=args.n_startup_trials)
        pruner = optuna.pruners.MedianPruner(n_warmup_steps=max(0, args.pruner_warmup_steps))

        study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner, study_name=f"{args.study_prefix}_{safe_name(fam)}")
        study.optimize(objective, n_trials=args.n_trials, timeout=(args.timeout_sec or None), n_jobs=1, show_progress_bar=True)

        write_csv(
            fam_dir / "trial_runs.csv",
            trial_runs,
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
                "train_time_sec",
                "train_time_ratio",
                "train_episodes_total",
                "train_instances_used",
                "model_path",
                "objective_partial",
                "error",
            ],
        )
        write_csv(
            fam_dir / "trial_summary.csv",
            trial_summary,
            [
                "family",
                "trial",
                "status",
                "objective",
                "mean_rel_gap",
                "std_rel_gap",
                "mean_time_ratio",
                "train_time_sec",
                "train_time_ratio",
                "failures",
                "n_runs",
                "duration_sec",
                "train_instances_used",
                "eval_pairs_used",
                "model_path",
                "last_total_reward",
                "last_best_ep_cost",
                "last_final_step_cost",
                "last_avg_loss",
            ],
        )

        opt_rows = []
        for tr in study.trials:
            row = {
                "family": fam,
                "trial": tr.number,
                "state": tr.state.name,
                "objective": tr.value,
                "ua_mean_rel_gap": tr.user_attrs.get("mean_rel_gap"),
                "ua_std_rel_gap": tr.user_attrs.get("std_rel_gap"),
                "ua_mean_time_ratio": tr.user_attrs.get("mean_time_ratio"),
                "ua_train_time_sec": tr.user_attrs.get("train_time_sec"),
                "ua_train_time_ratio": tr.user_attrs.get("train_time_ratio"),
                "ua_failures": tr.user_attrs.get("failures"),
                "ua_n_runs": tr.user_attrs.get("n_runs"),
                "ua_duration_sec": tr.user_attrs.get("duration_sec"),
                "ua_model_path": tr.user_attrs.get("model_path"),
                "ua_train_instances_used": tr.user_attrs.get("train_instances_used"),
                "ua_eval_pairs_used": tr.user_attrs.get("eval_pairs_used"),
                "ua_action_dim": tr.user_attrs.get("action_dim"),
                "ua_state_dim": tr.user_attrs.get("state_dim"),
            }
            row.update(params_to_cols(tr.params))
            opt_rows.append(row)
        write_csv(
            fam_dir / "optuna_trials.csv",
            opt_rows,
            [
                "family",
                "trial",
                "state",
                "objective",
                "ua_mean_rel_gap",
                "ua_std_rel_gap",
                "ua_mean_time_ratio",
                "ua_train_time_sec",
                "ua_train_time_ratio",
                "ua_failures",
                "ua_n_runs",
                "ua_duration_sec",
                "ua_model_path",
                "ua_train_instances_used",
                "ua_eval_pairs_used",
                "ua_action_dim",
                "ua_state_dim",
            ],
        )

        complete = [t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None]
        if not complete:
            logger.warning("Familia '%s' sem trials completos.", fam)
            continue
        complete = sorted(complete, key=lambda t: float(t.value))
        topk = max(1, min(args.top_k_report, len(complete)))
        top_trials = complete[:topk]

        top_rows, val_sum_rows, val_run_rows = [], [], []
        by_num = {t.number: t for t in complete}

        for rank, tr in enumerate(top_trials, start=1):
            params = dict(tr.params)
            model_path = Path(str(tr.user_attrs.get("model_path", "")))
            ttr = float(tr.user_attrs.get("train_time_ratio", 0.0))
            adim = int(tr.user_attrs.get("action_dim", hinfo["action_dim"]))
            sdim = int(tr.user_attrs.get("state_dim", hinfo["state_dim"]))

            row = {
                "family": fam,
                "rank": rank,
                "trial": tr.number,
                "train_objective": float(tr.value),
                "train_mean_rel_gap": tr.user_attrs.get("mean_rel_gap"),
                "train_std_rel_gap": tr.user_attrs.get("std_rel_gap"),
                "train_mean_time_ratio": tr.user_attrs.get("mean_time_ratio"),
                "train_train_time_sec": tr.user_attrs.get("train_time_sec"),
                "train_train_time_ratio": tr.user_attrs.get("train_time_ratio"),
                "train_failures": tr.user_attrs.get("failures"),
                "validation_objective": "",
                "model_path": str(model_path),
            }
            row.update(params_to_cols(params))

            if val_keys and model_path.exists():
                vobj, vmet, vruns = eval_saved_model(
                    fam,
                    "validation_topk",
                    tr.number,
                    model_path,
                    params,
                    val_keys,
                    base_val,
                    args,
                    force_all,
                    ttr,
                    adim,
                    sdim,
                    int(hinfo["destroy_count"]),
                    int(hinfo["repair_count"]),
                )
                row["validation_objective"] = vobj
                vs = {
                    "family": fam,
                    "rank": rank,
                    "trial": tr.number,
                    "validation_objective": vobj,
                    "validation_mean_rel_gap": vmet["mean_rel_gap"],
                    "validation_std_rel_gap": vmet["std_rel_gap"],
                    "validation_mean_time_ratio": vmet["mean_time_ratio"],
                    "validation_failures": int(vmet["failures"]),
                    "validation_n_runs": int(vmet["n_runs"]),
                    "model_path": str(model_path),
                }
                vs.update(params_to_cols(params))
                val_sum_rows.append(vs)
                val_run_rows.extend(vruns)

            top_rows.append(row)

        write_csv(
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
                "train_train_time_sec",
                "train_train_time_ratio",
                "train_failures",
                "model_path",
            ],
        )
        write_csv(
            fam_dir / "validation_topk_summary.csv",
            val_sum_rows,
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
                "model_path",
            ],
        )
        write_csv(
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

        sel_trial = complete[0]
        sel_mode = "train_objective"
        sel_val_obj = None
        if val_sum_rows:
            best_val = min(val_sum_rows, key=lambda r: float(r["validation_objective"]))
            sel_trial = by_num[int(best_val["trial"])]
            sel_val_obj = float(best_val["validation_objective"])
            sel_mode = "validation_topk"

        best_payload = {
            "family": fam,
            "selection_mode": sel_mode,
            "best_trial": int(sel_trial.number),
            "best_train_objective": float(sel_trial.value),
            "best_validation_objective": sel_val_obj,
            "best_params": dict(sel_trial.params),
            "best_model_path": str(sel_trial.user_attrs.get("model_path", "")),
            "action_dim": int(sel_trial.user_attrs.get("action_dim", hinfo["action_dim"])),
            "state_dim": int(sel_trial.user_attrs.get("state_dim", hinfo["state_dim"])),
            "all_heuristics_forced": bool(force_all),
            "heuristics_counts": hinfo,
            "n_trials_requested": int(args.n_trials),
            "n_trials_total": int(len(study.trials)),
            "n_trials_complete": int(len(complete)),
            "instances_sampled": [str(p) for p in sampled],
            "instances_train": [str(p) for p in train_inst],
            "instances_validation": [str(p) for p in val_inst],
            "seeds": seeds,
            "num_iteracoes_eval": int(args.num_iteracoes_eval),
            "use_3opt": bool(args.use_3opt),
            "eval_workers": int(args.eval_workers),
            "seed_mode": str(args.seed_mode),
            "omp_threads": int(args.omp_threads),
            "time_weight": float(args.time_weight),
            "std_weight": float(args.std_weight),
            "train_time_weight": float(args.train_time_weight),
            "failure_penalty": float(args.failure_penalty),
            "train_instances_per_trial": int(args.train_instances_per_trial),
            "eval_pairs_per_trial": int(args.eval_pairs_per_trial),
            "train_episodes_min": int(args.train_episodes_min),
            "train_episodes_max": int(args.train_episodes_max),
            "train_steps_min": int(args.train_steps_min),
            "train_steps_max": int(args.train_steps_max),
            "top_k_report": int(topk),
            "top_configs": top_rows,
            "artifacts": {
                "baseline_train_csv": str((fam_dir / "baseline_train.csv").resolve()),
                "baseline_validation_csv": str((fam_dir / "baseline_validation.csv").resolve()) if val_inst else "",
                "trial_runs_csv": str((fam_dir / "trial_runs.csv").resolve()),
                "trial_summary_csv": str((fam_dir / "trial_summary.csv").resolve()),
                "optuna_trials_csv": str((fam_dir / "optuna_trials.csv").resolve()),
                "top_configs_csv": str((fam_dir / "top_configs.csv").resolve()),
                "validation_topk_summary_csv": str((fam_dir / "validation_topk_summary.csv").resolve()),
                "validation_topk_runs_csv": str((fam_dir / "validation_topk_runs.csv").resolve()),
                "models_dir": str(model_dir.resolve()),
            },
        }
        (fam_dir / "best_config.json").write_text(json.dumps(best_payload, indent=2), encoding="utf-8")
        summary[fam] = best_payload

        summary_rows.append(
            {
                "family": fam,
                "selection_mode": sel_mode,
                "best_trial": int(sel_trial.number),
                "best_train_objective": float(sel_trial.value),
                "best_validation_objective": sel_val_obj,
                "best_model_path": str(sel_trial.user_attrs.get("model_path", "")),
                "n_trials_total": int(len(study.trials)),
                "n_trials_complete": int(len(complete)),
                "train_instances": len(train_inst),
                "validation_instances": len(val_inst),
                "seeds": ",".join(str(s) for s in seeds),
                "destroy_count": int(hinfo.get("destroy_count", 0)),
                "repair_count": int(hinfo.get("repair_count", 0)),
                "action_dim": int(hinfo.get("action_dim", 0)),
                "state_dim": int(hinfo.get("state_dim", 0)),
            }
        )

    (out_root / "tuning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(
        out_root / "tuning_summary.csv",
        summary_rows,
        [
            "family",
            "selection_mode",
            "best_trial",
            "best_train_objective",
            "best_validation_objective",
            "best_model_path",
            "n_trials_total",
            "n_trials_complete",
            "train_instances",
            "validation_instances",
            "seeds",
            "destroy_count",
            "repair_count",
            "action_dim",
            "state_dim",
        ],
    )

    print(f"Tuning DQN finalizado. Artefatos em: {out_root}")


if __name__ == "__main__":
    main()
