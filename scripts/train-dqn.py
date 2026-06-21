"""Script de treino do agente DQN com ambiente ALNS.

Suporta treino em instancia unica (padrao) e em multiplas instancias/familias.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alns_dqn.alns.engine import ALNS, ApoioALNS
from alns_dqn.config import (
    ALNS_NUM_ITERACOES_TRAIN,
    ALNS_STATE_DIM_DQN,
    DEFAULT_CAPACIDADE_VEICULO,
    DEFAULT_GAMMA_BASE,
    DEFAULT_INSTANCE_FILE,
    DEFAULT_NUM_CLIENTES,
    DEFAULT_NUM_DEPOSITOS,
    DEFAULT_TEMPO_MAXIMO_ROTA,
    INSTANCIAS_GERAIS_DIR,
    INSTANCIAS_GRANDE_PORTE_DIR,
    INSTANCIAS_SOLOMON_DIR,
    RESULTS_TRAIN_DIR,
    TRAIN_EPSILON_DECAY,
    TRAIN_EPSILON_FINAL,
    TRAIN_EPSILON_START,
    TRAIN_LOG_EVERY,
    TRAIN_LOG_PATH,
    TRAIN_MAX_STEPS_PER_EPISODE,
    TRAIN_MODEL_PATH,
    TRAIN_NUM_EPISODIOS,
    TRAIN_REWARD_DENSE_WEIGHTS,
    TRAIN_REWARD_PHASE_SPLIT_1,
    TRAIN_REWARD_PHASE_SPLIT_2,
    TRAIN_REWARD_TERMINAL_CLIP,
    TRAIN_REWARD_TERMINAL_WEIGHTS,
    TRAIN_TEST_EPISODIOS,
    TRAIN_USE_3OPT,
    TRAIN_USE_DQN,
    TRAIN_VALIDATION_EARLY_STOP_MIN_EPISODES,
    TRAIN_VALIDATION_IMPROVEMENT_DELTA,
    TRAIN_VALIDATION_INTERVAL_EPISODES,
    TRAIN_VALIDATION_MAX_INSTANCES,
    TRAIN_VALIDATION_PATIENCE,
    TRAIN_VALIDATION_RATIO,
)
from alns_dqn.core.costs import CalculadorDeCustos
from alns_dqn.factory.heuristics_factory import build_heuristics
from alns_dqn.io.instance_factory import main_instance
from alns_dqn.io.instance_reader import resolver_arquivo_instancia
from alns_dqn.rl.dqn import DQNTester


def parse_args() -> argparse.Namespace:
    """Parse command-line options for single or multi-instance DQN training."""
    parser = argparse.ArgumentParser(description="Train DQN for ALNS.")
    parser.add_argument(
        "--instance",
        type=str,
        default=str(DEFAULT_INSTANCE_FILE),
        help="Single instance path/name used when --multi-instance is disabled.",
    )
    parser.add_argument(
        "--multi-instance",
        action="store_true",
        help="Train sequentially on multiple instances sampled from selected families.",
    )
    parser.add_argument(
        "--families",
        type=str,
        default="all",
        help="Comma-separated family names or 'all' (used with --multi-instance).",
    )
    parser.add_argument(
        "--max-instances-per-family",
        type=int,
        default=0,
        help="Cap sampled instances per family (<=0 uses all).",
    )
    parser.add_argument(
        "--instances-file",
        type=str,
        default="",
        help=(
            "CSV/TXT with explicit instance paths for training. When provided, "
            "it overrides --families/--max-instances-per-family."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument(
        "--episodes-total",
        type=int,
        default=TRAIN_NUM_EPISODIOS,
        help="Total episodes distributed across selected training instances.",
    )
    parser.add_argument(
        "--max-steps-per-episode",
        type=int,
        default=TRAIN_MAX_STEPS_PER_EPISODE,
        help="Maximum steps per episode.",
    )
    parser.add_argument("--epsilon-start", type=float, default=TRAIN_EPSILON_START)
    parser.add_argument("--epsilon-final", type=float, default=TRAIN_EPSILON_FINAL)
    parser.add_argument("--epsilon-decay", type=float, default=TRAIN_EPSILON_DECAY)
    parser.add_argument("--num-iteracoes-train", type=int, default=ALNS_NUM_ITERACOES_TRAIN)
    parser.add_argument("--model-path", type=str, default=str(TRAIN_MODEL_PATH))
    parser.add_argument("--log-csv", type=str, default=str(TRAIN_LOG_PATH))
    parser.add_argument("--test-episodes", type=int, default=TRAIN_TEST_EPISODIOS)
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=TRAIN_VALIDATION_RATIO,
        help="Fraction of selected instances reserved for periodic validation (0 disables).",
    )
    parser.add_argument(
        "--validation-interval-episodes",
        type=int,
        default=TRAIN_VALIDATION_INTERVAL_EPISODES,
        help="Run validation every N global episodes.",
    )
    parser.add_argument(
        "--validation-patience",
        type=int,
        default=TRAIN_VALIDATION_PATIENCE,
        help="Max consecutive validation checks without improvement before early-stop.",
    )
    parser.add_argument(
        "--validation-max-instances",
        type=int,
        default=TRAIN_VALIDATION_MAX_INSTANCES,
        help="Cap validation instances (<=0 uses all selected for validation).",
    )
    parser.add_argument(
        "--validation-num-iteracoes",
        type=int,
        default=0,
        help="ALNS iterations for validation runs (<=0 reuses --num-iteracoes-train).",
    )
    parser.add_argument(
        "--validation-csv",
        type=str,
        default="",
        help="Output CSV for periodic validation history (default: alongside --log-csv).",
    )
    parser.add_argument(
        "--best-model-path",
        type=str,
        default="",
        help="Best-checkpoint path from validation (default: '<model>_best.pth').",
    )
    parser.add_argument(
        "--validation-improvement-delta",
        type=float,
        default=TRAIN_VALIDATION_IMPROVEMENT_DELTA,
        help="Minimum score improvement to reset patience.",
    )
    parser.add_argument(
        "--early-stop-min-episodes",
        type=int,
        default=TRAIN_VALIDATION_EARLY_STOP_MIN_EPISODES,
        help="Do not early-stop before this number of global episodes.",
    )
    parser.add_argument(
        "--disable-early-stop",
        action="store_true",
        help="Disable early-stop even when validation does not improve.",
    )
    parser.add_argument(
        "--checkpoint-interval-episodes",
        type=int,
        default=0,
        help="Save a latest checkpoint every N global episodes (0 disables).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="",
        help="Path for periodic latest checkpoint (default: '<model>_latest.pth').",
    )
    parser.add_argument(
        "--resume-model-path",
        type=str,
        default="",
        help="Optional DQN checkpoint loaded before continuing training.",
    )
    parser.add_argument(
        "--resume-from-log",
        action="store_true",
        help="Resume the episode schedule from --log-csv instead of starting at global episode zero.",
    )
    parser.add_argument(
        "--train-order",
        type=str,
        default="input",
        choices=["input", "size_asc", "size_desc"],
        help="Order applied to the training instances after the validation split.",
    )
    parser.add_argument(
        "--reward-phase-split-1",
        type=float,
        default=TRAIN_REWARD_PHASE_SPLIT_1,
        help="Progress ratio marking end of phase A in hybrid reward schedule.",
    )
    parser.add_argument(
        "--reward-phase-split-2",
        type=float,
        default=TRAIN_REWARD_PHASE_SPLIT_2,
        help="Progress ratio marking end of phase B in hybrid reward schedule.",
    )
    parser.add_argument(
        "--reward-dense-weights",
        type=str,
        default=",".join(str(v) for v in TRAIN_REWARD_DENSE_WEIGHTS),
        help="Comma-separated dense reward weights for phases A,B,C.",
    )
    parser.add_argument(
        "--reward-terminal-weights",
        type=str,
        default=",".join(str(v) for v in TRAIN_REWARD_TERMINAL_WEIGHTS),
        help="Comma-separated terminal reward weights for phases A,B,C.",
    )
    parser.add_argument(
        "--reward-terminal-clip",
        type=float,
        default=TRAIN_REWARD_TERMINAL_CLIP,
        help="Absolute clip value for terminal relative-improvement reward.",
    )

    use3opt_group = parser.add_mutually_exclusive_group()
    use3opt_group.add_argument("--use-3opt", action="store_true", help="Force 3-opt on.")
    use3opt_group.add_argument("--no-3opt", action="store_true", help="Force 3-opt off.")

    parser.add_argument(
        "--respect-config-dqn-flag",
        action="store_true",
        help="If set and TRAIN_USE_DQN is False, abort training.",
    )
    return parser.parse_args()


def _discover_families() -> dict[str, list[Path]]:
    """Discover instance families from Solomon, general and large-instance directories."""
    families: dict[str, list[Path]] = {}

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

    if INSTANCIAS_GRANDE_PORTE_DIR.exists():
        for child in sorted(INSTANCIAS_GRANDE_PORTE_DIR.iterdir()):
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


def _sample_paths(paths: list[Path], max_n: int, seed: int) -> list[Path]:
    """Sample deterministic subset of paths when a cap is configured."""
    if max_n <= 0 or len(paths) <= max_n:
        return list(paths)
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(paths)), max_n))
    return [paths[i] for i in idx]


def _dimension_from_instance_header(path: Path) -> int | None:
    """Read DIMENSION from VRP-style headers when available."""
    import re

    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for _ in range(120):
                line = f.readline()
                if not line:
                    break
                match = re.search(r"^\s*DIMENSION\s*:?\s*(\d+)", line, flags=re.IGNORECASE)
                if match:
                    return int(match.group(1))
    except OSError:
        return None
    return None


def _instance_size_key(path: Path) -> tuple[int, str]:
    """Infer a deterministic size key from headers or common filenames."""
    import re

    stem = path.stem
    dimension = _dimension_from_instance_header(path)
    if dimension is not None:
        return dimension, stem.lower()

    patterns = [
        r"-n(\d+)",
        r"n(\d+)",
        r"-(\d+)$",
        r"(\d+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, stem, flags=re.IGNORECASE)
        if match:
            return int(match.group(1)), stem.lower()
    return 10**9, stem.lower()


def _apply_train_order(instances: list[Path], order: str) -> list[Path]:
    """Apply an optional deterministic order to training instances."""
    mode = str(order or "input").strip().lower()
    if mode == "size_asc":
        return sorted(instances, key=_instance_size_key)
    if mode == "size_desc":
        return sorted(instances, key=_instance_size_key, reverse=True)
    return list(instances)


def _read_instances_file(path: str | Path) -> list[Path]:
    """Read explicit instance paths from a CSV or plain text file."""
    list_path = Path(path)
    if not list_path.is_absolute():
        list_path = ROOT / list_path
    if not list_path.exists():
        raise SystemExit(f"Arquivo de instancias nao encontrado: {list_path}")

    text = list_path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise SystemExit(f"Arquivo de instancias vazio: {list_path}")

    rows: list[str] = []
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    if "," in first_line:
        reader = csv.DictReader(text.splitlines())
        for row in reader:
            raw = (
                row.get("instance_path")
                or row.get("path")
                or row.get("instance")
                or row.get("filename")
                or ""
            )
            if raw.strip():
                rows.append(raw.strip())
    else:
        rows = [
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

    instances: list[Path] = []
    seen: set[str] = set()
    for raw in rows:
        p = Path(raw)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise SystemExit(f"Instancia listada nao encontrada: {p}")
        resolved = str(p.resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        instances.append(Path(resolved))

    if not instances:
        raise SystemExit(f"Nenhuma instancia valida encontrada em: {list_path}")
    return instances


def _resolve_use_3opt(args: argparse.Namespace) -> bool:
    """Resolve final 3-opt usage considering CLI overrides and config default."""
    if args.use_3opt:
        return True
    if args.no_3opt:
        return False
    return bool(TRAIN_USE_3OPT)


def _resolve_train_instances(args: argparse.Namespace) -> list[Path]:
    """Resolve train instances list for single or multi-instance mode."""
    if str(args.instances_file).strip():
        instances = _read_instances_file(args.instances_file)
        print(f"[train-dqn] Arquivo de instancias: {len(instances)} instancia(s) selecionada(s).")
        return instances

    if not args.multi_instance:
        return [Path(resolver_arquivo_instancia(args.instance))]

    families = _discover_families()
    selected = list(families.keys()) if args.families.strip().lower() == "all" else [f.strip() for f in args.families.split(",") if f.strip()]

    instances: list[Path] = []
    for fam in selected:
        if fam not in families:
            print(f"[train-dqn] Aviso: familia '{fam}' nao encontrada. Ignorando.")
            continue
        sampled = _sample_paths(families[fam], int(args.max_instances_per_family), int(args.seed))
        print(f"[train-dqn] Familia '{fam}': {len(sampled)} instancia(s) selecionada(s).")
        instances.extend(sampled)

    unique: list[Path] = []
    seen = set()
    for p in instances:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        unique.append(Path(rp))

    if not unique:
        raise SystemExit("Nenhuma instancia valida encontrada para treino multi-instancia.")
    return unique


def _episode_schedule(total_episodes: int, n_instances: int) -> list[int]:
    """Distribute total episodes across instances while preserving total count."""
    total = max(1, int(total_episodes))
    n = max(1, int(n_instances))

    if total >= n:
        base = total // n
        rem = total % n
        return [base + (1 if i < rem else 0) for i in range(n)]

    # total < n: train only first 'total' instances with one episode each
    return [1 if i < total else 0 for i in range(n)]


def _read_existing_log_csv(path_csv: Path) -> list[dict]:
    """Read an existing training CSV so a resumed run preserves prior rows."""
    if not path_csv.exists():
        return []
    with path_csv.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _read_existing_validation_csv(path_csv: Path) -> list[dict]:
    """Read an existing validation CSV so patience/best score can be resumed."""
    if not path_csv.exists():
        return []
    with path_csv.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _max_global_episode(rows: list[dict]) -> int:
    """Return the largest global_episode found in a log table."""
    best = 0
    for row in rows:
        raw = str(row.get("global_episode", "")).strip()
        if not raw:
            continue
        try:
            best = max(best, int(float(raw)))
        except ValueError:
            continue
    return best


def _remaining_schedule_after_resume(schedule: list[int], completed_episodes: int) -> list[int]:
    """Trim an episode schedule after a global-episode resume point."""
    remaining: list[int] = []
    already_done = max(0, int(completed_episodes))
    for n_episodes in schedule:
        n = int(n_episodes)
        if already_done >= n:
            remaining.append(0)
            already_done -= n
        elif already_done > 0:
            remaining.append(max(0, n - already_done))
            already_done = 0
        else:
            remaining.append(n)
    return remaining


def _parse_phase_triplet(raw: str, field_name: str) -> tuple[float, float, float]:
    """Parse comma-separated triplet used by hybrid reward schedule."""
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 3:
        raise SystemExit(f"{field_name} deve ter exatamente 3 valores separados por virgula.")
    try:
        values = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise SystemExit(f"{field_name} contem valor nao numerico: {raw}") from exc
    if any(v < 0 for v in values):
        raise SystemExit(f"{field_name} nao pode conter pesos negativos.")
    return values


def _split_train_validation_instances(
    instances: list[Path],
    validation_ratio: float,
    seed: int,
    validation_max_instances: int,
) -> tuple[list[Path], list[Path]]:
    """Split instance list into train and validation subsets deterministically."""
    if len(instances) <= 1 or validation_ratio <= 0.0:
        return list(instances), []

    ratio = float(np.clip(validation_ratio, 0.0, 0.95))
    shuffled = list(instances)
    rng = random.Random(int(seed) + 9973)
    rng.shuffle(shuffled)

    val_count = int(round(len(shuffled) * ratio))
    val_count = max(1, min(len(shuffled) - 1, val_count))
    val_instances = shuffled[:val_count]
    train_instances = shuffled[val_count:]

    if validation_max_instances > 0 and len(val_instances) > validation_max_instances:
        val_instances = sorted(val_instances, key=_instance_size_key)[:validation_max_instances]

    return train_instances, val_instances


def _time_to_best_from_iter_history(iter_history: list[dict], best_cost: float) -> float:
    """Extract elapsed seconds when best cost was first reached in iteration history."""
    if not iter_history:
        return 0.0
    tol = 1e-9
    for row in iter_history:
        row_best = float(row.get("best_cost_so_far", float("inf")))
        if row_best <= best_cost + tol:
            return float(row.get("elapsed_sec", 0.0))
    last = iter_history[-1]
    return float(last.get("elapsed_sec", 0.0))


def _evaluate_validation_set(
    shared_trainer,
    validation_instances: list[Path],
    num_iteracoes_eval: int,
    use_3opt: bool,
    trainer_ref,
) -> dict:
    """Evaluate current policy on validation instances and return aggregate metrics."""
    if not validation_instances:
        return {
            "n_eval": 0,
            "score": float("-inf"),
            "mean_rel_improvement": 0.0,
            "mean_best_cost": 0.0,
            "mean_time_to_best": 0.0,
            "mean_runtime_sec": 0.0,
        }

    rel_improvements: list[float] = []
    best_costs: list[float] = []
    time_to_best_list: list[float] = []
    runtimes: list[float] = []
    skipped = 0

    shared_trainer.q_network.eval()

    for instance_path in validation_instances:
        env = _build_alns_env(instance_path, num_iteracoes_eval, use_3opt)
        if trainer_ref is not None and not env.dqn_trainer.is_action_space_compatible(trainer_ref):
            skipped += 1
            continue

        env.dqn_trainer = shared_trainer
        env.dqn_tester = DQNTester(shared_trainer)
        env.set_modo_treino(False, fix_gamma=None, sem_SA=False)

        init_cost = float(env.calculador_de_costos.calcular_custo_total(env.solucao_atual))
        t0 = time.perf_counter()
        env.executar()
        runtime = float(time.perf_counter() - t0)
        best_cost = float(env.melhor_custo)
        time_to_best = _time_to_best_from_iter_history(env.iter_history, best_cost)
        rel_improvement = float((init_cost - best_cost) / max(abs(init_cost), 1e-9))

        rel_improvements.append(rel_improvement)
        best_costs.append(best_cost)
        time_to_best_list.append(time_to_best)
        runtimes.append(runtime)

    n_eval = len(rel_improvements)
    if n_eval == 0:
        return {
            "n_eval": 0,
            "n_skipped": skipped,
            "score": float("-inf"),
            "mean_rel_improvement": 0.0,
            "mean_best_cost": 0.0,
            "mean_time_to_best": 0.0,
            "mean_runtime_sec": 0.0,
        }

    mean_rel_improvement = float(np.mean(rel_improvements))
    mean_best_cost = float(np.mean(best_costs))
    mean_time_to_best = float(np.mean(time_to_best_list))
    mean_runtime = float(np.mean(runtimes))
    # Prefer quality, but keep small pressure on speed to best solution.
    score = float(mean_rel_improvement - 0.01 * np.log1p(max(0.0, mean_time_to_best)))

    return {
        "n_eval": n_eval,
        "n_skipped": skipped,
        "score": score,
        "mean_rel_improvement": mean_rel_improvement,
        "mean_best_cost": mean_best_cost,
        "mean_time_to_best": mean_time_to_best,
        "mean_runtime_sec": mean_runtime,
    }


def _write_log_csv(path_csv: Path, rows: list[dict]) -> None:
    """Persist aggregated training logs to CSV."""
    path_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path_csv.write_text("", encoding="utf-8")
        return

    pref = [
        "instance",
        "instance_idx",
        "episode",
        "total_reward",
        "best_ep_cost",
        "final_step_cost",
        "epsilon",
        "avg_loss",
    ]
    keys = set(pref)
    for r in rows:
        keys.update(r.keys())
    cols = pref + sorted(k for k in keys if k not in pref)

    with path_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in cols})


def _write_validation_csv(path_csv: Path, rows: list[dict]) -> None:
    """Persist validation history rows to CSV."""
    path_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path_csv.write_text("", encoding="utf-8")
        return

    keys = set()
    for r in rows:
        keys.update(r.keys())
    cols = sorted(keys)
    with path_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in cols})


def _build_alns_env(instance_path: Path, num_iteracoes_train: int, use_3opt: bool) -> ALNS:
    """Build one ALNS environment for a given instance path."""
    vrp = main_instance(
        num_clientes=DEFAULT_NUM_CLIENTES,
        num_depositos=DEFAULT_NUM_DEPOSITOS,
        capacidade_veiculo=DEFAULT_CAPACIDADE_VEICULO,
        tempo_maximo_rota=DEFAULT_TEMPO_MAXIMO_ROTA,
        arquivo_instancia=str(instance_path),
    )
    calc = CalculadorDeCustos(vrp)
    apoio = ApoioALNS(vrp, calc, {"gamma_base": DEFAULT_GAMMA_BASE})
    destr, constr = build_heuristics(vrp, calc, apoio)

    env = ALNS(
        problema_vrp=vrp,
        calculador_de_costos=calc,
        heuristicas_destrutivas=destr,
        heuristicas_construtivas=constr,
        num_iteracoes=int(num_iteracoes_train),
        use_3opt=bool(use_3opt),
        use_dqn=True,
        state_dim=ALNS_STATE_DIM_DQN,
        action_dim=len(destr) * len(constr),
    )
    return env


def main() -> None:
    """Execute DQN training flow over one or multiple instances."""
    args = parse_args()

    if args.respect_config_dqn_flag and not TRAIN_USE_DQN:
        raise SystemExit("TRAIN_USE_DQN=False no config.py. Treino abortado.")

    use_3opt = _resolve_use_3opt(args)
    all_instances = _resolve_train_instances(args)
    train_instances, validation_instances = _split_train_validation_instances(
        instances=all_instances,
        validation_ratio=float(args.validation_ratio),
        seed=int(args.seed),
        validation_max_instances=int(args.validation_max_instances),
    )
    train_instances = _apply_train_order(train_instances, str(args.train_order))
    if not train_instances:
        raise SystemExit("Nenhuma instancia de treino disponivel apos split de validacao.")

    schedule = _episode_schedule(args.episodes_total, len(train_instances))
    planned_train_episodes = int(sum(v for v in schedule if v > 0))
    if planned_train_episodes <= 0:
        raise SystemExit("Distribuicao de episodios invalida: nenhum episodio para treino.")

    dense_weights = _parse_phase_triplet(args.reward_dense_weights, "--reward-dense-weights")
    terminal_weights = _parse_phase_triplet(args.reward_terminal_weights, "--reward-terminal-weights")
    phase_split_1 = float(args.reward_phase_split_1)
    phase_split_2 = float(args.reward_phase_split_2)
    if phase_split_1 < 0.0 or phase_split_1 > 1.0:
        raise SystemExit("--reward-phase-split-1 deve estar em [0, 1].")
    if phase_split_2 < phase_split_1 or phase_split_2 > 1.0:
        raise SystemExit("--reward-phase-split-2 deve estar em [split1, 1].")

    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if args.best_model_path:
        best_model_path = Path(args.best_model_path)
    else:
        best_model_path = model_path.with_name(f"{model_path.stem}_best{model_path.suffix}")
    best_model_path.parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint_path:
        checkpoint_path = Path(args.checkpoint_path)
    else:
        checkpoint_path = model_path.with_name(f"{model_path.stem}_latest{model_path.suffix}")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    resume_model_path = Path(args.resume_model_path) if str(args.resume_model_path).strip() else None

    log_csv_path = Path(args.log_csv)
    validation_csv_path = Path(args.validation_csv) if args.validation_csv else log_csv_path.with_name(
        f"{log_csv_path.stem}_validation.csv"
    )
    validation_summary_json = validation_csv_path.with_suffix(".json")
    existing_log_rows = _read_existing_log_csv(log_csv_path) if bool(args.resume_from_log) else []
    existing_validation_rows = (
        _read_existing_validation_csv(validation_csv_path) if bool(args.resume_from_log) else []
    )
    resume_completed_episodes = _max_global_episode(existing_log_rows)
    if bool(args.resume_from_log) and resume_completed_episodes > 0:
        schedule = _remaining_schedule_after_resume(schedule, resume_completed_episodes)
        print(
            f"[train-dqn] Retomada por log ativada: {resume_completed_episodes} episodio(s) "
            f"globais ja registrados em {log_csv_path}. Episodios restantes={sum(schedule)}.",
            flush=True,
        )

    print(
        f"[train-dqn] Iniciando treino em {len(train_instances)} instancia(s) de treino "
        f"(validacao={len(validation_instances)}) | episodios_totais={args.episodes_total} | "
        f"episodios_planejados={planned_train_episodes} | use_3opt={use_3opt}"
    )

    shared_trainer = None
    logs_all: list[dict] = list(existing_log_rows)
    validation_rows: list[dict] = list(existing_validation_rows)
    last_env: ALNS | None = None
    episodes_done = int(resume_completed_episodes)
    early_stop_triggered = False
    resume_loaded = False
    best_validation_score = float("-inf")
    best_validation_episode = 0
    no_improvement_checks = 0
    validation_num_iteracoes = int(args.validation_num_iteracoes) if int(args.validation_num_iteracoes) > 0 else int(args.num_iteracoes_train)
    if validation_rows:
        delta_resume = float(args.validation_improvement_delta)
        for row in validation_rows:
            try:
                score = float(row.get("score", float("-inf")))
                episode = int(float(row.get("global_episode", 0)))
            except (TypeError, ValueError):
                continue
            if score > (best_validation_score + delta_resume):
                best_validation_score = score
                best_validation_episode = episode
                no_improvement_checks = 0
            else:
                no_improvement_checks += 1
        print(
            f"[train-dqn] Historico de validacao retomado: {len(validation_rows)} linha(s), "
            f"melhor_score={best_validation_score:.6f} no episodio {best_validation_episode}, "
            f"paciencia_atual={no_improvement_checks}.",
            flush=True,
        )

    def _validation_callback(ep_log: dict) -> bool:
        """Executa validacao periodica e decide se o treino deve parar cedo."""
        nonlocal best_validation_score
        nonlocal best_validation_episode
        nonlocal no_improvement_checks
        nonlocal early_stop_triggered

        global_episode = int(ep_log.get("global_episode", 0))
        interval = max(1, int(args.validation_interval_episodes))
        ckpt_interval = int(args.checkpoint_interval_episodes)
        if (
            ckpt_interval > 0
            and global_episode > 0
            and global_episode % ckpt_interval == 0
            and shared_trainer is not None
        ):
            shared_trainer.salvar_modelo(str(checkpoint_path))
            print(
                f"[train-dqn] [ckpt] checkpoint periodico salvo no episodio global "
                f"{global_episode}: {checkpoint_path}",
                flush=True,
            )

        if len(validation_instances) == 0:
            return False
        if global_episode <= 0 or global_episode % interval != 0:
            return False

        val_metrics = _evaluate_validation_set(
            shared_trainer=shared_trainer,
            validation_instances=validation_instances,
            num_iteracoes_eval=validation_num_iteracoes,
            use_3opt=use_3opt,
            trainer_ref=shared_trainer,
        )
        row = {
            "global_episode": global_episode,
            "score": float(val_metrics["score"]),
            "mean_rel_improvement": float(val_metrics["mean_rel_improvement"]),
            "mean_best_cost": float(val_metrics["mean_best_cost"]),
            "mean_time_to_best": float(val_metrics["mean_time_to_best"]),
            "mean_runtime_sec": float(val_metrics["mean_runtime_sec"]),
            "n_eval": int(val_metrics["n_eval"]),
            "n_skipped": int(val_metrics.get("n_skipped", 0)),
            "best_score_so_far": float(best_validation_score),
        }
        validation_rows.append(row)
        _write_validation_csv(validation_csv_path, validation_rows)

        delta = float(args.validation_improvement_delta)
        if float(val_metrics["score"]) > (best_validation_score + delta):
            best_validation_score = float(val_metrics["score"])
            best_validation_episode = global_episode
            no_improvement_checks = 0
            if shared_trainer is not None:
                shared_trainer.salvar_modelo(str(best_model_path))
            print(
                f"[train-dqn] [val] novo melhor score={best_validation_score:.6f} "
                f"no episodio global {global_episode}. Checkpoint salvo em {best_model_path}",
                flush=True,
            )
        else:
            no_improvement_checks += 1
            print(
                f"[train-dqn] [val] sem melhora (score={float(val_metrics['score']):.6f}); "
                f"contador paciencia={no_improvement_checks}/{int(args.validation_patience)}",
                flush=True,
            )

        if not bool(args.disable_early_stop):
            if global_episode >= int(args.early_stop_min_episodes) and no_improvement_checks >= int(args.validation_patience):
                early_stop_triggered = True
                print(
                    f"[train-dqn] Early-stop acionado no episodio global {global_episode} "
                    f"(patiencia={int(args.validation_patience)}).",
                    flush=True,
                )
                return True

        return False

    for idx, (instance_path, n_episodes) in enumerate(zip(train_instances, schedule), start=1):
        if n_episodes <= 0:
            if not bool(args.resume_from_log):
                print(f"[train-dqn] Pulando instancia {idx}/{len(train_instances)} (0 episodios): {instance_path}")
            continue

        print(
            f"[train-dqn] Treino {idx}/{len(train_instances)} | episodios={n_episodes} | "
            f"instancia='{instance_path}'"
        )
        env = _build_alns_env(instance_path, args.num_iteracoes_train, use_3opt)

        if shared_trainer is None:
            shared_trainer = env.dqn_trainer
            if resume_model_path is not None and resume_model_path.exists() and not resume_loaded:
                shared_trainer.carregar_modelo(str(resume_model_path))
                resume_loaded = True
                print(f"[train-dqn] Checkpoint de retomada carregado de: {resume_model_path}", flush=True)
        else:
            if not env.dqn_trainer.is_action_space_compatible(shared_trainer):
                print(
                    "[train-dqn] Aviso: espaco de acao incompativel entre trainer compartilhado "
                    f"e instancia atual. Instancia ignorada: {instance_path}"
                )
                print(
                    f"[train-dqn] Detalhes trainer_atual="
                    f"(mode={env.dqn_trainer.policy_mode}, action_dim={env.dqn_trainer.action_dim}, "
                    f"destroy={env.dqn_trainer.num_destroy_ops}, repair={env.dqn_trainer.num_repair_ops}) "
                    f"| trainer_compartilhado="
                    f"(mode={shared_trainer.policy_mode}, action_dim={shared_trainer.action_dim}, "
                    f"destroy={shared_trainer.num_destroy_ops}, repair={shared_trainer.num_repair_ops})"
                )
                continue
            env.dqn_trainer = shared_trainer
            env.dqn_tester = DQNTester(shared_trainer)
            if resume_model_path is not None and resume_model_path.exists() and not resume_loaded:
                shared_trainer.carregar_modelo(str(resume_model_path))
                resume_loaded = True
                print(f"[train-dqn] Checkpoint de retomada carregado de: {resume_model_path}", flush=True)

        logs = shared_trainer.treinar_com_ambiente(
            env=env,
            num_episodios=int(n_episodes),
            max_steps_per_episode=int(args.max_steps_per_episode),
            epsilon_start=float(args.epsilon_start),
            epsilon_final=float(args.epsilon_final),
            epsilon_decay=float(args.epsilon_decay),
            log_csv=None,
            log_every=int(TRAIN_LOG_EVERY),
            global_episode_start=episodes_done,
            total_global_episodes=planned_train_episodes,
            reward_phase_split_1=phase_split_1,
            reward_phase_split_2=phase_split_2,
            reward_dense_weights=dense_weights,
            reward_terminal_weights=terminal_weights,
            reward_terminal_clip=float(args.reward_terminal_clip),
            on_episode_end=_validation_callback,
        )

        for row in logs:
            row2 = dict(row)
            row2["instance"] = str(instance_path)
            row2["instance_idx"] = idx
            logs_all.append(row2)

        episodes_done += len(logs)
        if shared_trainer is not None and int(args.checkpoint_interval_episodes) > 0:
            shared_trainer.salvar_modelo(str(checkpoint_path))
            print(
                f"[train-dqn] [ckpt] checkpoint apos instancia {idx}/{len(train_instances)} "
                f"salvo em: {checkpoint_path}",
                flush=True,
            )
        if logs_all:
            _write_log_csv(log_csv_path, logs_all)
        last_env = env
        if early_stop_triggered:
            break

    if shared_trainer is None:
        raise SystemExit("Treino nao executado: nenhuma instancia valida com espaco de acao compativel.")

    if best_model_path.exists():
        shared_trainer.carregar_modelo(str(best_model_path))
        print(f"[train-dqn] Melhor checkpoint restaurado de: {best_model_path}")

    shared_trainer.salvar_modelo(str(model_path))
    print(f"Modelo salvo em: {model_path}")

    _write_log_csv(log_csv_path, logs_all)
    print(f"Log de treino salvo em: {log_csv_path}")

    if validation_rows:
        _write_validation_csv(validation_csv_path, validation_rows)
        summary_payload = {
            "validation_rows": validation_rows,
            "best_validation_score": best_validation_score,
            "best_validation_episode": best_validation_episode,
            "best_model_path": str(best_model_path),
            "early_stop_triggered": bool(early_stop_triggered),
            "train_instances": [str(p) for p in train_instances],
            "validation_instances": [str(p) for p in validation_instances],
        }
        validation_summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        print(f"[train-dqn] Historico de validacao salvo em: {validation_csv_path}")
        print(f"[train-dqn] Resumo de validacao salvo em: {validation_summary_json}")

    if last_env is not None and int(args.test_episodes) > 0:
        last_env.dqn_trainer = shared_trainer
        last_env.dqn_tester = DQNTester(shared_trainer)
        last_env.testar_agente(num_episodios_teste=int(args.test_episodes))


if __name__ == "__main__":
    main()
