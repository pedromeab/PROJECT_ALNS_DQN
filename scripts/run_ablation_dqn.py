"""Run DQN ablation experiments and export final gain tables.

This script compares four variants against ALNS-only baseline:
1) pair + uniform replay + no confidence gate
2) pair + stratified replay + no confidence gate
3) two-head + stratified replay + no confidence gate
4) two-head + stratified replay + confidence gate

Outputs:
- ``ablation_runs.csv``: one row per (variant, instance, eval_seed)
- ``ablation_summary.csv``: aggregate metrics by variant
- ``ablation_final_gains.csv``: ranked summary table
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alns_dqn.alns.engine import ALNS, ApoioALNS
from alns_dqn.config import (
    ALNS_NUM_ITERACOES_MAIN,
    ALNS_NUM_ITERACOES_TRAIN,
    ALNS_STATE_DIM_DQN,
    ALNS_STATE_DIM_MAIN,
    DEFAULT_CAPACIDADE_VEICULO,
    DEFAULT_GAMMA_BASE,
    DEFAULT_NUM_CLIENTES,
    DEFAULT_NUM_DEPOSITOS,
    DEFAULT_TEMPO_MAXIMO_ROTA,
    DQN_CONFIDENCE_GATE_MIN_EPISODE,
    DQN_CONFIDENCE_GATE_THRESHOLD,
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
from alns_dqn.factory.heuristics_factory import build_heuristics
from alns_dqn.io.instance_factory import main_instance
from alns_dqn.rl.dqn import DQNTester
from alns_dqn.seeds import set_global_determinism


@dataclass(frozen=True)
class AblationVariant:
    """One ablation variant configuration."""

    name: str
    policy_mode: str
    replay_stratified: bool
    confidence_gate: bool


VARIANTS: list[AblationVariant] = [
    AblationVariant(
        name="pair_uniform_no_gate",
        policy_mode="pair",
        replay_stratified=False,
        confidence_gate=False,
    ),
    AblationVariant(
        name="pair_stratified_no_gate",
        policy_mode="pair",
        replay_stratified=True,
        confidence_gate=False,
    ),
    AblationVariant(
        name="two_head_stratified_no_gate",
        policy_mode="two_head",
        replay_stratified=True,
        confidence_gate=False,
    ),
    AblationVariant(
        name="two_head_stratified_gate",
        policy_mode="two_head",
        replay_stratified=True,
        confidence_gate=True,
    ),
]


def _write_csv(path_csv: Path, rows: list[dict[str, Any]], preferred: list[str]) -> None:
    """Write rows to CSV keeping preferred columns in front."""
    path_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path_csv.write_text("", encoding="utf-8")
        return
    keys = set(preferred)
    for row in rows:
        keys.update(row.keys())
    columns = list(preferred) + sorted(k for k in keys if k not in preferred)
    with path_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def _discover_families() -> dict[str, list[Path]]:
    """Discover available instance families from data folders."""
    out: dict[str, list[Path]] = {}
    if INSTANCIAS_SOLOMON_DIR.exists():
        sol = sorted(p for p in INSTANCIAS_SOLOMON_DIR.rglob("*.txt") if p.is_file())
        if sol:
            out["Solomon"] = sol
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
                out[child.name] = files
    return out


def _sample_paths(paths: list[Path], max_n: int, seed: int) -> list[Path]:
    """Deterministically sample at most ``max_n`` entries."""
    if max_n <= 0 or len(paths) <= max_n:
        return list(paths)
    rng = random.Random(int(seed))

    def _size_key(p: Path) -> tuple[int, str]:
        """Ordena instancias por tamanho inferido no nome e depois pelo caminho."""
        m = re.search(r"-n(\d+)", p.stem, flags=re.IGNORECASE)
        if m:
            return int(m.group(1)), p.name.lower()
        m2 = re.search(r"(\d+)-(\d+)", p.stem)
        if m2:
            return int(m2.group(2)), p.name.lower()
        return 10**9, p.name.lower()

    ranked = sorted(paths, key=_size_key)
    head = ranked[: max_n * 2]
    if len(head) <= max_n:
        return head
    idx = sorted(rng.sample(range(len(head)), int(max_n)))
    return [head[i] for i in idx]


def _split_train_eval(paths: list[Path], validation_ratio: float, seed: int) -> tuple[list[Path], list[Path]]:
    """Split list into train/eval subsets deterministically."""
    if len(paths) <= 1 or validation_ratio <= 0.0:
        return list(paths), list(paths)
    ratio = float(np.clip(validation_ratio, 0.0, 0.95))
    shuffled = list(paths)
    rng = random.Random(int(seed) + 9017)
    rng.shuffle(shuffled)
    n_eval = int(round(len(shuffled) * ratio))
    n_eval = max(1, min(len(shuffled) - 1, n_eval))
    eval_paths = shuffled[:n_eval]
    train_paths = shuffled[n_eval:]
    return train_paths, eval_paths


def _episode_schedule(total_episodes: int, n_instances: int) -> list[int]:
    """Distribute episodes across instances preserving total."""
    total = max(1, int(total_episodes))
    n = max(1, int(n_instances))
    if total >= n:
        base = total // n
        rem = total % n
        return [base + (1 if i < rem else 0) for i in range(n)]
    return [1 if i < total else 0 for i in range(n)]


def _parse_int_list(raw: str) -> list[int]:
    """Parse comma-separated integer list."""
    out = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not out:
        raise SystemExit("Lista de seeds vazia.")
    return out


def _build_env(
    instance_path: Path,
    num_iteracoes: int,
    use_3opt: bool,
    *,
    use_dqn: bool,
    variant: AblationVariant,
    gate_threshold: float,
    gate_min_episode: int,
) -> tuple[ALNS, CalculadorDeCustos]:
    """Build one ALNS environment for a specific instance and variant."""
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
        num_iteracoes=int(num_iteracoes),
        use_3opt=bool(use_3opt),
        use_dqn=bool(use_dqn),
        state_dim=ALNS_STATE_DIM_DQN if use_dqn else ALNS_STATE_DIM_MAIN,
        action_dim=len(destr) * len(constr),
        dqn_policy_mode=variant.policy_mode,
        dqn_replay_stratified=variant.replay_stratified,
        dqn_confidence_gate_enable=variant.confidence_gate,
        dqn_confidence_gate_threshold=float(gate_threshold),
        dqn_confidence_gate_min_episode=int(gate_min_episode),
    )
    return env, calc


def _train_variant(
    variant: AblationVariant,
    train_instances: list[Path],
    *,
    seed: int,
    episodes_total: int,
    max_steps_per_episode: int,
    num_iteracoes_train: int,
    use_3opt: bool,
    epsilon_start: float,
    epsilon_final: float,
    epsilon_decay: float,
    gate_threshold: float,
    gate_min_episode: int,
) -> tuple[Any, dict[str, Any]]:
    """Train one shared DQN model for a specific variant."""
    set_global_determinism(int(seed))

    schedule = _episode_schedule(int(episodes_total), len(train_instances))
    planned = int(sum(v for v in schedule if v > 0))
    if planned <= 0:
        raise RuntimeError("Distribuicao de episodios invalida.")

    shared_trainer = None
    episodes_done = 0
    trained_instances = 0
    t0 = time.perf_counter()

    for idx, (inst, n_ep) in enumerate(zip(train_instances, schedule), start=1):
        if n_ep <= 0:
            continue

        env, _ = _build_env(
            inst,
            num_iteracoes=num_iteracoes_train,
            use_3opt=use_3opt,
            use_dqn=True,
            variant=variant,
            gate_threshold=gate_threshold,
            gate_min_episode=gate_min_episode,
        )

        if shared_trainer is None:
            shared_trainer = env.dqn_trainer
        else:
            if not env.dqn_trainer.is_action_space_compatible(shared_trainer):
                # Skip incompatible environments to avoid corrupt training.
                continue
            env.dqn_trainer = shared_trainer
            env.dqn_tester = DQNTester(shared_trainer)

        _ = idx
        logs = shared_trainer.treinar_com_ambiente(
            env=env,
            num_episodios=int(n_ep),
            max_steps_per_episode=int(max_steps_per_episode),
            epsilon_start=float(epsilon_start),
            epsilon_final=float(epsilon_final),
            epsilon_decay=float(epsilon_decay),
            log_csv=None,
            global_episode_start=episodes_done,
            total_global_episodes=planned,
        )
        episodes_done += int(len(logs))
        trained_instances += 1

    if shared_trainer is None:
        raise RuntimeError(f"Treino da variante '{variant.name}' nao executado.")

    train_meta = {
        "variant": variant.name,
        "policy_mode": variant.policy_mode,
        "replay_stratified": int(variant.replay_stratified),
        "confidence_gate": int(variant.confidence_gate),
        "episodes_planned": int(planned),
        "episodes_done": int(episodes_done),
        "instances_trained": int(trained_instances),
        "train_time_sec": float(time.perf_counter() - t0),
    }
    return shared_trainer, train_meta


def _run_baseline_eval(
    eval_instances: list[Path],
    eval_seeds: list[int],
    *,
    num_iteracoes_eval: int,
    use_3opt: bool,
    variant_ref: AblationVariant,
    gate_threshold: float,
    gate_min_episode: int,
) -> tuple[dict[tuple[str, int], tuple[float, float]], list[dict[str, Any]]]:
    """Run ALNS-only baseline for all evaluation pairs."""
    baseline_map: dict[tuple[str, int], tuple[float, float]] = {}
    rows: list[dict[str, Any]] = []

    for inst in eval_instances:
        for seed in eval_seeds:
            set_global_determinism(int(seed))
            env, calc = _build_env(
                inst,
                num_iteracoes=num_iteracoes_eval,
                use_3opt=use_3opt,
                use_dqn=False,
                variant=variant_ref,
                gate_threshold=gate_threshold,
                gate_min_episode=gate_min_episode,
            )
            t0 = time.perf_counter()
            best_sol = env.executar()
            runtime = float(time.perf_counter() - t0)
            best_cost = float(calc.calcular_custo_total(best_sol))
            key = (str(inst), int(seed))
            baseline_map[key] = (best_cost, runtime)
            rows.append(
                {
                    "variant": "ALNS_ONLY_BASELINE",
                    "instance": str(inst),
                    "seed": int(seed),
                    "best_cost": best_cost,
                    "runtime_sec": runtime,
                    "status": "ok",
                }
            )
    return baseline_map, rows


def _evaluate_variant(
    variant: AblationVariant,
    trainer,
    eval_instances: list[Path],
    eval_seeds: list[int],
    baseline_map: dict[tuple[str, int], tuple[float, float]],
    *,
    num_iteracoes_eval: int,
    use_3opt: bool,
    gate_threshold: float,
    gate_min_episode: int,
) -> list[dict[str, Any]]:
    """Evaluate one trained variant and compute gain vs baseline."""
    rows: list[dict[str, Any]] = []
    trainer.q_network.eval()

    for inst in eval_instances:
        for seed in eval_seeds:
            key = (str(inst), int(seed))
            if key not in baseline_map:
                continue
            baseline_cost, baseline_time = baseline_map[key]

            set_global_determinism(int(seed))
            env, calc = _build_env(
                inst,
                num_iteracoes=num_iteracoes_eval,
                use_3opt=use_3opt,
                use_dqn=True,
                variant=variant,
                gate_threshold=gate_threshold,
                gate_min_episode=gate_min_episode,
            )

            if not env.dqn_trainer.is_action_space_compatible(trainer):
                rows.append(
                    {
                        "variant": variant.name,
                        "policy_mode": variant.policy_mode,
                        "replay_stratified": int(variant.replay_stratified),
                        "confidence_gate": int(variant.confidence_gate),
                        "instance": str(inst),
                        "seed": int(seed),
                        "status": "skipped_incompatible_action_space",
                        "baseline_cost": baseline_cost,
                        "baseline_time_sec": baseline_time,
                    }
                )
                continue

            env.dqn_trainer = trainer
            env.dqn_tester = DQNTester(trainer)
            env.set_modo_treino(False, fix_gamma=None, sem_SA=False)

            t0 = time.perf_counter()
            best_sol = env.executar()
            runtime = float(time.perf_counter() - t0)
            best_cost = float(calc.calcular_custo_total(best_sol))

            gain_abs = float(baseline_cost - best_cost)
            gain_rel_pct = float(100.0 * gain_abs / max(abs(baseline_cost), 1e-9))
            time_ratio = float(runtime / max(baseline_time, 1e-9))

            rows.append(
                {
                    "variant": variant.name,
                    "policy_mode": variant.policy_mode,
                    "replay_stratified": int(variant.replay_stratified),
                    "confidence_gate": int(variant.confidence_gate),
                    "instance": str(inst),
                    "seed": int(seed),
                    "status": "ok",
                    "baseline_cost": baseline_cost,
                    "baseline_time_sec": baseline_time,
                    "variant_cost": best_cost,
                    "variant_time_sec": runtime,
                    "gain_abs": gain_abs,
                    "gain_rel_pct": gain_rel_pct,
                    "time_ratio": time_ratio,
                }
            )
    return rows


def _aggregate_summary(rows: list[dict[str, Any]], train_meta_map: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate ablation run rows by variant."""
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        if "gain_rel_pct" not in row:
            continue
        by_variant.setdefault(str(row["variant"]), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for variant_name, items in by_variant.items():
        gains = np.array([float(r["gain_rel_pct"]) for r in items], dtype=float)
        gain_abs = np.array([float(r["gain_abs"]) for r in items], dtype=float)
        times = np.array([float(r["time_ratio"]) for r in items], dtype=float)
        wins = np.array([1.0 if float(r["gain_rel_pct"]) > 0.0 else 0.0 for r in items], dtype=float)
        meta = train_meta_map.get(variant_name, {})
        summary_rows.append(
            {
                "variant": variant_name,
                "policy_mode": meta.get("policy_mode", ""),
                "replay_stratified": meta.get("replay_stratified", ""),
                "confidence_gate": meta.get("confidence_gate", ""),
                "n_runs": int(len(items)),
                "mean_gain_rel_pct": float(np.mean(gains)),
                "median_gain_rel_pct": float(np.median(gains)),
                "std_gain_rel_pct": float(np.std(gains)),
                "mean_gain_abs": float(np.mean(gain_abs)),
                "win_rate_vs_baseline": float(np.mean(wins)),
                "mean_time_ratio": float(np.mean(times)),
                "median_time_ratio": float(np.median(times)),
                "train_time_sec": float(meta.get("train_time_sec", 0.0)),
                "episodes_done": int(meta.get("episodes_done", 0)),
                "instances_trained": int(meta.get("instances_trained", 0)),
            }
        )

    summary_rows.sort(key=lambda r: (float(r["mean_gain_rel_pct"]), -float(r["mean_time_ratio"])), reverse=True)
    return summary_rows


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    p = argparse.ArgumentParser(description="Run DQN ablation and export gain tables.")
    p.add_argument("--families", type=str, default="Solomon", help="Comma-separated families or 'all'.")
    p.add_argument("--max-instances-per-family", type=int, default=2)
    p.add_argument("--validation-ratio", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=42, help="Sampling seed for split/subset.")
    p.add_argument("--eval-seeds", type=str, default="42,43", help="Comma-separated seeds for evaluation runs.")
    p.add_argument("--episodes-total", type=int, default=TRAIN_NUM_EPISODIOS)
    p.add_argument("--max-steps-per-episode", type=int, default=TRAIN_MAX_STEPS_PER_EPISODE)
    p.add_argument("--num-iteracoes-train", type=int, default=ALNS_NUM_ITERACOES_TRAIN)
    p.add_argument("--num-iteracoes-eval", type=int, default=ALNS_NUM_ITERACOES_MAIN)
    p.add_argument("--epsilon-start", type=float, default=TRAIN_EPSILON_START)
    p.add_argument("--epsilon-final", type=float, default=TRAIN_EPSILON_FINAL)
    p.add_argument("--epsilon-decay", type=float, default=TRAIN_EPSILON_DECAY)
    p.add_argument("--use-3opt", action="store_true")
    p.add_argument("--gate-threshold", type=float, default=DQN_CONFIDENCE_GATE_THRESHOLD)
    p.add_argument("--gate-min-episode", type=int, default=DQN_CONFIDENCE_GATE_MIN_EPISODE)
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(RESULTS_DIR / "results_ablation_dqn"),
    )
    return p


def main() -> None:
    """Execute ablation workflow and persist artifacts."""
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("alns_dqn.alns.engine").setLevel(logging.WARNING)
    args = _build_parser().parse_args()
    families = _discover_families()
    selected = list(families.keys()) if args.families.strip().lower() == "all" else [x.strip() for x in args.families.split(",") if x.strip()]
    eval_seeds = _parse_int_list(args.eval_seeds)

    selected_instances: list[Path] = []
    for fam in selected:
        if fam not in families:
            print(f"[ablation] Aviso: familia '{fam}' nao encontrada. Ignorando.")
            continue
        sampled = _sample_paths(families[fam], int(args.max_instances_per_family), int(args.seed))
        selected_instances.extend(sampled)
        print(f"[ablation] Familia '{fam}': {len(sampled)} instancia(s) selecionada(s).")

    # Remove duplicates preserving order.
    unique_instances: list[Path] = []
    seen = set()
    for p in selected_instances:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        unique_instances.append(Path(rp))

    if not unique_instances:
        raise SystemExit("Nenhuma instancia selecionada para a ablacao.")

    train_instances, eval_instances = _split_train_eval(
        unique_instances,
        validation_ratio=float(args.validation_ratio),
        seed=int(args.seed),
    )
    if not train_instances:
        train_instances = list(unique_instances)
    if not eval_instances:
        eval_instances = list(unique_instances)

    print(
        f"[ablation] treino={len(train_instances)} instancia(s) | "
        f"avaliacao={len(eval_instances)} instancia(s) | eval_seeds={eval_seeds}"
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Baseline ALNS-only.
    baseline_ref_variant = VARIANTS[0]
    baseline_map, baseline_rows = _run_baseline_eval(
        eval_instances=eval_instances,
        eval_seeds=eval_seeds,
        num_iteracoes_eval=int(args.num_iteracoes_eval),
        use_3opt=bool(args.use_3opt),
        variant_ref=baseline_ref_variant,
        gate_threshold=float(args.gate_threshold),
        gate_min_episode=int(args.gate_min_episode),
    )

    all_runs: list[dict[str, Any]] = list(baseline_rows)
    train_meta_map: dict[str, dict[str, Any]] = {}

    # Train + evaluate each DQN variant.
    for variant in VARIANTS:
        print(f"[ablation] Treinando variante: {variant.name}")
        trainer, train_meta = _train_variant(
            variant=variant,
            train_instances=train_instances,
            seed=int(args.seed),
            episodes_total=int(args.episodes_total),
            max_steps_per_episode=int(args.max_steps_per_episode),
            num_iteracoes_train=int(args.num_iteracoes_train),
            use_3opt=bool(args.use_3opt),
            epsilon_start=float(args.epsilon_start),
            epsilon_final=float(args.epsilon_final),
            epsilon_decay=float(args.epsilon_decay),
            gate_threshold=float(args.gate_threshold),
            gate_min_episode=int(args.gate_min_episode),
        )
        train_meta_map[variant.name] = train_meta

        print(f"[ablation] Avaliando variante: {variant.name}")
        eval_rows = _evaluate_variant(
            variant=variant,
            trainer=trainer,
            eval_instances=eval_instances,
            eval_seeds=eval_seeds,
            baseline_map=baseline_map,
            num_iteracoes_eval=int(args.num_iteracoes_eval),
            use_3opt=bool(args.use_3opt),
            gate_threshold=float(args.gate_threshold),
            gate_min_episode=int(args.gate_min_episode),
        )
        all_runs.extend(eval_rows)

    summary_rows = _aggregate_summary(all_runs, train_meta_map)
    final_rows = list(summary_rows)

    runs_csv = out_dir / "ablation_runs.csv"
    summary_csv = out_dir / "ablation_summary.csv"
    final_csv = out_dir / "ablation_final_gains.csv"
    config_json = out_dir / "ablation_config.json"

    _write_csv(
        runs_csv,
        all_runs,
        [
            "variant",
            "policy_mode",
            "replay_stratified",
            "confidence_gate",
            "instance",
            "seed",
            "status",
            "baseline_cost",
            "variant_cost",
            "gain_abs",
            "gain_rel_pct",
            "baseline_time_sec",
            "variant_time_sec",
            "time_ratio",
        ],
    )
    _write_csv(
        summary_csv,
        summary_rows,
        [
            "variant",
            "policy_mode",
            "replay_stratified",
            "confidence_gate",
            "n_runs",
            "mean_gain_rel_pct",
            "median_gain_rel_pct",
            "std_gain_rel_pct",
            "mean_gain_abs",
            "win_rate_vs_baseline",
            "mean_time_ratio",
            "median_time_ratio",
            "train_time_sec",
            "episodes_done",
            "instances_trained",
        ],
    )
    _write_csv(
        final_csv,
        final_rows,
        [
            "variant",
            "mean_gain_rel_pct",
            "win_rate_vs_baseline",
            "mean_time_ratio",
            "n_runs",
        ],
    )

    payload = {
        "args": vars(args),
        "train_instances": [str(p) for p in train_instances],
        "eval_instances": [str(p) for p in eval_instances],
        "eval_seeds": eval_seeds,
        "variants": [v.__dict__ for v in VARIANTS],
    }
    config_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[ablation] Runs: {runs_csv}")
    print(f"[ablation] Summary: {summary_csv}")
    print(f"[ablation] Final gains: {final_csv}")


if __name__ == "__main__":
    main()
