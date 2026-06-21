"""Revalidate saved DQN trial checkpoints on a larger holdout without retraining.

This script reuses the exact DQN evaluation path already used by the tuning
pipeline. It is designed for the common case where trial checkpoints already
exist and the user wants to:

1. build a larger validation/evaluation holdout;
2. reevaluate the saved checkpoints on that holdout; and
3. select a new best trial without rerunning training.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alns_dqn.io.instance_reader import resolver_arquivo_instancia
from tune_dqn import (
    _execute_eval_pairs_model,
    build_baseline,
    compute_obj,
    discover_families,
    sample_paths,
)


INT_PARAM_KEYS = {
    "buffer_capacity",
    "batch_size",
    "target_update_freq",
    "train_episodes_total",
    "train_max_steps",
}


@dataclass
class Candidate:
    """One saved DQN checkpoint candidate to reevaluate."""

    trial: int
    state: str
    model_path: Path
    params: dict[str, float | int]
    objective_old: float | None
    train_time_ratio: float
    action_dim: int
    state_dim: int


def _parse_args() -> argparse.Namespace:
    """Define e interpreta os argumentos de linha de comando do script."""
    parser = argparse.ArgumentParser(
        description="Reevaluate saved DQN trial checkpoints on a larger holdout without retraining."
    )
    parser.add_argument(
        "--tuning-dir",
        type=str,
        default=str(ROOT / "results" / "results_tuning_dqn_solomon_fastrobust_v4"),
        help="Directory with DQN tuning artifacts (best_config.json, optuna_trials.csv, models/...).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Directory to save revalidation artifacts. Empty uses <tuning-dir>/revalidation_extra_holdout.",
    )
    parser.add_argument(
        "--candidate-source",
        type=str,
        default="all-existing",
        choices=["all-existing", "complete-existing", "best"],
        help="Which saved checkpoints to reevaluate.",
    )
    parser.add_argument(
        "--trial-list",
        type=str,
        default="",
        help="Optional comma-separated trial filter. Empty keeps all candidates from candidate-source.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=0,
        help="Optional cap on number of candidates after filtering (0 disables).",
    )
    parser.add_argument(
        "--instances",
        type=str,
        default="",
        help="Optional comma-separated explicit holdout instances (name or path).",
    )
    parser.add_argument(
        "--families",
        type=str,
        default="",
        help="Comma-separated families for automatic holdout construction. Empty reuses families_selected from best_config.",
    )
    parser.add_argument(
        "--max-instances-per-family",
        type=int,
        default=0,
        help="Cap holdout instances per family when automatic family selection is used (0 uses all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed used for automatic holdout construction.",
    )
    parser.add_argument(
        "--include-known-instances",
        action="store_true",
        help="Include instances already used in the original tuning train/validation split.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="",
        help="Comma-separated run seeds for reevaluation. Empty reuses seeds from best_config.",
    )
    parser.add_argument(
        "--num-iteracoes-eval",
        type=int,
        default=0,
        help="ALNS iterations per reevaluation run. <=0 reuses best_config value when available.",
    )
    parser.add_argument(
        "--use-3opt",
        type=str,
        default="false",
        choices=["auto", "true", "false"],
        help="Whether to use 3-opt during reevaluation.",
    )
    parser.add_argument(
        "--force-all-heuristics",
        type=str,
        default="true",
        choices=["auto", "true", "false"],
        help="Whether to force the full heuristic set during reevaluation.",
    )
    parser.add_argument("--time-weight", type=float, default=0.05, help="Weight for mean runtime ratio.")
    parser.add_argument("--std-weight", type=float, default=0.10, help="Weight for rel-gap std.")
    parser.add_argument("--train-time-weight", type=float, default=0.05, help="Weight for train-time ratio.")
    parser.add_argument("--failure-penalty", type=float, default=10.0, help="Penalty per failed run.")
    parser.add_argument("--eval-workers", type=int, default=1, help="Parallel workers for pair evaluations.")
    parser.add_argument(
        "--seed-mode",
        type=str,
        default="performance",
        choices=["deterministic", "performance"],
        help="Runtime mode used during reevaluation.",
    )
    parser.add_argument(
        "--omp-threads",
        type=int,
        default=0,
        help="OMP/MKL/Torch threads per worker. <=0 uses auto(cpu_count/eval_workers).",
    )
    parser.add_argument("--quiet-runs", action="store_true", help="Suppress verbose solver logs.")
    args = parser.parse_args()

    if int(args.eval_workers) <= 0:
        cpu = os.cpu_count() or 2
        args.eval_workers = max(1, cpu - 1)
    if int(args.omp_threads) <= 0:
        cpu = os.cpu_count() or 2
        args.omp_threads = max(1, cpu // max(1, int(args.eval_workers)))
    return args


def _load_json(path: Path) -> dict[str, Any]:
    """Carrega um arquivo JSON e devolve o payload como dicionario."""
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]], preferred_cols: list[str] | None = None) -> None:
    """Grava linhas tabulares em CSV preservando uma ordem estavel de colunas."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pref = preferred_cols or []
    keys = set(pref)
    for row in rows:
        keys.update(row.keys())
    if not keys:
        path.write_text("", encoding="utf-8")
        return
    extras = sorted(k for k in keys if k not in pref)
    headers = pref + extras
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({h: row.get(h, "") for h in headers})


def _resolve_bool(raw: str, payload: dict[str, Any], key: str, default: bool = False) -> bool:
    """Resolve uma flag booleana usando argumento explicito, payload ou default."""
    if raw == "true":
        return True
    if raw == "false":
        return False
    return bool(payload.get(key, default))


def _coerce_params_from_row(row: pd.Series) -> dict[str, float | int]:
    """Converte params from row para tipos numericos estaveis."""
    params: dict[str, float | int] = {}
    for key, value in row.items():
        if not str(key).startswith("param_"):
            continue
        if pd.isna(value):
            continue
        pkey = str(key)[len("param_") :]
        if pkey in INT_PARAM_KEYS:
            params[pkey] = int(round(float(value)))
        else:
            params[pkey] = float(value)
    return params


def _resolve_model_path(tuning_dir: Path, value: str | Path) -> Path:
    """Resolve o caminho do checkpoint DQN relativo ao diretorio de tuning."""
    path = Path(value)
    if path.exists():
        return path.resolve()
    candidate = (tuning_dir / path).resolve()
    return candidate


def _parse_trial_filter(raw: str) -> set[int] | None:
    """Interpreta e valida trial filter recebido como entrada do script."""
    if not raw.strip():
        return None
    return {int(x.strip()) for x in raw.split(",") if x.strip()}


def _load_candidates(tuning_dir: Path, args: argparse.Namespace, best_payload: dict[str, Any]) -> list[Candidate]:
    """Carrega candidates a partir dos artefatos de resultado."""
    optuna_path = tuning_dir / "optuna_trials.csv"
    if not optuna_path.exists():
        raise SystemExit(f"Arquivo nao encontrado: {optuna_path}")

    optuna_df = pd.read_csv(optuna_path)
    summary_path = tuning_dir / "trial_summary.csv"
    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    summary_map: dict[int, dict[str, Any]] = {}
    if not summary_df.empty and "trial" in summary_df.columns:
        for _, row in summary_df.iterrows():
            try:
                summary_map[int(row["trial"])] = row.to_dict()
            except Exception:
                continue

    trial_filter = _parse_trial_filter(args.trial_list)
    candidates: list[Candidate] = []

    for _, row in optuna_df.iterrows():
        trial = int(row["trial"])
        state = str(row.get("state", "")).upper()
        if args.candidate_source == "best" and trial != int(best_payload.get("best_trial", -1)):
            continue
        if args.candidate_source == "complete-existing" and state != "COMPLETE":
            continue
        if trial_filter is not None and trial not in trial_filter:
            continue

        model_raw = row.get("model_path", "")
        if not isinstance(model_raw, str) or not model_raw.strip():
            continue
        model_path = _resolve_model_path(tuning_dir, model_raw)
        if not model_path.exists():
            continue

        srow = summary_map.get(trial, {})
        candidates.append(
            Candidate(
                trial=trial,
                state=state,
                model_path=model_path,
                params=_coerce_params_from_row(row),
                objective_old=float(row["objective"]) if not pd.isna(row.get("objective")) else None,
                train_time_ratio=float(srow.get("train_time_ratio", 0.0) or 0.0),
                action_dim=int(best_payload.get("action_dim", 0)),
                state_dim=int(best_payload.get("state_dim", 14)),
            )
        )

    candidates = sorted(candidates, key=lambda c: (c.trial,))
    if int(args.max_candidates) > 0:
        candidates = candidates[: int(args.max_candidates)]
    return candidates


def _resolve_selected_families(args: argparse.Namespace, best_payload: dict[str, Any], all_families: dict[str, list[Path]]) -> list[str]:
    """Determina quais familias serao usadas na revalidacao."""
    if args.families.strip():
        return [x.strip() for x in args.families.split(",") if x.strip()]
    selected = [str(x) for x in best_payload.get("families_selected", []) if str(x)]
    return selected if selected else sorted(all_families.keys())


def _known_instances_from_payload(best_payload: dict[str, Any]) -> set[str]:
    """Extrai instancias ja usadas em treino/validacao do payload do melhor trial."""
    known: set[str] = set()
    for key in (
        "instances_train_global",
        "instances_validation_global",
        "instances_train",
        "instances_validation",
        "instances_sampled",
    ):
        for item in best_payload.get(key, []) or []:
            known.add(str(Path(str(item)).resolve()))
    for block_key in (
        "instances_sampled_by_family",
        "instances_train_by_family",
        "instances_validation_by_family",
    ):
        block = best_payload.get(block_key, {}) or {}
        if isinstance(block, dict):
            for paths in block.values():
                for item in paths or []:
                    known.add(str(Path(str(item)).resolve()))
    return known


def _resolve_eval_instances(
    args: argparse.Namespace,
    best_payload: dict[str, Any],
) -> tuple[list[Path], dict[str, list[str]]]:
    """Seleciona instancias de holdout para avaliar os checkpoints candidatos."""
    if args.instances.strip():
        resolved = [Path(resolver_arquivo_instancia(x.strip())).resolve() for x in args.instances.split(",") if x.strip()]
        return resolved, {"explicit": [str(p) for p in resolved]}

    families = discover_families()
    selected_families = _resolve_selected_families(args, best_payload, families)
    known = _known_instances_from_payload(best_payload)
    selected_by_family: dict[str, list[str]] = {}
    out: list[Path] = []

    for idx, fam in enumerate(selected_families):
        if fam not in families:
            continue
        available = [p.resolve() for p in families[fam]]
        if not args.include_known_instances:
            available = [p for p in available if str(p) not in known]
        sampled = sample_paths(available, int(args.max_instances_per_family), int(args.seed) + idx * 9973)
        sampled = [Path(p).resolve() for p in sampled]
        if sampled:
            out.extend(sampled)
            selected_by_family[fam] = [str(p) for p in sampled]

    return out, selected_by_family


def _instance_family_lookup(paths_by_family: dict[str, list[str]]) -> dict[str, str]:
    """Cria mapa caminho-da-instancia para nome da familia correspondente."""
    mapping: dict[str, str] = {}
    for fam, paths in paths_by_family.items():
        for p in paths:
            mapping[str(Path(p).resolve())] = fam
    return mapping


def _resolve_eval_seeds(args: argparse.Namespace, best_payload: dict[str, Any]) -> list[int]:
    """Resolve sementes de avaliacao a partir da CLI ou do payload salvo."""
    if args.seeds.strip():
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        if not seeds:
            raise SystemExit("--seeds informado, mas vazio apos parse.")
        return seeds
    payload_seeds = [int(x) for x in best_payload.get("seeds", [])]
    return payload_seeds if payload_seeds else [42, 43]


def main() -> None:
    """Executa o fluxo principal do script a partir dos argumentos de linha de comando."""
    args = _parse_args()
    if args.quiet_runs:
        logging.getLogger("alns_dqn.alns.engine").setLevel(logging.ERROR)
        logging.getLogger("tune_dqn").setLevel(logging.ERROR)

    tuning_dir = Path(args.tuning_dir).resolve()
    if not tuning_dir.exists():
        raise SystemExit(f"Diretorio nao encontrado: {tuning_dir}")

    best_config_path = tuning_dir / "best_config.json"
    if not best_config_path.exists():
        raise SystemExit(f"Arquivo nao encontrado: {best_config_path}")
    best_payload = _load_json(best_config_path)

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir.strip()
        else (tuning_dir / "revalidation_extra_holdout").resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = _load_candidates(tuning_dir, args, best_payload)
    if not candidates:
        raise SystemExit("Nenhum checkpoint elegivel encontrado para revalidacao.")

    eval_instances, selected_by_family = _resolve_eval_instances(args, best_payload)
    if not eval_instances:
        raise SystemExit("Nenhuma instancia de holdout encontrada para revalidacao.")

    instance_family = _instance_family_lookup(selected_by_family)
    eval_seeds = _resolve_eval_seeds(args, best_payload)
    num_iter = (
        int(args.num_iteracoes_eval)
        if int(args.num_iteracoes_eval) > 0
        else int(best_payload.get("num_iteracoes_eval", 120))
    )
    use_3opt = _resolve_bool(args.use_3opt, best_payload, "use_3opt", default=False)
    force_all = _resolve_bool(args.force_all_heuristics, best_payload, "all_heuristics_forced", default=True)

    eval_args = SimpleNamespace(
        num_iteracoes_eval=int(num_iter),
        use_3opt=bool(use_3opt),
        quiet_runs=bool(args.quiet_runs),
        eval_workers=int(args.eval_workers),
        seed_mode=str(args.seed_mode),
        omp_threads=int(args.omp_threads),
        time_weight=float(args.time_weight),
        std_weight=float(args.std_weight),
        train_time_weight=float(args.train_time_weight),
        failure_penalty=float(args.failure_penalty),
    )

    baseline, baseline_rows, info_ref = build_baseline(
        family="REVALIDATION",
        instances=eval_instances,
        seeds=eval_seeds,
        args=eval_args,
        force_all=bool(force_all),
        phase="extra_holdout",
    )
    if not baseline:
        raise SystemExit("Baseline falhou para todos os pares de revalidacao.")

    pair_keys = sorted(baseline.keys())
    run_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    instance_summary_rows: list[dict[str, Any]] = []

    for rank_input, cand in enumerate(candidates, start=1):
        eval_raw = _execute_eval_pairs_model(
            pairs=pair_keys,
            model_path=cand.model_path,
            params=cand.params,
            action_dim=int(cand.action_dim or info_ref.get("action_dim", 0)),
            state_dim=int(cand.state_dim or info_ref.get("state_dim", 14)),
            destroy_count=int(info_ref.get("destroy_count", 0)),
            repair_count=int(info_ref.get("repair_count", 0)),
            args=eval_args,
            force_all=bool(force_all),
        )

        rel_gaps: list[float] = []
        time_ratios: list[float] = []
        failures = 0
        per_instance: dict[str, list[dict[str, float]]] = {}

        for inst, seed in pair_keys:
            base_cost, base_time = baseline[(inst, seed)]
            fam = instance_family.get(str(Path(inst).resolve()), "")
            row: dict[str, Any] = {
                "candidate_rank_input": int(rank_input),
                "trial": int(cand.trial),
                "state": str(cand.state),
                "candidate_model_path": str(cand.model_path),
                "family": fam,
                "instance": inst,
                "instance_name": Path(inst).name,
                "seed": int(seed),
                "status": "ok",
                "baseline_cost": float(base_cost),
                "baseline_time_sec": float(base_time),
                "original_objective": cand.objective_old,
                "train_time_ratio": float(cand.train_time_ratio),
            }
            item = eval_raw.get((inst, seed), {"status": "error", "error": "MissingResult"})
            if item.get("status") == "ok":
                cost = float(item["cost"])
                time_sec = float(item["time_sec"])
                rel_gap = (cost - base_cost) / max(abs(base_cost), 1e-9)
                time_ratio = time_sec / max(base_time, 1e-9)
                rel_gaps.append(rel_gap)
                time_ratios.append(time_ratio)
                per_instance.setdefault(inst, []).append({"rel_gap": rel_gap, "time_ratio": time_ratio})
                row.update(
                    {
                        "cost": cost,
                        "time_sec": time_sec,
                        "rel_gap": rel_gap,
                        "time_ratio": time_ratio,
                    }
                )
            else:
                failures += 1
                row["status"] = "error"
                row["error"] = item.get("error", "UnknownError")
            row.update({f"param_{k}": v for k, v in cand.params.items()})
            run_rows.append(row)

        revalidation_objective = compute_obj(
            rel_gaps=rel_gaps,
            time_ratios=time_ratios,
            train_time_ratio=float(cand.train_time_ratio),
            args=eval_args,
            failures=int(failures),
        )
        summary_rows.append(
            {
                "trial": int(cand.trial),
                "state": str(cand.state),
                "candidate_model_path": str(cand.model_path),
                "original_objective": cand.objective_old,
                "revalidation_objective": float(revalidation_objective),
                "mean_rel_gap": float(np.mean(rel_gaps)) if rel_gaps else float("nan"),
                "std_rel_gap": float(np.std(rel_gaps)) if rel_gaps else float("nan"),
                "mean_time_ratio": float(np.mean(time_ratios)) if time_ratios else float("nan"),
                "train_time_ratio": float(cand.train_time_ratio),
                "failures": int(failures),
                "n_pairs": int(len(pair_keys)),
                **{f"param_{k}": v for k, v in cand.params.items()},
            }
        )

        for inst, values in sorted(per_instance.items()):
            fam = instance_family.get(str(Path(inst).resolve()), "")
            rel_vals = [float(v["rel_gap"]) for v in values]
            time_vals = [float(v["time_ratio"]) for v in values]
            instance_summary_rows.append(
                {
                    "trial": int(cand.trial),
                    "state": str(cand.state),
                    "family": fam,
                    "instance": inst,
                    "instance_name": Path(inst).name,
                    "mean_rel_gap": float(np.mean(rel_vals)) if rel_vals else float("nan"),
                    "std_rel_gap": float(np.std(rel_vals)) if rel_vals else float("nan"),
                    "mean_time_ratio": float(np.mean(time_vals)) if time_vals else float("nan"),
                    "n_runs": int(len(values)),
                }
            )

    summary_rows = sorted(summary_rows, key=lambda r: float(r["revalidation_objective"]))
    best = summary_rows[0]

    baseline_csv = output_dir / "revalidation_baseline.csv"
    runs_csv = output_dir / "revalidation_runs.csv"
    summary_csv = output_dir / "revalidation_summary.csv"
    instance_summary_csv = output_dir / "revalidation_instance_summary.csv"
    best_json = output_dir / "revalidation_best_config.json"

    _write_csv(
        baseline_csv,
        baseline_rows,
        preferred_cols=[
            "family",
            "phase",
            "instance",
            "seed",
            "status",
            "cost",
            "time_sec",
            "destroy_count",
            "repair_count",
            "action_dim",
            "state_dim",
            "error",
        ],
    )
    _write_csv(
        runs_csv,
        run_rows,
        preferred_cols=[
            "candidate_rank_input",
            "trial",
            "state",
            "candidate_model_path",
            "family",
            "instance",
            "instance_name",
            "seed",
            "status",
            "cost",
            "time_sec",
            "baseline_cost",
            "baseline_time_sec",
            "rel_gap",
            "time_ratio",
            "original_objective",
            "train_time_ratio",
            "error",
        ],
    )
    _write_csv(
        summary_csv,
        summary_rows,
        preferred_cols=[
            "trial",
            "state",
            "candidate_model_path",
            "original_objective",
            "revalidation_objective",
            "mean_rel_gap",
            "std_rel_gap",
            "mean_time_ratio",
            "train_time_ratio",
            "failures",
            "n_pairs",
        ],
    )
    _write_csv(
        instance_summary_csv,
        instance_summary_rows,
        preferred_cols=[
            "trial",
            "state",
            "family",
            "instance",
            "instance_name",
            "mean_rel_gap",
            "std_rel_gap",
            "mean_time_ratio",
            "n_runs",
        ],
    )

    payload = {
        "selection_mode": "extra_holdout_revalidation_without_retraining",
        "source_tuning_dir": str(tuning_dir),
        "candidate_source": str(args.candidate_source),
        "best_trial_original": int(best_payload.get("best_trial", -1)),
        "best_trial_revalidation": int(best["trial"]),
        "best_model_path_revalidation": str(best["candidate_model_path"]),
        "best_revalidation_objective": float(best["revalidation_objective"]),
        "best_original_objective": best.get("original_objective"),
        "eval_setup": {
            "instances_explicit": [x.strip() for x in args.instances.split(",") if x.strip()],
            "families": [x.strip() for x in (args.families.split(",") if args.families.strip() else best_payload.get("families_selected", [])) if str(x).strip()],
            "selected_instances_by_family": selected_by_family,
            "include_known_instances": bool(args.include_known_instances),
            "seeds": [int(x) for x in eval_seeds],
            "num_iteracoes_eval": int(num_iter),
            "use_3opt": bool(use_3opt),
            "force_all_heuristics": bool(force_all),
            "eval_workers": int(args.eval_workers),
            "seed_mode": str(args.seed_mode),
            "omp_threads": int(args.omp_threads),
            "time_weight": float(args.time_weight),
            "std_weight": float(args.std_weight),
            "train_time_weight": float(args.train_time_weight),
            "failure_penalty": float(args.failure_penalty),
        },
        "num_candidates_evaluated": int(len(summary_rows)),
        "num_pairs_evaluated": int(len(pair_keys)),
        "artifacts": {
            "baseline_csv": str(baseline_csv.resolve()),
            "runs_csv": str(runs_csv.resolve()),
            "summary_csv": str(summary_csv.resolve()),
            "instance_summary_csv": str(instance_summary_csv.resolve()),
            "best_json": str(best_json.resolve()),
        },
    }
    best_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Revalidacao concluida: {best_json}")
    print(f"Melhor trial original: {best_payload.get('best_trial')}")
    print(f"Melhor trial apos revalidacao: {best['trial']}")


if __name__ == "__main__":
    main()
