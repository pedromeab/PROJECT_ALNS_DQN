"""Select one global DQN configuration from per-family tuning artifacts.

This script aggregates DQN candidates from ``results/results_tuning_dqn/<family>``,
evaluates them on a balanced benchmark across selected families and writes:

- ``global_candidate_runs.csv``: run-level records (candidate x instance x seed)
- ``global_candidates_summary.csv``: candidate-level aggregate metrics
- ``global_best_config.json``: selected global best configuration and model
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from tune_dqn import _execute_eval_pairs_model, run_baseline


_INT_PARAM_KEYS = {
    "buffer_capacity",
    "batch_size",
    "target_update_freq",
    "train_episodes_total",
    "train_max_steps",
}


@dataclass
class Candidate:
    """Represents one global-evaluation candidate."""

    candidate_id: str
    source_family: str
    source: str
    params: Dict[str, float | int]
    model_path: Path
    action_dim: int
    state_dim: int
    train_time_ratio: float


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Select one global best DQN configuration.")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/results_tuning_dqn",
        help="Directory containing per-family DQN tuning artifacts.",
    )
    parser.add_argument(
        "--families",
        type=str,
        default="all",
        help="Comma-separated family directory names or 'all'.",
    )
    parser.add_argument(
        "--candidate-source",
        type=str,
        default="topk+best",
        choices=["topk", "best", "topk+best"],
        help="How to build candidate pool from family artifacts.",
    )
    parser.add_argument(
        "--top-k-per-family",
        type=int,
        default=3,
        help="Rows from top_configs.csv per family when topk is enabled.",
    )
    parser.add_argument(
        "--pairs-source",
        type=str,
        default="validation",
        choices=["validation", "train", "both"],
        help="Which instance sets from family best_config to use for global evaluation.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="",
        help="Optional comma-separated seed override. Empty uses family seeds.",
    )
    parser.add_argument(
        "--num-iteracoes-eval",
        type=int,
        default=0,
        help="ALNS iterations per run. <=0 uses max found in best_config files.",
    )
    parser.add_argument(
        "--use-3opt",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
        help="'auto' uses True if any selected family best_config has use_3opt=true.",
    )
    parser.add_argument(
        "--force-all-heuristics",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
        help="'auto' uses True if any selected family best_config has all_heuristics_forced=true.",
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
        help="Runtime mode used during global evaluation.",
    )
    parser.add_argument(
        "--omp-threads",
        type=int,
        default=0,
        help="OMP/MKL/Torch threads per worker. <=0 uses auto(cpu_count-1).",
    )
    parser.add_argument("--quiet-runs", action="store_true", help="Suppress verbose per-step execution logs.")
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=0,
        help="Optional cap after deduplication (0 disables).",
    )
    args = parser.parse_args()
    if int(args.eval_workers) <= 0:
        cpu = os.cpu_count() or 2
        args.eval_workers = max(1, cpu - 1)
    if int(args.omp_threads) <= 0:
        cpu = os.cpu_count() or 2
        args.omp_threads = max(1, cpu // max(1, int(args.eval_workers)))
    return args


def _safe_dir_name(name: str) -> str:
    """Normalize a family display name to directory-style representation."""
    return name.strip().replace(" ", "_")


def _parse_families(results_dir: Path, raw: str) -> List[Path]:
    """Resolve selected family directories."""
    if raw.lower().strip() == "all":
        return sorted([p for p in results_dir.iterdir() if p.is_dir()])

    out: List[Path] = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        cand = results_dir / _safe_dir_name(item)
        if cand.is_dir():
            out.append(cand)
    return out


def _load_json(path: Path) -> Dict[str, Any]:
    """Load JSON file as dictionary."""
    return json.loads(path.read_text(encoding="utf-8"))


def _coerce_params(params: Dict[str, Any]) -> Dict[str, float | int]:
    """Coerce DQN parameter types for stable downstream usage."""
    out: Dict[str, float | int] = {}
    for key, val in params.items():
        if key in _INT_PARAM_KEYS:
            out[key] = int(round(float(val)))
        else:
            out[key] = float(val)
    return out


def _resolve_model_path(results_dir: Path, value: str | Path) -> Path:
    """Resolve model path accepting absolute or results-dir-relative values."""
    p = Path(value)
    if p.exists():
        return p.resolve()
    cand = (results_dir / p).resolve()
    return cand


def _load_topk_candidates(
    results_dir: Path,
    family_dir: Path,
    top_k: int,
    fallback_action_dim: int,
    fallback_state_dim: int,
) -> List[Candidate]:
    """Load candidates from top_configs.csv of one family."""
    top_path = family_dir / "top_configs.csv"
    if not top_path.exists():
        return []

    rows: List[Dict[str, str]] = []
    with top_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    out: List[Candidate] = []
    for row in rows[: max(0, int(top_k))]:
        params: Dict[str, float | int] = {}
        for key, value in row.items():
            if not key.startswith("param_"):
                continue
            if value is None or value == "":
                continue
            p_key = key[len("param_") :]
            params[p_key] = int(round(float(value))) if p_key in _INT_PARAM_KEYS else float(value)

        model_raw = row.get("model_path", "")
        if not model_raw:
            continue
        model_path = _resolve_model_path(results_dir, model_raw)
        if not model_path.exists():
            continue

        rank = row.get("rank", "NA")
        trial = row.get("trial", "NA")
        train_time_ratio = float(row.get("train_train_time_ratio", 0.0) or 0.0)
        out.append(
            Candidate(
                candidate_id=f"{family_dir.name}:topk_r{rank}_t{trial}",
                source_family=family_dir.name,
                source="topk",
                params=_coerce_params(params),
                model_path=model_path,
                action_dim=int(fallback_action_dim),
                state_dim=int(fallback_state_dim),
                train_time_ratio=train_time_ratio,
            )
        )
    return out


def _load_best_candidate(results_dir: Path, family_dir: Path, best_payload: Dict[str, Any]) -> List[Candidate]:
    """Load one candidate from best_config.json of one family."""
    params = best_payload.get("best_params", {})
    model_raw = best_payload.get("best_model_path", "")
    if not params or not model_raw:
        return []

    model_path = _resolve_model_path(results_dir, model_raw)
    if not model_path.exists():
        return []

    return [
        Candidate(
            candidate_id=f"{family_dir.name}:best_t{best_payload.get('best_trial', 'NA')}",
            source_family=family_dir.name,
            source="best",
            params=_coerce_params(params),
            model_path=model_path,
            action_dim=int(best_payload.get("action_dim", 0)),
            state_dim=int(best_payload.get("state_dim", 14)),
            train_time_ratio=float(best_payload.get("top_configs", [{}])[0].get("train_train_time_ratio", 0.0))
            if isinstance(best_payload.get("top_configs"), list)
            else 0.0,
        )
    ]


def _dedupe_candidates(candidates: List[Candidate]) -> List[Candidate]:
    """Deduplicate candidate list by model path then params."""
    seen: Dict[Tuple[str, Tuple[Tuple[str, float], ...]], Candidate] = {}
    for cand in candidates:
        pkey = tuple(sorted((k, float(v)) for k, v in cand.params.items()))
        key = (str(cand.model_path), pkey)
        if key not in seen:
            seen[key] = cand
    return list(seen.values())


def _resolve_pairs(
    family_dir: Path,
    best_payload: Dict[str, Any],
    pairs_source: str,
    seeds_override: List[int] | None,
) -> List[Tuple[str, int, str]]:
    """Build (instance, seed, family) tuples for global evaluation."""
    instances: List[str] = []
    if pairs_source in {"validation", "both"}:
        instances.extend(best_payload.get("instances_validation", []))
    if pairs_source in {"train", "both"}:
        instances.extend(best_payload.get("instances_train", []))
    if not instances:
        instances.extend(best_payload.get("instances_sampled", []))

    seeds = seeds_override if seeds_override else [int(x) for x in best_payload.get("seeds", [42])]
    fam_name = str(best_payload.get("family", family_dir.name))
    return [(str(inst), int(seed), fam_name) for inst in instances for seed in seeds]


def _resolve_bool(raw: str, payloads: Iterable[Dict[str, Any]], key: str, default: bool = False) -> bool:
    """Resolve bool option from explicit value or payload inspection."""
    if raw == "true":
        return True
    if raw == "false":
        return False
    values = [bool(p.get(key, default)) for p in payloads]
    return any(values) if values else default


def _resolve_num_iter(raw_value: int, payloads: Iterable[Dict[str, Any]]) -> int:
    """Resolve evaluation ALNS iterations."""
    if int(raw_value) > 0:
        return int(raw_value)
    vals = [int(p.get("num_iteracoes_eval", 0)) for p in payloads if int(p.get("num_iteracoes_eval", 0)) > 0]
    return max(vals) if vals else 120


def _objective(
    rel_gaps: List[float],
    time_ratios: List[float],
    train_time_ratio: float,
    failures: int,
    time_weight: float,
    std_weight: float,
    train_time_weight: float,
    failure_penalty: float,
) -> float:
    """Compute objective combining quality, runtime, train-time and failures."""
    if not rel_gaps:
        return 1e9 + failures * float(failure_penalty)
    return (
        float(np.mean(rel_gaps))
        + float(time_weight) * float(np.mean(time_ratios))
        + float(std_weight) * float(np.std(rel_gaps))
        + float(train_time_weight) * float(train_time_ratio)
        + failures * float(failure_penalty)
    )


def _write_csv(path: Path, rows: List[Dict[str, Any]], preferred_cols: List[str] | None = None) -> None:
    """Write rows to CSV with stable headers."""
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


def _run_baseline_pair_safe(
    inst_path: str,
    seed: int,
    num_iter: int,
    use_3opt: bool,
    force_all: bool,
    quiet_runs: bool,
    seed_mode: str,
    omp_threads: int,
) -> Dict[str, Any]:
    """Run one baseline pair and always return serializable payload."""
    try:
        cost, elapsed, _ = run_baseline(
            inst_path=inst_path,
            seed=seed,
            num_iter=num_iter,
            use_3opt=use_3opt,
            force_all=force_all,
            quiet=quiet_runs,
            seed_mode=seed_mode,
            omp_threads=omp_threads,
        )
        return {"status": "ok", "cost": float(cost), "time_sec": float(elapsed)}
    except Exception as exc:
        return {"status": "error", "error": f"{exc.__class__.__name__}: {exc}"}


def main() -> None:
    """Run global candidate selection for DQN artifacts and persist outputs."""
    args = _parse_args()
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        raise SystemExit(f"Diretorio nao encontrado: {results_dir}")

    family_dirs = _parse_families(results_dir, args.families)
    if not family_dirs:
        raise SystemExit("Nenhuma familia valida encontrada no results_dir.")

    seeds_override = None
    if args.seeds.strip():
        seeds_override = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        if not seeds_override:
            raise SystemExit("--seeds informado, mas vazio apos parse.")

    best_payloads: List[Dict[str, Any]] = []
    eval_pairs: List[Tuple[str, int, str]] = []
    candidates: List[Candidate] = []

    for fdir in family_dirs:
        best_path = fdir / "best_config.json"
        if not best_path.exists():
            continue
        payload = _load_json(best_path)
        best_payloads.append(payload)
        eval_pairs.extend(_resolve_pairs(fdir, payload, args.pairs_source, seeds_override))

        action_dim = int(payload.get("action_dim", 0))
        state_dim = int(payload.get("state_dim", 14))
        if args.candidate_source in {"topk", "topk+best"}:
            candidates.extend(
                _load_topk_candidates(
                    results_dir=results_dir,
                    family_dir=fdir,
                    top_k=args.top_k_per_family,
                    fallback_action_dim=action_dim,
                    fallback_state_dim=state_dim,
                )
            )
        if args.candidate_source in {"best", "topk+best"}:
            candidates.extend(_load_best_candidate(results_dir, fdir, payload))

    if not eval_pairs:
        raise SystemExit("Nenhum par (instancia, seed) encontrado para avaliacao global.")
    if not candidates:
        raise SystemExit("Nenhum candidato valido encontrado (verifique modelos salvos).")

    candidates = _dedupe_candidates(candidates)
    if args.max_candidates > 0:
        candidates = candidates[: int(args.max_candidates)]

    num_iter = _resolve_num_iter(args.num_iteracoes_eval, best_payloads)
    use_3opt = _resolve_bool(args.use_3opt, best_payloads, "use_3opt", default=False)
    force_all = _resolve_bool(args.force_all_heuristics, best_payloads, "all_heuristics_forced", default=True)
    eval_args = SimpleNamespace(
        num_iteracoes_eval=int(num_iter),
        use_3opt=bool(use_3opt),
        quiet_runs=bool(args.quiet_runs),
        eval_workers=int(args.eval_workers),
        seed_mode=str(args.seed_mode),
        omp_threads=int(args.omp_threads),
    )

    pair_keys = [(inst, seed) for inst, seed, _ in eval_pairs]
    pair_to_family = {(inst, seed): fam for inst, seed, fam in eval_pairs}
    families = sorted({fam for _, _, fam in eval_pairs})

    baseline_ok: Dict[Tuple[str, int], Tuple[float, float]] = {}
    if args.eval_workers <= 1 or len(pair_keys) <= 1:
        raw = {
            (inst, seed): _run_baseline_pair_safe(
                inst_path=inst,
                seed=seed,
                num_iter=int(num_iter),
                use_3opt=bool(use_3opt),
                force_all=bool(force_all),
                quiet_runs=bool(args.quiet_runs),
                seed_mode=str(args.seed_mode),
                omp_threads=int(args.omp_threads),
            )
            for inst, seed in pair_keys
        }
    else:
        raw = {}
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.eval_workers, mp_context=ctx) as ex:
            fut = {
                ex.submit(
                    _run_baseline_pair_safe,
                    inst,
                    seed,
                    int(num_iter),
                    bool(use_3opt),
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
                except Exception as exc:
                    raw[key] = {"status": "error", "error": f"{exc.__class__.__name__}: {exc}"}

    for key, item in raw.items():
        if item.get("status") == "ok":
            baseline_ok[key] = (float(item["cost"]), float(item["time_sec"]))
    if not baseline_ok:
        raise SystemExit("Baseline global falhou para todos os pares.")

    run_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for idx, cand in enumerate(candidates, start=1):
        if not cand.model_path.exists():
            continue
        eval_raw = _execute_eval_pairs_model(
            pairs=pair_keys,
            model_path=cand.model_path,
            params=cand.params,
            action_dim=int(cand.action_dim),
            state_dim=int(cand.state_dim),
            args=eval_args,
            force_all=force_all,
        )

        family_scores: Dict[str, float] = {}
        total_rel: List[float] = []
        total_time: List[float] = []
        total_fail = 0

        for fam in families:
            fam_rel: List[float] = []
            fam_time: List[float] = []
            fam_fail = 0
            for inst, seed in pair_keys:
                if pair_to_family.get((inst, seed)) != fam:
                    continue
                if (inst, seed) not in baseline_ok:
                    continue
                b_cost, b_time = baseline_ok[(inst, seed)]
                row: Dict[str, Any] = {
                    "candidate_rank_input": idx,
                    "candidate_id": cand.candidate_id,
                    "source_family": cand.source_family,
                    "source": cand.source,
                    "candidate_model_path": str(cand.model_path),
                    "family": fam,
                    "instance": inst,
                    "seed": seed,
                    "status": "ok",
                    "baseline_cost": b_cost,
                    "baseline_time_sec": b_time,
                }
                item = eval_raw.get((inst, seed), {"status": "error", "error": "MissingResult"})
                if item.get("status") == "ok":
                    c_cost = float(item["cost"])
                    c_time = float(item["time_sec"])
                    rel_gap = (float(c_cost) - b_cost) / max(abs(b_cost), 1e-9)
                    time_ratio = float(c_time) / max(b_time, 1e-9)
                    fam_rel.append(rel_gap)
                    fam_time.append(time_ratio)
                    total_rel.append(rel_gap)
                    total_time.append(time_ratio)
                    row["cost"] = float(c_cost)
                    row["time_sec"] = float(c_time)
                    row["rel_gap"] = rel_gap
                    row["time_ratio"] = time_ratio
                else:
                    fam_fail += 1
                    total_fail += 1
                    row["status"] = "error"
                    row["error"] = item.get("error", "UnknownError")
                row.update({f"param_{k}": v for k, v in cand.params.items()})
                run_rows.append(row)

            family_scores[fam] = _objective(
                rel_gaps=fam_rel,
                time_ratios=fam_time,
                train_time_ratio=float(cand.train_time_ratio),
                failures=int(fam_fail),
                time_weight=args.time_weight,
                std_weight=args.std_weight,
                train_time_weight=args.train_time_weight,
                failure_penalty=args.failure_penalty,
            )

        balanced_score = float(np.mean(list(family_scores.values()))) if family_scores else 1e9
        unbalanced_score = _objective(
            rel_gaps=total_rel,
            time_ratios=total_time,
            train_time_ratio=float(cand.train_time_ratio),
            failures=int(total_fail),
            time_weight=args.time_weight,
            std_weight=args.std_weight,
            train_time_weight=args.train_time_weight,
            failure_penalty=args.failure_penalty,
        )

        summary: Dict[str, Any] = {
            "candidate_id": cand.candidate_id,
            "source_family": cand.source_family,
            "source": cand.source,
            "candidate_model_path": str(cand.model_path),
            "global_score_balanced": balanced_score,
            "global_score_unbalanced": unbalanced_score,
            "n_families": len(family_scores),
            "total_failures": int(total_fail),
            "candidate_train_time_ratio": float(cand.train_time_ratio),
            "mean_rel_gap_unbalanced": float(np.mean(total_rel)) if total_rel else float("nan"),
            "mean_time_ratio_unbalanced": float(np.mean(total_time)) if total_time else float("nan"),
        }
        for fam in sorted(family_scores):
            summary[f"score_family_{fam}"] = family_scores[fam]
        summary.update({f"param_{k}": v for k, v in cand.params.items()})
        summary_rows.append(summary)

    if not summary_rows:
        raise SystemExit("Nenhum candidato pode ser avaliado (checagem de modelos/caminhos falhou).")

    summary_rows = sorted(summary_rows, key=lambda x: float(x["global_score_balanced"]))
    best = summary_rows[0]

    out_json = results_dir / "global_best_config.json"
    out_runs_csv = results_dir / "global_candidate_runs.csv"
    out_summary_csv = results_dir / "global_candidates_summary.csv"

    payload = {
        "selection_mode": "global_balanced_family_objective_dqn",
        "best_candidate_id": best["candidate_id"],
        "best_source_family": best["source_family"],
        "best_source": best["source"],
        "best_model_path": best["candidate_model_path"],
        "global_score_balanced": best["global_score_balanced"],
        "global_score_unbalanced": best["global_score_unbalanced"],
        "best_params": {k[len("param_") :]: best[k] for k in best if k.startswith("param_")},
        "eval_setup": {
            "results_dir": str(results_dir.resolve()),
            "families": [d.name for d in family_dirs],
            "pairs_source": args.pairs_source,
            "seeds_override": seeds_override,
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
        "num_candidates_evaluated": len(summary_rows),
        "num_pairs_evaluated": len(pair_keys),
        "artifacts": {
            "global_candidate_runs_csv": str(out_runs_csv.resolve()),
            "global_candidates_summary_csv": str(out_summary_csv.resolve()),
            "global_best_config_json": str(out_json.resolve()),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _write_csv(
        out_runs_csv,
        run_rows,
        preferred_cols=[
            "candidate_rank_input",
            "candidate_id",
            "source_family",
            "source",
            "candidate_model_path",
            "family",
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
    _write_csv(
        out_summary_csv,
        summary_rows,
        preferred_cols=[
            "candidate_id",
            "source_family",
            "source",
            "candidate_model_path",
            "global_score_balanced",
            "global_score_unbalanced",
            "n_families",
            "total_failures",
            "candidate_train_time_ratio",
            "mean_rel_gap_unbalanced",
            "mean_time_ratio_unbalanced",
        ],
    )
    print(f"Global best DQN selecionado: {out_json}")


if __name__ == "__main__":
    main()
