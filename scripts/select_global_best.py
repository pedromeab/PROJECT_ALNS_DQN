"""Select one global ALNS hyperparameter set from family tuning artifacts.

This script builds candidate parameter sets from per-family results under
``results/results_tuning`` and evaluates them on a balanced benchmark across
families. It then writes:

- ``global_candidate_runs.csv``: run-level records (candidate x instance x seed)
- ``global_candidates_summary.csv``: per-candidate aggregate metrics
- ``global_best_config.json``: selected global best parameter set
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
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from tune_alns import _default_params, _run_one  # Reuse the exact ALNS execution path.


_PARAM_INT_KEYS = {"iter_no_improvement_limit", "phi"}


@dataclass
class Candidate:
    """Represents one hyperparameter candidate to evaluate globally."""

    candidate_id: str
    source_family: str
    source: str
    params: Dict[str, float]


def _resolve_worker_count(requested: int) -> int:
    """Resolve worker count where values <= 0 map to ``cpu_count - 1``."""
    if requested <= 0:
        cpu = os.cpu_count() or 2
        return max(1, cpu - 1)
    return max(1, requested)


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for global-best selection."""
    parser = argparse.ArgumentParser(description="Select one global best ALNS hyperparameter set.")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/results_tuning",
        help="Directory containing per-family tuning artifacts.",
    )
    parser.add_argument(
        "--families",
        type=str,
        default="all",
        help="Comma-separated family names (directory names) or 'all'.",
    )
    parser.add_argument(
        "--candidate-source",
        type=str,
        default="topk+best",
        choices=["topk", "best", "topk+best"],
        help="How to build the candidate pool.",
    )
    parser.add_argument(
        "--top-k-per-family",
        type=int,
        default=3,
        help="How many rows from top_configs.csv to include per family.",
    )
    parser.add_argument(
        "--pairs-source",
        type=str,
        default="validation",
        choices=["validation", "train", "both"],
        help="Which instance sets from best_config.json to use for global evaluation.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="",
        help="Optional comma-separated seeds override. Empty uses family best_config seeds.",
    )
    parser.add_argument(
        "--num-iteracoes",
        type=int,
        default=0,
        help="ALNS iterations per run. <=0 uses max value found in best_config files.",
    )
    parser.add_argument(
        "--use-3opt",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
        help="'auto' uses True if any selected family best_config has use_3opt=true.",
    )
    parser.add_argument("--time-weight", type=float, default=0.05, help="Time-ratio weight in objective.")
    parser.add_argument("--std-weight", type=float, default=0.10, help="Std-gap weight in objective.")
    parser.add_argument("--failure-penalty", type=float, default=10.0, help="Penalty per failed run.")
    parser.add_argument("--eval-workers", type=int, default=1, help="Parallel workers for run evaluations.")
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=0,
        help="Optional cap on number of candidates after dedup (0 disables).",
    )
    args = parser.parse_args()
    args.eval_workers = _resolve_worker_count(int(args.eval_workers))
    return args


def _safe_dir_name(name: str) -> str:
    """Convert family display name to filesystem directory name used in results."""
    return name.strip().replace(" ", "_")


def _parse_families_arg(results_dir: Path, raw: str) -> List[str]:
    """Resolve user family selector into concrete directory names."""
    if raw.lower().strip() == "all":
        return sorted([p.name for p in results_dir.iterdir() if p.is_dir()])
    return [_safe_dir_name(x) for x in raw.split(",") if x.strip()]


def _load_json(path: Path) -> Dict[str, Any]:
    """Load JSON file as a dictionary."""
    return json.loads(path.read_text(encoding="utf-8"))


def _coerce_params(params: Dict[str, Any]) -> Dict[str, float]:
    """Normalize parameter dictionary numeric types."""
    out: Dict[str, float] = {}
    for key, value in params.items():
        if key in _PARAM_INT_KEYS:
            out[key] = int(round(float(value)))
        else:
            out[key] = float(value)
    return out


def _load_topk_candidates(family_dir: Path, top_k: int) -> List[Candidate]:
    """Load candidate parameter sets from top_configs.csv."""
    top_path = family_dir / "top_configs.csv"
    if not top_path.exists():
        return []

    rows: List[Dict[str, str]] = []
    with top_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    out: List[Candidate] = []
    for row in rows[: max(0, top_k)]:
        params: Dict[str, Any] = {}
        for key, value in row.items():
            if not key.startswith("param_"):
                continue
            if value == "" or value is None:
                continue
            params[key[len("param_") :]] = float(value)
        if not params:
            continue
        trial = row.get("trial", "NA")
        rank = row.get("rank", "NA")
        out.append(
            Candidate(
                candidate_id=f"{family_dir.name}:topk_r{rank}_t{trial}",
                source_family=family_dir.name,
                source="topk",
                params=_coerce_params(params),
            )
        )
    return out


def _load_best_candidate(family_dir: Path) -> List[Candidate]:
    """Load one candidate parameter set from best_config.json."""
    best_path = family_dir / "best_config.json"
    if not best_path.exists():
        return []
    payload = _load_json(best_path)
    params = payload.get("best_params", {})
    if not params:
        return []
    return [
        Candidate(
            candidate_id=f"{family_dir.name}:best_t{payload.get('best_trial', 'NA')}",
            source_family=family_dir.name,
            source="best",
            params=_coerce_params(params),
        )
    ]


def _dedupe_candidates(candidates: List[Candidate]) -> List[Candidate]:
    """Deduplicate candidates by exact parameter tuple."""
    seen: Dict[Tuple[Tuple[str, float], ...], Candidate] = {}
    for cand in candidates:
        key = tuple(sorted((k, float(v)) for k, v in cand.params.items()))
        if key not in seen:
            seen[key] = cand
    return list(seen.values())


def _resolve_pairs_from_best_config(
    family_dir: Path,
    pairs_source: str,
    seeds_override: List[int] | None,
) -> List[Tuple[str, int, str]]:
    """Build evaluation pairs (instance_path, seed, family_name)."""
    best_path = family_dir / "best_config.json"
    payload = _load_json(best_path)

    instances: List[str] = []
    if pairs_source in {"validation", "both"}:
        instances.extend(payload.get("instances_validation", []))
    if pairs_source in {"train", "both"}:
        instances.extend(payload.get("instances_train", []))

    if not instances:
        instances.extend(payload.get("instances_sampled", []))

    seeds = seeds_override if seeds_override else [int(x) for x in payload.get("seeds", [42])]
    family_name = str(payload.get("family", family_dir.name))
    pairs: List[Tuple[str, int, str]] = []
    for inst in instances:
        for seed in seeds:
            pairs.append((str(inst), int(seed), family_name))
    return pairs


def _resolve_num_iteracoes(best_payloads: Iterable[Dict[str, Any]], user_value: int) -> int:
    """Resolve ALNS iteration count for global evaluation."""
    if user_value > 0:
        return int(user_value)
    values = [int(p.get("num_iteracoes", 0)) for p in best_payloads if int(p.get("num_iteracoes", 0)) > 0]
    return max(values) if values else 120


def _resolve_use_3opt(best_payloads: Iterable[Dict[str, Any]], raw: str) -> bool:
    """Resolve use_3opt flag for global evaluation."""
    if raw == "true":
        return True
    if raw == "false":
        return False
    return any(bool(p.get("use_3opt", False)) for p in best_payloads)


def _run_one_safe(instance_path: str, seed: int, params: Dict[str, float], num_iteracoes: int, use_3opt: bool) -> Dict[str, Any]:
    """Run one ALNS execution and always return a serializable payload."""
    try:
        cost, elapsed = _run_one(Path(instance_path), seed, params, num_iteracoes, use_3opt)
        return {"status": "ok", "cost": float(cost), "time_sec": float(elapsed)}
    except Exception as exc:
        return {"status": "error", "error": f"{exc.__class__.__name__}: {exc}"}


def _execute_pairs(
    pair_keys: List[Tuple[str, int]],
    params: Dict[str, float],
    num_iteracoes: int,
    use_3opt: bool,
    eval_workers: int,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Execute all pairs sequentially or in parallel process workers."""
    if eval_workers <= 1 or len(pair_keys) <= 1:
        return {
            (inst, seed): _run_one_safe(inst, seed, params, num_iteracoes, use_3opt)
            for inst, seed in pair_keys
        }

    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=eval_workers, mp_context=ctx) as executor:
        futures = {
            executor.submit(_run_one_safe, inst, seed, params, num_iteracoes, use_3opt): (inst, seed)
            for inst, seed in pair_keys
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                out[key] = future.result()
            except Exception as exc:
                out[key] = {"status": "error", "error": f"{exc.__class__.__name__}: {exc}"}
    return out


def _objective_from_arrays(
    rel_gaps: List[float],
    time_ratios: List[float],
    failures: int,
    time_weight: float,
    std_weight: float,
    failure_penalty: float,
) -> float:
    """Compute objective from relative gaps and time ratios."""
    if not rel_gaps:
        return 1e9 + failures * failure_penalty
    return (
        float(np.mean(rel_gaps))
        + float(time_weight) * float(np.mean(time_ratios))
        + float(std_weight) * float(np.std(rel_gaps))
        + failures * float(failure_penalty)
    )


def _write_csv(path: Path, rows: List[Dict[str, Any]], preferred_cols: List[str] | None = None) -> None:
    """Write rows to CSV with stable column order."""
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
            writer.writerow({k: row.get(k, "") for k in headers})


def main() -> None:
    """Run global candidate selection and persist outputs."""
    args = _parse_args()
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        raise SystemExit(f"Diretorio nao encontrado: {results_dir}")

    selected_dirs = _parse_families_arg(results_dir, args.families)
    family_dirs = [results_dir / x for x in selected_dirs if (results_dir / x).is_dir()]
    if not family_dirs:
        raise SystemExit("Nenhuma familia valida encontrada no results_dir.")

    seeds_override: List[int] | None = None
    if args.seeds.strip():
        seeds_override = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        if not seeds_override:
            raise SystemExit("Parametro --seeds informado, mas vazio apos parse.")

    candidates: List[Candidate] = []
    best_payloads: List[Dict[str, Any]] = []
    eval_pairs: List[Tuple[str, int, str]] = []

    for fdir in family_dirs:
        best_path = fdir / "best_config.json"
        if not best_path.exists():
            continue
        payload = _load_json(best_path)
        best_payloads.append(payload)
        eval_pairs.extend(_resolve_pairs_from_best_config(fdir, args.pairs_source, seeds_override))

        if args.candidate_source in {"topk", "topk+best"}:
            candidates.extend(_load_topk_candidates(fdir, args.top_k_per_family))
        if args.candidate_source in {"best", "topk+best"}:
            candidates.extend(_load_best_candidate(fdir))

    if not eval_pairs:
        raise SystemExit("Nenhum par (instancia, seed) encontrado para avaliacao global.")
    if not candidates:
        raise SystemExit("Nenhum candidato encontrado a partir das familias selecionadas.")

    candidates = _dedupe_candidates(candidates)
    if args.max_candidates > 0:
        candidates = candidates[: args.max_candidates]

    num_iteracoes = _resolve_num_iteracoes(best_payloads, args.num_iteracoes)
    use_3opt = _resolve_use_3opt(best_payloads, args.use_3opt)

    # Baseline per pair.
    baseline_params = _default_params()
    pair_keys = [(inst, seed) for inst, seed, _ in eval_pairs]
    baseline_raw = _execute_pairs(
        pair_keys=pair_keys,
        params=baseline_params,
        num_iteracoes=num_iteracoes,
        use_3opt=use_3opt,
        eval_workers=args.eval_workers,
    )
    baseline_ok: Dict[Tuple[str, int], Tuple[float, float]] = {}
    for key, item in baseline_raw.items():
        if item.get("status") == "ok":
            baseline_ok[key] = (float(item["cost"]), float(item["time_sec"]))

    if not baseline_ok:
        raise SystemExit("Baseline global falhou para todos os pares.")

    # Candidate evaluation.
    run_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    families = sorted({fam for _, _, fam in eval_pairs})
    pair_to_family = {(inst, seed): fam for inst, seed, fam in eval_pairs}

    for idx, cand in enumerate(candidates, start=1):
        raw = _execute_pairs(
            pair_keys=pair_keys,
            params=cand.params,
            num_iteracoes=num_iteracoes,
            use_3opt=use_3opt,
            eval_workers=args.eval_workers,
        )

        # Metrics per family (balanced global score).
        family_scores: Dict[str, float] = {}
        total_failures = 0
        weighted_rel_gaps: List[float] = []
        weighted_time_ratios: List[float] = []

        for fam in families:
            fam_rel: List[float] = []
            fam_time: List[float] = []
            fam_fail = 0
            fam_runs = 0
            for inst, seed, fam_name in eval_pairs:
                if fam_name != fam:
                    continue
                key = (inst, seed)
                if key not in baseline_ok:
                    continue
                b_cost, b_time = baseline_ok[key]
                item = raw.get(key, {"status": "error", "error": "MissingResult"})
                row: Dict[str, Any] = {
                    "candidate_rank_input": idx,
                    "candidate_id": cand.candidate_id,
                    "source_family": cand.source_family,
                    "source": cand.source,
                    "family": fam_name,
                    "instance": inst,
                    "seed": seed,
                    "status": "ok",
                    "baseline_cost": b_cost,
                    "baseline_time_sec": b_time,
                }
                if item.get("status") == "ok":
                    c_cost = float(item["cost"])
                    c_time = float(item["time_sec"])
                    rel_gap = (c_cost - b_cost) / max(abs(b_cost), 1e-9)
                    time_ratio = c_time / max(b_time, 1e-9)
                    fam_rel.append(rel_gap)
                    fam_time.append(time_ratio)
                    weighted_rel_gaps.append(rel_gap)
                    weighted_time_ratios.append(time_ratio)
                    row["cost"] = c_cost
                    row["time_sec"] = c_time
                    row["rel_gap"] = rel_gap
                    row["time_ratio"] = time_ratio
                else:
                    fam_fail += 1
                    total_failures += 1
                    row["status"] = "error"
                    row["error"] = item.get("error", "UnknownError")
                row.update({f"param_{k}": v for k, v in cand.params.items()})
                run_rows.append(row)
                fam_runs += 1

            family_scores[fam] = _objective_from_arrays(
                rel_gaps=fam_rel,
                time_ratios=fam_time,
                failures=fam_fail,
                time_weight=args.time_weight,
                std_weight=args.std_weight,
                failure_penalty=args.failure_penalty,
            )

        global_score_balanced = float(np.mean(list(family_scores.values()))) if family_scores else 1e9
        global_score_unbalanced = _objective_from_arrays(
            rel_gaps=weighted_rel_gaps,
            time_ratios=weighted_time_ratios,
            failures=total_failures,
            time_weight=args.time_weight,
            std_weight=args.std_weight,
            failure_penalty=args.failure_penalty,
        )

        summary_row: Dict[str, Any] = {
            "candidate_id": cand.candidate_id,
            "source_family": cand.source_family,
            "source": cand.source,
            "global_score_balanced": global_score_balanced,
            "global_score_unbalanced": global_score_unbalanced,
            "n_families": len(family_scores),
            "total_failures": total_failures,
            "mean_rel_gap_unbalanced": float(np.mean(weighted_rel_gaps)) if weighted_rel_gaps else float("nan"),
            "mean_time_ratio_unbalanced": float(np.mean(weighted_time_ratios)) if weighted_time_ratios else float("nan"),
        }
        for fam in sorted(family_scores):
            summary_row[f"score_family_{fam}"] = family_scores[fam]
        summary_row.update({f"param_{k}": v for k, v in cand.params.items()})
        summary_rows.append(summary_row)

    summary_rows = sorted(summary_rows, key=lambda x: float(x["global_score_balanced"]))
    best = summary_rows[0]

    out_json = results_dir / "global_best_config.json"
    out_runs_csv = results_dir / "global_candidate_runs.csv"
    out_summary_csv = results_dir / "global_candidates_summary.csv"

    payload = {
        "selection_mode": "global_balanced_family_objective",
        "best_candidate_id": best["candidate_id"],
        "best_source_family": best["source_family"],
        "best_source": best["source"],
        "global_score_balanced": best["global_score_balanced"],
        "global_score_unbalanced": best["global_score_unbalanced"],
        "best_params": {k[len("param_") :]: best[k] for k in best if k.startswith("param_")},
        "eval_setup": {
            "results_dir": str(results_dir.resolve()),
            "families": [d.name for d in family_dirs],
            "pairs_source": args.pairs_source,
            "seeds_override": seeds_override,
            "num_iteracoes": int(num_iteracoes),
            "use_3opt": bool(use_3opt),
            "eval_workers": int(args.eval_workers),
            "time_weight": float(args.time_weight),
            "std_weight": float(args.std_weight),
            "failure_penalty": float(args.failure_penalty),
        },
        "num_candidates_evaluated": len(summary_rows),
        "num_pairs_evaluated": len(eval_pairs),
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
            "global_score_balanced",
            "global_score_unbalanced",
            "n_families",
            "total_failures",
            "mean_rel_gap_unbalanced",
            "mean_time_ratio_unbalanced",
        ],
    )
    print(f"Global best selecionado: {out_json}")


if __name__ == "__main__":
    main()

