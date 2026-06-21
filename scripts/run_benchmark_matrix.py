"""Build and optionally execute a reproducible ALNS benchmark matrix.

This script creates a fixed matrix of (family, instance, seed) rows and, when
requested, runs ``run_compare.py`` for each row to compare ALNS-only vs
ALNS+DQN under the same seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alns_dqn.config import (
    INSTANCIAS_GRANDE_PORTE_DIR,
    INSTANCIAS_GERAIS_DIR,
    INSTANCIAS_SOLOMON_DIR,
    RESULTS_DIR,
    TRAIN_MODEL_PATH,
)


FAMILY_ALIAS = {
    "a": "Set A",
    "set a": "Set A",
}


def _safe_token(value: str) -> str:
    """Convert arbitrary text to a filesystem-safe token."""
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return token or "item"


def _parse_int_list(raw: str) -> list[int]:
    """Parse comma-separated integers."""
    out = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not out:
        raise ValueError("Lista de seeds vazia.")
    return out


def _canonical_family_name(name: str) -> str:
    """Normalize family aliases to canonical names."""
    key = name.strip().lower()
    return FAMILY_ALIAS.get(key, name.strip())


def _discover_families() -> dict[str, list[Path]]:
    """Discover available families and their instance files."""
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
            if not files:
                continue
            canonical = _canonical_family_name(child.name)
            out.setdefault(canonical, [])
            out[canonical].extend(files)

    # De-duplicate while preserving deterministic order.
    dedup: dict[str, list[Path]] = {}
    for fam, files in out.items():
        seen: set[str] = set()
        uniq: list[Path] = []
        for path in sorted(files, key=lambda p: (str(p).lower(), str(p))):
            s = str(path.resolve())
            if s in seen:
                continue
            seen.add(s)
            uniq.append(path)
        dedup[fam] = uniq

    if INSTANCIAS_GRANDE_PORTE_DIR.exists():
        for child in sorted(INSTANCIAS_GRANDE_PORTE_DIR.iterdir()):
            if not child.is_dir():
                continue
            files = sorted(
                p
                for p in child.rglob("*")
                if p.is_file() and p.suffix.lower() in {".vrp", ".txt"}
            )
            if not files:
                continue
            canonical = _canonical_family_name(child.name)
            seen = {str(p.resolve()) for p in dedup.get(canonical, [])}
            for path in files:
                resolved = str(path.resolve())
                if resolved in seen:
                    continue
                seen.add(resolved)
                dedup.setdefault(canonical, []).append(path)
            dedup[canonical] = sorted(dedup[canonical], key=lambda p: (str(p).lower(), str(p)))
    return dedup


def _dimension_from_instance_header(path: Path) -> int | None:
    """Read DIMENSION from VRP-style headers when available."""
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for _ in range(120):
                line = f.readline()
                if not line:
                    break
                m = re.search(r"^\s*DIMENSION\s*:?\s*(\d+)", line, flags=re.IGNORECASE)
                if m:
                    return int(m.group(1))
    except OSError:
        return None
    return None


def _instance_size_key(path: Path) -> tuple[int, str]:
    """Return sorting key by problem size inferred from header or filename."""
    stem = path.stem
    dimension = _dimension_from_instance_header(path)
    if dimension is not None:
        return dimension, stem.lower()

    m = re.search(r"-n(\d+)", stem, flags=re.IGNORECASE)
    if m:
        return int(m.group(1)), stem.lower()
    m2 = re.search(r"([A-Za-z]\d+)-(\d+)", stem)
    if m2:
        return int(m2.group(2)), stem.lower()
    m3 = re.search(r"(\d+)", stem)
    if m3:
        return int(m3.group(1)), stem.lower()
    return 10**9, stem.lower()


def _select_instances(paths: list[Path], max_n: int) -> list[Path]:
    """Select up to ``max_n`` smallest unique instances by stem name.

    This removes alias duplicates such as ``A`` and ``Set A`` folders that
    may contain the same instance with the same stem.
    """
    ordered = sorted(paths, key=_instance_size_key)
    unique: list[Path] = []
    seen_stems: set[str] = set()
    for path in ordered:
        stem_key = path.stem.strip().lower()
        if stem_key in seen_stems:
            continue
        seen_stems.add(stem_key)
        unique.append(path)

    if max_n <= 0:
        return unique
    return unique[: max(1, int(max_n))]


def _read_instances_file(path: str | Path) -> list[tuple[str, Path]]:
    """Read benchmark instances from a CSV/TXT file.

    CSV files may contain ``family`` and one of ``instance_path``, ``path``,
    ``instance`` or ``filename``. Plain text files are interpreted as one path
    per line and assigned to the synthetic ``Custom`` family.
    """
    list_path = Path(path)
    if not list_path.is_absolute():
        list_path = ROOT / list_path
    if not list_path.exists():
        raise SystemExit(f"Arquivo de instancias nao encontrado: {list_path}")

    text = list_path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise SystemExit(f"Arquivo de instancias vazio: {list_path}")

    items: list[tuple[str, str]] = []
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
            if not raw.strip():
                continue
            family = (row.get("family") or "Custom").strip() or "Custom"
            items.append((_canonical_family_name(family), raw.strip()))
    else:
        for line in text.splitlines():
            raw = line.strip()
            if raw and not raw.lstrip().startswith("#"):
                items.append(("Custom", raw))

    out: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for family, raw in items:
        instance_path = Path(raw)
        if not instance_path.is_absolute():
            instance_path = ROOT / instance_path
        if not instance_path.exists():
            raise SystemExit(f"Instancia listada nao encontrada: {instance_path}")
        resolved = str(instance_path.resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append((family, Path(resolved)))

    if not out:
        raise SystemExit(f"Nenhuma instancia valida encontrada em: {list_path}")
    return out


def _parse_families(raw: str, available: dict[str, list[Path]]) -> list[str]:
    """Resolve user-selected families against discovered families."""
    if raw.strip().lower() == "all":
        fams = sorted(available.keys(), key=lambda x: (x != "Solomon", x.lower()))
        return fams

    selected: list[str] = []
    for token in [x.strip() for x in raw.split(",") if x.strip()]:
        canonical = _canonical_family_name(token)
        if canonical in available and canonical not in selected:
            selected.append(canonical)
            continue
        # Fallback case-insensitive search.
        matches = [f for f in available if f.lower() == canonical.lower()]
        if matches:
            picked = matches[0]
            if picked not in selected:
                selected.append(picked)
    return selected


def _read_compare_delta(compare_csv: Path) -> tuple[float | None, float | None, float | None]:
    """Read delta (DQN-ALNS) and scenario costs from compare CSV."""
    if not compare_csv.exists():
        return None, None, None
    rows = list(csv.DictReader(compare_csv.open("r", encoding="utf-8")))
    by_scenario = {r.get("scenario", ""): r for r in rows}
    if "alns_only" not in by_scenario or "alns_dqn" not in by_scenario:
        return None, None, None
    try:
        alns_cost = float(by_scenario["alns_only"]["best_cost"])
        dqn_cost = float(by_scenario["alns_dqn"]["best_cost"])
    except Exception:
        return None, None, None
    return dqn_cost - alns_cost, alns_cost, dqn_cost


def _read_compare_rows(compare_csv: Path) -> list[dict[str, Any]]:
    """Read raw scenario rows from one compare CSV."""
    if not compare_csv.exists():
        return []
    return list(csv.DictReader(compare_csv.open("r", encoding="utf-8")))


def _write_csv(path: Path, rows: list[dict[str, Any]], cols: list[str]) -> None:
    """Write rows to CSV with fixed columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in cols})


def _execute_benchmark_row(row: dict[str, Any], timeout_sec: int) -> None:
    """Execute one planned benchmark row in-place."""
    cmd = row["_cmd"]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=(None if int(timeout_sec) <= 0 else int(timeout_sec)),
        )
        runtime = round(time.perf_counter() - t0, 6)
        row["runtime_sec"] = runtime
        if proc.returncode != 0:
            row["status"] = "error"
            row["error"] = (proc.stderr or proc.stdout or "unknown error").strip()[:1000]
            return

        delta, alns_cost, dqn_cost = _read_compare_delta(Path(str(row["compare_csv"])))
        row["status"] = "ok"
        row["alns_cost"] = "" if alns_cost is None else alns_cost
        row["dqn_cost"] = "" if dqn_cost is None else dqn_cost
        row["delta_cost_dqn_minus_alns"] = "" if delta is None else delta
    except subprocess.TimeoutExpired:
        row["runtime_sec"] = round(time.perf_counter() - t0, 6)
        row["status"] = "timeout"
        row["error"] = f"timeout>{int(timeout_sec)}s"


def _execute_benchmark_group(group_rows: list[dict[str, Any]], timeout_sec: int) -> int:
    """Execute rows for the same instance sequentially and return count."""
    completed = 0
    for row in group_rows:
        _execute_benchmark_row(row, timeout_sec)
        completed += 1
    return completed


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Build/execute benchmark matrix for ALNS vs ALNS+DQN.")
    parser.add_argument("--families", type=str, default="Solomon,B,E,F,Set A,X")
    parser.add_argument("--max-instances-per-family", type=int, default=3)
    parser.add_argument(
        "--instances-file",
        type=str,
        default="",
        help="CSV/TXT with explicit benchmark instance paths; overrides --families.",
    )
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--model-path", type=str, default=str(TRAIN_MODEL_PATH))
    parser.add_argument("--alns-params-mode", type=str, default="family", choices=["default", "global", "family"])
    parser.add_argument("--dqn-policy-mode", type=str, default="auto", choices=["auto", "pair", "two_head"])
    parser.add_argument("--use-3opt", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Execute each matrix row via run_compare.py.")
    parser.add_argument("--timeout-sec", type=int, default=0, help="Per-row timeout in seconds (0 disables).")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Parallel instance groups when --execute is set. Seeds for the same instance "
            "remain sequential to avoid intermediate-file collisions."
        ),
    )
    parser.add_argument("--output-dir", type=str, default=str(RESULTS_DIR / "results_benchmark"))
    parser.add_argument("--compare-output-dir", type=str, default="")
    return parser


def main() -> None:
    """Generate matrix CSV and optionally execute benchmark rows."""
    args = _build_parser().parse_args()
    started_at = time.time()

    if str(args.instances_file).strip():
        family_to_files: dict[str, list[Path]] = {}
        for family, instance_path in _read_instances_file(args.instances_file):
            family_to_files.setdefault(family, []).append(instance_path)
        selected_families = list(family_to_files.keys())
    else:
        available = _discover_families()
        selected_families = _parse_families(args.families, available)
        if not selected_families:
            raise SystemExit(f"Nenhuma familia valida encontrada em --families='{args.families}'.")
        family_to_files = {
            fam: _select_instances(available.get(fam, []), int(args.max_instances_per_family))
            for fam in selected_families
        }

    seeds = _parse_int_list(args.seeds)
    output_dir = Path(args.output_dir)
    compare_out = Path(args.compare_output_dir) if args.compare_output_dir else (output_dir / "compare_runs")
    compare_out.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    row_id = 0
    for fam in selected_families:
        files = family_to_files.get(fam, [])
        for instance_path in files:
            for seed in seeds:
                row_id += 1
                stem = instance_path.stem
                tag = f"bm_{_safe_token(fam)}_s{seed}"
                prefix = f"{stem}_{tag}"
                compare_csv = compare_out / f"{prefix}_compare.csv"
                compare_json = compare_out / f"{prefix}_compare.json"
                cmd = [
                    sys.executable,
                    str(ROOT / "run_compare.py"),
                    "--instance",
                    str(instance_path),
                    "--seed",
                    str(seed),
                    "--model-path",
                    str(args.model_path),
                    "--alns-params-mode",
                    str(args.alns_params_mode),
                    "--dqn-policy-mode",
                    str(args.dqn_policy_mode),
                    "--output-dir",
                    str(compare_out),
                    "--tag",
                    tag,
                ]
                if args.use_3opt:
                    cmd.append("--use-3opt")

                row: dict[str, Any] = {
                    "row_id": row_id,
                    "family": fam,
                    "instance_name": instance_path.name,
                    "instance_path": str(instance_path.resolve()),
                    "seed": int(seed),
                    "tag": tag,
                    "compare_csv": str(compare_csv),
                    "compare_json": str(compare_json),
                    "command": " ".join(f'"{c}"' if " " in c else c for c in cmd),
                    "status": "planned",
                    "error": "",
                    "runtime_sec": "",
                    "alns_cost": "",
                    "dqn_cost": "",
                    "delta_cost_dqn_minus_alns": "",
                    "_cmd": cmd,
                }

                rows.append(row)

    if args.execute:
        workers = max(1, int(args.workers))
        if workers <= 1:
            for row in rows:
                _execute_benchmark_row(row, int(args.timeout_sec))
        else:
            groups_by_instance: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                groups_by_instance.setdefault(str(row["instance_path"]), []).append(row)
            groups = list(groups_by_instance.values())
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = [ex.submit(_execute_benchmark_group, group, int(args.timeout_sec)) for group in groups]
                done = 0
                for fut in as_completed(futures):
                    done += int(fut.result())
                    print(f"[benchmark] completed {done}/{len(rows)} rows", flush=True)

    matrix_csv = output_dir / "benchmark_matrix.csv"
    matrix_cols = [
        "row_id",
        "family",
        "instance_name",
        "instance_path",
        "seed",
        "tag",
        "compare_csv",
        "compare_json",
        "command",
        "status",
        "error",
        "runtime_sec",
        "alns_cost",
        "dqn_cost",
        "delta_cost_dqn_minus_alns",
    ]
    _write_csv(matrix_csv, rows, matrix_cols)

    summary_rows: list[dict[str, Any]] = []
    for fam in selected_families:
        fam_rows = [r for r in rows if r["family"] == fam and r.get("status") == "ok"]
        deltas = [
            float(r["delta_cost_dqn_minus_alns"])
            for r in fam_rows
            if str(r.get("delta_cost_dqn_minus_alns", "")).strip() != ""
        ]
        dqn_better = sum(1 for d in deltas if d < 0.0)
        alns_better = sum(1 for d in deltas if d > 0.0)
        ties = sum(1 for d in deltas if abs(d) <= 1e-9)
        summary_rows.append(
            {
                "family": fam,
                "planned_runs": sum(1 for r in rows if r["family"] == fam),
                "ok_runs": len(fam_rows),
                "dqn_better_runs": dqn_better,
                "alns_better_runs": alns_better,
                "ties": ties,
                "mean_delta_cost_dqn_minus_alns": (statistics.mean(deltas) if deltas else ""),
                "median_delta_cost_dqn_minus_alns": (statistics.median(deltas) if deltas else ""),
            }
        )

    summary_csv = output_dir / "benchmark_summary.csv"
    _write_csv(
        summary_csv,
        summary_rows,
        [
            "family",
            "planned_runs",
            "ok_runs",
            "dqn_better_runs",
            "alns_better_runs",
            "ties",
            "mean_delta_cost_dqn_minus_alns",
            "median_delta_cost_dqn_minus_alns",
        ],
    )

    all_results_rows: list[dict[str, Any]] = []
    for r in rows:
        cmp_rows = _read_compare_rows(Path(str(r["compare_csv"])))
        if not cmp_rows:
            all_results_rows.append(
                {
                    "row_id": r["row_id"],
                    "family": r["family"],
                    "instance_name": r["instance_name"],
                    "instance_path": r["instance_path"],
                    "seed": r["seed"],
                    "tag": r["tag"],
                    "scenario": "",
                    "use_dqn": "",
                    "dqn_policy_mode": "",
                    "use_3opt": "",
                    "best_cost": "",
                    "total_time_sec": "",
                    "iter_best_found": "",
                    "time_best_found_sec": "",
                    "iterations_executed": "",
                    "accept_rate_better": "",
                    "accept_rate_worse": "",
                    "reject_rate": "",
                    "alns_params_mode": "",
                    "alns_params_source": "",
                    "model_path": "",
                    "result_txt": "",
                    "iter_history_csv": "",
                    "summary_json": "",
                    "scenario_status": "",
                    "scenario_error": "",
                    "run_status": r.get("status", ""),
                    "run_error": r.get("error", ""),
                    "run_runtime_sec": r.get("runtime_sec", ""),
                    "delta_cost_dqn_minus_alns": r.get("delta_cost_dqn_minus_alns", ""),
                    "compare_csv": r["compare_csv"],
                    "compare_json": r["compare_json"],
                }
            )
            continue

        # Build per-scenario consolidated rows in one centralized CSV.
        for c in cmp_rows:
            all_results_rows.append(
                {
                    "row_id": r["row_id"],
                    "family": r["family"],
                    "instance_name": r["instance_name"],
                    "instance_path": r["instance_path"],
                    "seed": r["seed"],
                    "tag": r["tag"],
                    "scenario": c.get("scenario", ""),
                    "use_dqn": c.get("use_dqn", ""),
                    "dqn_policy_mode": c.get("dqn_policy_mode", ""),
                    "use_3opt": c.get("use_3opt", ""),
                    "best_cost": c.get("best_cost", ""),
                    "total_time_sec": c.get("total_time_sec", ""),
                    "iter_best_found": c.get("iter_best_found", ""),
                    "time_best_found_sec": c.get("time_best_found_sec", ""),
                    "iterations_executed": c.get("iterations_executed", ""),
                    "accept_rate_better": c.get("accept_rate_better", ""),
                    "accept_rate_worse": c.get("accept_rate_worse", ""),
                    "reject_rate": c.get("reject_rate", ""),
                    "alns_params_mode": c.get("alns_params_mode", ""),
                    "alns_params_source": c.get("alns_params_source", ""),
                    "model_path": c.get("model_path", ""),
                    "result_txt": c.get("result_txt", ""),
                    "iter_history_csv": c.get("iter_history_csv", ""),
                    "summary_json": c.get("summary_json", ""),
                    "scenario_status": c.get("status", ""),
                    "scenario_error": c.get("error", ""),
                    "run_status": r.get("status", ""),
                    "run_error": r.get("error", ""),
                    "run_runtime_sec": r.get("runtime_sec", ""),
                    "delta_cost_dqn_minus_alns": r.get("delta_cost_dqn_minus_alns", ""),
                    "compare_csv": r["compare_csv"],
                    "compare_json": r["compare_json"],
                }
            )

    all_results_csv = output_dir / "benchmark_all_results.csv"
    _write_csv(
        all_results_csv,
        all_results_rows,
        [
            "row_id",
            "family",
            "instance_name",
            "instance_path",
            "seed",
            "tag",
            "scenario",
            "use_dqn",
            "dqn_policy_mode",
            "use_3opt",
            "best_cost",
            "total_time_sec",
            "iter_best_found",
            "time_best_found_sec",
            "iterations_executed",
            "accept_rate_better",
            "accept_rate_worse",
            "reject_rate",
            "alns_params_mode",
            "alns_params_source",
            "model_path",
            "result_txt",
            "iter_history_csv",
            "summary_json",
            "scenario_status",
            "scenario_error",
            "run_status",
            "run_error",
            "run_runtime_sec",
            "delta_cost_dqn_minus_alns",
            "compare_csv",
            "compare_json",
        ],
    )

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_sec": round(time.time() - started_at, 6),
        "args": vars(args),
        "families_selected": selected_families,
        "seeds": seeds,
        "matrix_csv": str(matrix_csv.resolve()),
        "summary_csv": str(summary_csv.resolve()),
        "all_results_csv": str(all_results_csv.resolve()),
        "compare_output_dir": str(compare_out.resolve()),
        "n_rows": len(rows),
    }
    (output_dir / "benchmark_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Matriz salva em: {matrix_csv}")
    print(f"Resumo salvo em: {summary_csv}")
    print(f"Consolidado salvo em: {all_results_csv}")
    if not args.execute:
        print("Modo planejamento: use --execute para rodar as linhas da matriz.")


if __name__ == "__main__":
    main()
