"""Build BKS reference table from .sol files and enrich benchmark outputs.

This script scans ``data/`` solution files, extracts best-known costs (BKS),
and optionally enriches benchmark consolidated results with gap metrics.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(SRC))

from alns_dqn.config import DATA_DIR, RESULTS_DIR, infer_family_from_resolved_instance_path


def _read_text_fallback(path: Path) -> str:
    """Read text using a small encoding fallback."""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text()


def _parse_number(token: str) -> float | None:
    """Parse numeric token handling comma/dot decimal separators."""
    t = token.strip()
    if not t:
        return None
    if "," in t and "." in t:
        # Decide decimal separator by last occurrence.
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
    elif "," in t and "." not in t:
        t = t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def _extract_bks_from_sol(path: Path) -> float | None:
    """Extract BKS value from one .sol file."""
    text = _read_text_fallback(path)
    lines = text.splitlines()

    keyword_values: list[float] = []
    key_regex = re.compile(r"(cost|objective|best\s*known|bks)", flags=re.IGNORECASE)
    number_regex = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
    for line in lines:
        if not key_regex.search(line):
            continue
        nums = number_regex.findall(line)
        if not nums:
            continue
        value = _parse_number(nums[-1])
        if value is not None:
            keyword_values.append(value)
    if keyword_values:
        return keyword_values[-1]

    # Fallback: numeric-only line near file end.
    for raw in reversed(lines[-30:]):
        line = raw.strip()
        if not line:
            continue
        if re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", line):
            value = _parse_number(line)
            if value is not None:
                return value
        if re.search(r"[A-Za-z]", line):
            continue
        nums = number_regex.findall(line)
        if len(nums) == 1:
            value = _parse_number(nums[0])
            if value is not None:
                return value
    return None


def _safe_family(path: Path) -> str:
    """Infer canonical family from path."""
    fam = infer_family_from_resolved_instance_path(path)
    if not fam:
        return "Unknown"
    if fam.strip().lower() == "a":
        return "Set A"
    return fam


def _discover_sol_files() -> list[Path]:
    """Discover all .sol files under data directory."""
    if not DATA_DIR.exists():
        return []
    return sorted(p for p in DATA_DIR.rglob("*.sol") if p.is_file())


def _write_csv(path: Path, rows: list[dict[str, Any]], cols: list[str]) -> None:
    """Write rows into CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in cols})


def _p90(values: list[float]) -> float | None:
    """Compute p90 using nearest-rank."""
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, int(__import__("math").ceil(0.9 * len(ordered))) - 1)
    return ordered[idx]


def _merge_extra_bks_csv(
    bks_map: dict[str, dict[str, Any]],
    extra_csv: Path,
) -> dict[str, dict[str, Any]]:
    """Merge optional external BKS CSV into current map.

    Expected columns: ``instance_stem``, ``bks_cost`` and optional ``family``.
    """
    if not extra_csv.exists():
        return bks_map

    rows = list(csv.DictReader(extra_csv.open("r", encoding="utf-8")))
    for row in rows:
        stem = str(row.get("instance_stem", "")).strip()
        if not stem:
            continue
        bks_val = _parse_number(str(row.get("bks_cost", "")).strip())
        if bks_val is None:
            continue

        stem_key = stem.lower()
        fam = str(row.get("family", "")).strip() or "External"
        source = str(extra_csv.resolve())
        source_tag = f"{source}::row={stem}"

        current = bks_map.get(stem_key)
        if current is None:
            bks_map[stem_key] = {
                "instance_stem": stem,
                "family": fam,
                "bks_cost": float(bks_val),
                "source_sol": source_tag,
                "n_sources": 1,
                "source_candidates": [source_tag],
            }
            continue

        current["n_sources"] = int(current["n_sources"]) + 1
        current["source_candidates"].append(source_tag)
        if float(bks_val) < float(current["bks_cost"]):
            current["bks_cost"] = float(bks_val)
            current["source_sol"] = source_tag
            if fam:
                current["family"] = fam

    return bks_map


def _materialize_bks_csv(output_csv: Path, entries: dict[str, dict[str, Any]]) -> None:
    """Write BKS entries map to output CSV."""
    out_rows: list[dict[str, Any]] = []
    for key in sorted(entries):
        item = entries[key]
        out_rows.append(
            {
                "instance_stem": item["instance_stem"],
                "family": item["family"],
                "bks_cost": item["bks_cost"],
                "source_sol": item["source_sol"],
                "n_sources": item["n_sources"],
                "source_candidates": " | ".join(sorted(set(item["source_candidates"]))),
            }
        )

    _write_csv(
        output_csv,
        out_rows,
        ["instance_stem", "family", "bks_cost", "source_sol", "n_sources", "source_candidates"],
    )


def build_bks_reference(output_csv: Path, extra_bks_csv: Path | None = None) -> dict[str, dict[str, Any]]:
    """Build BKS mapping by instance stem and write reference CSV."""
    entries: dict[str, dict[str, Any]] = {}
    for sol in _discover_sol_files():
        bks = _extract_bks_from_sol(sol)
        if bks is None:
            continue
        stem_key = sol.stem.strip().lower()
        fam = _safe_family(sol)
        row = entries.get(stem_key)
        if row is None:
            entries[stem_key] = {
                "instance_stem": sol.stem,
                "family": fam,
                "bks_cost": float(bks),
                "source_sol": str(sol.resolve()),
                "n_sources": 1,
                "source_candidates": [str(sol.resolve())],
            }
            continue

        row["n_sources"] = int(row["n_sources"]) + 1
        row["source_candidates"].append(str(sol.resolve()))
        if float(bks) < float(row["bks_cost"]):
            row["bks_cost"] = float(bks)
            row["source_sol"] = str(sol.resolve())

    if extra_bks_csv is not None:
        entries = _merge_extra_bks_csv(entries, extra_bks_csv)

    _materialize_bks_csv(output_csv, entries)
    return {k: v for k, v in entries.items()}


def enrich_benchmark_with_bks(
    benchmark_all_csv: Path,
    bks_map: dict[str, dict[str, Any]],
    enriched_csv: Path,
    gap_summary_csv: Path,
) -> None:
    """Add BKS and GAP metrics to consolidated benchmark results."""
    if not benchmark_all_csv.exists():
        return

    rows = list(csv.DictReader(benchmark_all_csv.open("r", encoding="utf-8")))
    out_rows: list[dict[str, Any]] = []

    grouped: dict[tuple[str, str], list[float]] = {}
    hits: dict[tuple[str, str], list[int]] = {}
    n_with_bks: dict[tuple[str, str], int] = {}
    n_total_ok: dict[tuple[str, str], int] = {}

    for row in rows:
        instance_name = str(row.get("instance_name", "")).strip()
        stem_key = Path(instance_name).stem.strip().lower() if instance_name else ""
        bks_entry = bks_map.get(stem_key)

        bks_cost = float(bks_entry["bks_cost"]) if bks_entry else None
        row_out = dict(row)
        row_out["instance_stem"] = Path(instance_name).stem if instance_name else ""
        row_out["bks_cost"] = "" if bks_cost is None else bks_cost
        row_out["bks_source_sol"] = "" if not bks_entry else str(bks_entry["source_sol"])
        row_out["gap_pct"] = ""
        row_out["hit_bks"] = ""

        scenario_status = str(row.get("scenario_status", "")).strip().lower()
        best_cost_raw = str(row.get("best_cost", "")).strip()
        family = str(row.get("family", "")).strip()
        scenario = str(row.get("scenario", "")).strip()
        key = (family, scenario)

        if scenario_status == "ok":
            n_total_ok[key] = n_total_ok.get(key, 0) + 1
            try:
                best_cost = float(best_cost_raw)
            except ValueError:
                best_cost = None
            if best_cost is not None and bks_cost is not None and bks_cost > 0:
                gap_pct = 100.0 * (best_cost - bks_cost) / bks_cost
                hit = 1 if abs(best_cost - bks_cost) <= 1e-6 else 0
                row_out["gap_pct"] = gap_pct
                row_out["hit_bks"] = hit

                grouped.setdefault(key, []).append(gap_pct)
                hits.setdefault(key, []).append(hit)
                n_with_bks[key] = n_with_bks.get(key, 0) + 1

        out_rows.append(row_out)

    _write_csv(
        enriched_csv,
        out_rows,
        list(out_rows[0].keys()) if out_rows else [],
    )

    summary_rows: list[dict[str, Any]] = []
    keys = sorted(set(list(grouped.keys()) + list(n_total_ok.keys())))
    for key in keys:
        fam, scenario = key
        gaps = grouped.get(key, [])
        hit_list = hits.get(key, [])
        summary_rows.append(
            {
                "family": fam,
                "scenario": scenario,
                "n_ok": n_total_ok.get(key, 0),
                "n_with_bks": n_with_bks.get(key, 0),
                "mean_gap_pct": (statistics.mean(gaps) if gaps else ""),
                "median_gap_pct": (statistics.median(gaps) if gaps else ""),
                "p90_gap_pct": (_p90(gaps) if gaps else ""),
                "hit_bks_rate": (statistics.mean(hit_list) if hit_list else ""),
            }
        )

    _write_csv(
        gap_summary_csv,
        summary_rows,
        ["family", "scenario", "n_ok", "n_with_bks", "mean_gap_pct", "median_gap_pct", "p90_gap_pct", "hit_bks_rate"],
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Build BKS reference and enrich benchmark with GAP metrics.")
    parser.add_argument(
        "--output-csv",
        type=str,
        default=str(RESULTS_DIR / "results_benchmark" / "bks_reference.csv"),
        help="Output CSV path for BKS reference.",
    )
    parser.add_argument(
        "--benchmark-all-csv",
        type=str,
        default=str(RESULTS_DIR / "results_benchmark" / "benchmark_all_results.csv"),
        help="Consolidated benchmark input CSV.",
    )
    parser.add_argument(
        "--enriched-csv",
        type=str,
        default=str(RESULTS_DIR / "results_benchmark" / "benchmark_all_results_with_bks.csv"),
        help="Output CSV path with BKS/GAP columns.",
    )
    parser.add_argument(
        "--gap-summary-csv",
        type=str,
        default=str(RESULTS_DIR / "results_benchmark" / "benchmark_gap_summary.csv"),
        help="Output summary CSV path grouped by family/scenario.",
    )
    parser.add_argument(
        "--skip-enrich",
        action="store_true",
        help="Only build bks_reference.csv without benchmark enrichment.",
    )
    parser.add_argument(
        "--extra-bks-csv",
        type=str,
        default="",
        help="Optional external BKS CSV (e.g., for Solomon) with columns instance_stem,bks_cost[,family].",
    )
    return parser


def main() -> None:
    """Run BKS reference generation and optional enrichment."""
    args = _build_parser().parse_args()
    output_csv = Path(args.output_csv)
    extra_bks_csv = Path(args.extra_bks_csv) if str(args.extra_bks_csv).strip() else None
    bks_map = build_bks_reference(output_csv, extra_bks_csv=extra_bks_csv)
    print(f"BKS reference salvo em: {output_csv} | instancias_com_bks={len(bks_map)}")

    if args.skip_enrich:
        return

    benchmark_all_csv = Path(args.benchmark_all_csv)
    enriched_csv = Path(args.enriched_csv)
    gap_summary_csv = Path(args.gap_summary_csv)
    enrich_benchmark_with_bks(benchmark_all_csv, bks_map, enriched_csv, gap_summary_csv)
    if benchmark_all_csv.exists():
        print(f"Benchmark enriquecido salvo em: {enriched_csv}")
        print(f"Resumo de GAP salvo em: {gap_summary_csv}")
    else:
        print(f"Benchmark consolidado nao encontrado: {benchmark_all_csv}")


if __name__ == "__main__":
    main()
