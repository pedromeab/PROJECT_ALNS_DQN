"""Build a deterministic train/test split for small DQN pilot runs."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_benchmark_matrix import _discover_families, _parse_families, _select_instances


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a pilot train/test split.")
    parser.add_argument(
        "--families",
        type=str,
        default="B,E,Set A",
        help="Comma-separated families used in the pilot.",
    )
    parser.add_argument(
        "--max-instances-per-family",
        type=int,
        default=5,
        help="Cap selected instances per family before the split. <=0 uses all.",
    )
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="resultados_piloto_3familias/split")
    return parser


def _write_csv(path: Path, rows: list[dict[str, str | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["family", "split", "instance_name", "instance_path", "position"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in cols})


def main() -> None:
    args = _build_parser().parse_args()
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    available = _discover_families()
    selected_families = _parse_families(args.families, available)
    if not selected_families:
        raise SystemExit(f"Nenhuma familia valida encontrada em --families='{args.families}'.")

    rng_seed = int(args.seed)
    test_ratio = max(0.0, min(0.95, float(args.test_ratio)))
    train_rows: list[dict[str, str | int]] = []
    test_rows: list[dict[str, str | int]] = []
    summary_rows: list[dict[str, str | int | float]] = []

    for family in selected_families:
        selected = _select_instances(available.get(family, []), int(args.max_instances_per_family))
        if len(selected) < 2:
            raise SystemExit(f"Familia '{family}' precisa ter ao menos 2 instancias para split.")

        fam_rng = random.Random(rng_seed + sum(ord(ch) for ch in family))
        shuffled = list(selected)
        fam_rng.shuffle(shuffled)

        test_count = int(round(len(shuffled) * test_ratio))
        test_count = max(1, min(len(shuffled) - 1, test_count))
        test_set = shuffled[:test_count]
        train_set = shuffled[test_count:]

        for split_name, paths, target in (
            ("train", train_set, train_rows),
            ("test", test_set, test_rows),
        ):
            for pos, instance_path in enumerate(paths, start=1):
                target.append(
                    {
                        "family": family,
                        "split": split_name,
                        "instance_name": instance_path.name,
                        "instance_path": str(instance_path.resolve()),
                        "position": pos,
                    }
                )

        summary_rows.append(
            {
                "family": family,
                "selected_instances": len(shuffled),
                "train_instances": len(train_set),
                "test_instances": len(test_set),
                "test_ratio_effective": round(len(test_set) / len(shuffled), 6),
            }
        )

    train_csv = out_dir / "train_instances.csv"
    test_csv = out_dir / "test_instances.csv"
    summary_csv = out_dir / "split_summary.csv"
    _write_csv(train_csv, train_rows)
    _write_csv(test_csv, test_rows)
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        cols = [
            "family",
            "selected_instances",
            "train_instances",
            "test_instances",
            "test_ratio_effective",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(summary_rows)

    manifest = {
        "families": selected_families,
        "max_instances_per_family": int(args.max_instances_per_family),
        "test_ratio": test_ratio,
        "seed": rng_seed,
        "train_csv": str(train_csv.resolve()),
        "test_csv": str(test_csv.resolve()),
        "summary_csv": str(summary_csv.resolve()),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "summary": summary_rows,
    }
    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Train CSV: {train_csv}")
    print(f"Test CSV: {test_csv}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Instancias treino: {len(train_rows)} | teste: {len(test_rows)}")


if __name__ == "__main__":
    main()
