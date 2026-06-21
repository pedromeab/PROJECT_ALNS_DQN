"""Train one DQN model per instance family.

This script orchestrates repeated calls to ``scripts/train-dqn.py`` using one
family at a time, producing one model/log pair per family plus a summary CSV.
"""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alns_dqn.config import (
    ALNS_NUM_ITERACOES_TRAIN,
    INSTANCIAS_GERAIS_DIR,
    INSTANCIAS_SOLOMON_DIR,
    RESULTS_TRAIN_DIR,
    TRAIN_EPSILON_DECAY,
    TRAIN_EPSILON_FINAL,
    TRAIN_EPSILON_START,
    TRAIN_MAX_STEPS_PER_EPISODE,
    TRAIN_NUM_EPISODIOS,
    TRAIN_TEST_EPISODIOS,
)


def _safe_name(name: str) -> str:
    """Return filesystem-safe family name."""
    return name.strip().replace(" ", "_")


def discover_families() -> dict[str, list[Path]]:
    """Discover family -> instance paths from configured data folders."""
    fams: dict[str, list[Path]] = {}
    if INSTANCIAS_SOLOMON_DIR.exists():
        sol = sorted(p for p in INSTANCIAS_SOLOMON_DIR.rglob("*.txt") if p.is_file())
        if sol:
            fams["Solomon"] = sol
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
                fams[child.name] = files
    return fams


def parse_args() -> argparse.Namespace:
    """Parse orchestrator CLI options."""
    parser = argparse.ArgumentParser(description="Train one DQN model per family.")
    parser.add_argument("--families", type=str, default="all", help="Comma-separated families or 'all'.")
    parser.add_argument("--max-instances-per-family", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes-total", type=int, default=TRAIN_NUM_EPISODIOS)
    parser.add_argument("--max-steps-per-episode", type=int, default=TRAIN_MAX_STEPS_PER_EPISODE)
    parser.add_argument("--num-iteracoes-train", type=int, default=ALNS_NUM_ITERACOES_TRAIN)
    parser.add_argument("--epsilon-start", type=float, default=TRAIN_EPSILON_START)
    parser.add_argument("--epsilon-final", type=float, default=TRAIN_EPSILON_FINAL)
    parser.add_argument("--epsilon-decay", type=float, default=TRAIN_EPSILON_DECAY)
    parser.add_argument("--validation-ratio", type=float, default=None)
    parser.add_argument("--validation-interval-episodes", type=int, default=None)
    parser.add_argument("--validation-patience", type=int, default=None)
    parser.add_argument("--validation-max-instances", type=int, default=None)
    parser.add_argument("--validation-num-iteracoes", type=int, default=None)
    parser.add_argument("--validation-csv", type=str, default=None)
    parser.add_argument("--best-model-path", type=str, default=None)
    parser.add_argument("--validation-improvement-delta", type=float, default=None)
    parser.add_argument("--early-stop-min-episodes", type=int, default=None)
    parser.add_argument("--disable-early-stop", action="store_true")
    parser.add_argument("--reward-phase-split-1", type=float, default=None)
    parser.add_argument("--reward-phase-split-2", type=float, default=None)
    parser.add_argument("--reward-dense-weights", type=str, default=None)
    parser.add_argument("--reward-terminal-weights", type=str, default=None)
    parser.add_argument("--reward-terminal-clip", type=float, default=None)
    parser.add_argument("--test-episodes", type=int, default=TRAIN_TEST_EPISODIOS)
    parser.add_argument("--output-dir", type=str, default=str(RESULTS_TRAIN_DIR / "models_by_family"))
    parser.add_argument("--summary-csv", type=str, default="")
    parser.add_argument("--continue-on-error", action="store_true")

    use3opt = parser.add_mutually_exclusive_group()
    use3opt.add_argument("--use-3opt", action="store_true")
    use3opt.add_argument("--no-3opt", action="store_true")

    parser.add_argument("--respect-config-dqn-flag", action="store_true")
    return parser.parse_args()


def write_summary(path_csv: Path, rows: list[dict]) -> None:
    """Write summary CSV for per-family training runs."""
    path_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "family",
        "status",
        "duration_sec",
        "instances_selected",
        "model_path",
        "log_csv",
        "error",
    ]
    with path_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in cols})


def main() -> None:
    """Run one training execution per selected family."""
    args = parse_args()
    families = discover_families()
    selected = list(families.keys()) if args.families.strip().lower() == "all" else [f.strip() for f in args.families.split(",") if f.strip()]

    if not selected:
        raise SystemExit("Nenhuma familia selecionada.")

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_csv = Path(args.summary_csv) if args.summary_csv else out_root / "train_by_family_summary.csv"

    rows: list[dict] = []
    train_script = ROOT / "scripts" / "train-dqn.py"

    for i, fam in enumerate(selected, start=1):
        if fam not in families:
            msg = f"Familia '{fam}' nao encontrada."
            print(f"[train-dqn-families] {msg}")
            rows.append(
                {
                    "family": fam,
                    "status": "error",
                    "duration_sec": 0.0,
                    "instances_selected": 0,
                    "model_path": "",
                    "log_csv": "",
                    "error": msg,
                }
            )
            if not args.continue_on_error:
                break
            continue

        fam_safe = _safe_name(fam)
        fam_dir = out_root / fam_safe
        fam_dir.mkdir(parents=True, exist_ok=True)
        model_path = fam_dir / f"modelo_dqn_{fam_safe}.pth"
        log_path = fam_dir / f"log_treino_{fam_safe}.csv"
        count = len(families[fam]) if int(args.max_instances_per_family) <= 0 else min(len(families[fam]), int(args.max_instances_per_family))

        cmd = [
            sys.executable,
            str(train_script),
            "--multi-instance",
            "--families",
            fam,
            "--max-instances-per-family",
            str(args.max_instances_per_family),
            "--seed",
            str(args.seed + i - 1),
            "--episodes-total",
            str(args.episodes_total),
            "--max-steps-per-episode",
            str(args.max_steps_per_episode),
            "--num-iteracoes-train",
            str(args.num_iteracoes_train),
            "--epsilon-start",
            str(args.epsilon_start),
            "--epsilon-final",
            str(args.epsilon_final),
            "--epsilon-decay",
            str(args.epsilon_decay),
            "--test-episodes",
            str(args.test_episodes),
            "--model-path",
            str(model_path),
            "--log-csv",
            str(log_path),
        ]
        if args.validation_ratio is not None:
            cmd.extend(["--validation-ratio", str(args.validation_ratio)])
        if args.validation_interval_episodes is not None:
            cmd.extend(["--validation-interval-episodes", str(args.validation_interval_episodes)])
        if args.validation_patience is not None:
            cmd.extend(["--validation-patience", str(args.validation_patience)])
        if args.validation_max_instances is not None:
            cmd.extend(["--validation-max-instances", str(args.validation_max_instances)])
        if args.validation_num_iteracoes is not None:
            cmd.extend(["--validation-num-iteracoes", str(args.validation_num_iteracoes)])
        if args.validation_csv:
            # keep one validation file per family
            base = Path(args.validation_csv)
            fam_val = fam_dir / f"{base.stem}_{fam_safe}{base.suffix or '.csv'}"
            cmd.extend(["--validation-csv", str(fam_val)])
        if args.best_model_path:
            base = Path(args.best_model_path)
            fam_best = fam_dir / f"{base.stem}_{fam_safe}{base.suffix or '.pth'}"
            cmd.extend(["--best-model-path", str(fam_best)])
        if args.validation_improvement_delta is not None:
            cmd.extend(["--validation-improvement-delta", str(args.validation_improvement_delta)])
        if args.early_stop_min_episodes is not None:
            cmd.extend(["--early-stop-min-episodes", str(args.early_stop_min_episodes)])
        if args.disable_early_stop:
            cmd.append("--disable-early-stop")
        if args.reward_phase_split_1 is not None:
            cmd.extend(["--reward-phase-split-1", str(args.reward_phase_split_1)])
        if args.reward_phase_split_2 is not None:
            cmd.extend(["--reward-phase-split-2", str(args.reward_phase_split_2)])
        if args.reward_dense_weights:
            cmd.extend(["--reward-dense-weights", str(args.reward_dense_weights)])
        if args.reward_terminal_weights:
            cmd.extend(["--reward-terminal-weights", str(args.reward_terminal_weights)])
        if args.reward_terminal_clip is not None:
            cmd.extend(["--reward-terminal-clip", str(args.reward_terminal_clip)])
        if args.use_3opt:
            cmd.append("--use-3opt")
        if args.no_3opt:
            cmd.append("--no-3opt")
        if args.respect_config_dqn_flag:
            cmd.append("--respect-config-dqn-flag")

        print(f"[train-dqn-families] ({i}/{len(selected)}) Treinando familia '{fam}' com {count} instancia(s).")
        t0 = time.perf_counter()
        try:
            subprocess.run(cmd, check=True)
            rows.append(
                {
                    "family": fam,
                    "status": "ok",
                    "duration_sec": round(time.perf_counter() - t0, 3),
                    "instances_selected": count,
                    "model_path": str(model_path),
                    "log_csv": str(log_path),
                    "error": "",
                }
            )
        except subprocess.CalledProcessError as exc:
            rows.append(
                {
                    "family": fam,
                    "status": "error",
                    "duration_sec": round(time.perf_counter() - t0, 3),
                    "instances_selected": count,
                    "model_path": str(model_path),
                    "log_csv": str(log_path),
                    "error": f"returncode={exc.returncode}",
                }
            )
            if not args.continue_on_error:
                break

        write_summary(summary_csv, rows)

    write_summary(summary_csv, rows)
    print(f"[train-dqn-families] Resumo salvo em: {summary_csv}")


if __name__ == "__main__":
    main()
