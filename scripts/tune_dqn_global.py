from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alns_dqn.config import ALNS_NUM_ITERACOES_MAIN, RESULTS_DIR
from tune_dqn import (
    _execute_eval_pairs_model,
    _resolve_worker_count,
    build_baseline,
    build_trainer,
    compute_obj,
    discover_families,
    params_to_cols,
    sample_params,
    sample_paths,
    split_train_val,
    train_trainer,
    write_csv,
)

logger = logging.getLogger("tune_dqn_global")

PRESETS = {
    "fast": {"families": "E,Solomon", "n_trials": 8, "max_instances_per_family": 2, "validation_ratio": 0.25, "seeds": "42", "num_iteracoes_eval": 60, "use_3opt": False, "eval_workers": 1, "train_instances_per_trial": 2, "eval_pairs_per_trial": 8, "train_episodes_min": 120, "train_episodes_max": 500, "train_steps_min": 10, "train_steps_max": 22, "sampler": "random", "n_startup_trials": 4, "pruner_warmup_steps": 2, "top_k_report": 3, "timeout_sec": 1800, "seed_mode": "performance", "omp_threads": 0, "quiet_runs": True},
    "medium": {"families": "E,Solomon,B,F,Set A", "n_trials": 24, "max_instances_per_family": 4, "validation_ratio": 0.25, "seeds": "42,43", "num_iteracoes_eval": 120, "use_3opt": False, "eval_workers": 3, "train_instances_per_trial": 0, "eval_pairs_per_trial": 0, "train_episodes_min": 240, "train_episodes_max": 1400, "train_steps_min": 12, "train_steps_max": 35, "sampler": "tpe", "n_startup_trials": 8, "pruner_warmup_steps": 6, "top_k_report": 5, "timeout_sec": 14400, "seed_mode": "performance", "omp_threads": 0, "quiet_runs": True},
    "full": {"families": "all", "n_trials": 70, "max_instances_per_family": 8, "validation_ratio": 0.30, "seeds": "42,43,44", "num_iteracoes_eval": 250, "use_3opt": True, "eval_workers": 4, "train_instances_per_trial": 0, "eval_pairs_per_trial": 0, "train_episodes_min": 600, "train_episodes_max": 3000, "train_steps_min": 15, "train_steps_max": 45, "sampler": "tpe", "n_startup_trials": 15, "pruner_warmup_steps": 10, "top_k_report": 8, "timeout_sec": 0, "seed_mode": "performance", "omp_threads": 0, "quiet_runs": True},
}

TRIAL_RUNS_FIELDS = [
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
]

TRIAL_SUMMARY_FIELDS = [
    "trial",
    "status",
    "objective",
    "mean_rel_gap",
    "std_rel_gap",
    "mean_time_ratio",
    "train_time_ratio",
    "n_runs",
    "failures",
    "duration_sec",
    "model_path",
    "train_instances",
    "eval_instances",
]


def _write_json_atomic(path: Path, payload: dict, *, retries: int = 12, base_sleep_sec: float = 0.05) -> None:
    """Write JSON atomically with retry to tolerate transient Windows file locks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2)
    last_exc: Exception | None = None
    for attempt in range(max(1, int(retries))):
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(base_sleep_sec * float(attempt + 1))
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
    if last_exc is not None:
        raise last_exc


def _append_csv_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Append rows to CSV creating header once (for live progress artifacts)."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    max_tries = 8
    for attempt in range(max_tries):
        try:
            write_header = (not path.exists()) or path.stat().st_size == 0
            with path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                if write_header:
                    writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k, "") for k in fields})
            return
        except PermissionError:
            time.sleep(0.05 * float(attempt + 1))
    logger.warning("Nao foi possivel atualizar arquivo live: %s", path)


def _explicit_dests(parser: argparse.ArgumentParser) -> set[str]:
    """Identifica argumentos que foram fornecidos explicitamente na linha de comando."""
    flags = {t.split("=", 1)[0] for t in sys.argv[1:] if t.startswith("--")}
    return {a.dest for a in parser._actions if any(o in flags for o in a.option_strings)}


def _apply_preset(args: argparse.Namespace, parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Aplica presets de configuracao sem sobrescrever argumentos explicitos."""
    if args.mode == "custom":
        return args
    explicit = _explicit_dests(parser)
    for k, v in PRESETS[args.mode].items():
        if k not in explicit:
            setattr(args, k, v)
    return args


def parse_args() -> argparse.Namespace:
    """Define e interpreta os argumentos de linha de comando do script."""
    p = argparse.ArgumentParser(description="Tune one global DQN study across selected families.")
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
    p.add_argument("--top-k-report", type=int, default=5)
    p.add_argument("--eval-workers", type=int, default=1)
    p.add_argument("--seed-mode", choices=["deterministic", "performance"], default="performance")
    p.add_argument("--omp-threads", type=int, default=0)
    p.add_argument("--output-dir", default=str(RESULTS_DIR / "results_tuning_dqn_global"))
    p.add_argument("--study-prefix", default="dqn_tune_global")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quiet-runs", action="store_true")
    args = p.parse_args()
    args = _apply_preset(args, p)
    args.eval_workers = _resolve_worker_count(args.eval_workers)
    if int(args.omp_threads) <= 0:
        cpu = os.cpu_count() or 2
        args.omp_threads = max(1, cpu // max(1, int(args.eval_workers)))
    return args


def _select_families(all_families: dict[str, list[Path]], raw: str) -> list[str]:
    """Seleciona familias solicitadas ou todas as familias descobertas."""
    if raw.lower().strip() == "all":
        return list(all_families.keys())
    return [x.strip() for x in raw.split(",") if x.strip()]


def _uniq(paths: list[Path]) -> list[Path]:
    """Remove caminhos duplicados preservando a ordem de primeira ocorrencia."""
    seen = set()
    out = []
    for p in paths:
        s = str(p)
        if s in seen:
            continue
        seen.add(s)
        out.append(p)
    return out


def _join_paths(paths: list[Path] | list[str]) -> str:
    """Serialize instance paths into one CSV-safe text field."""
    return " | ".join(str(p) for p in paths)


def _eval_model_global(
    trial_no: int,
    model_path: Path,
    params: dict,
    pairs: list[tuple[str, int]],
    baseline: dict[tuple[str, int], tuple[float, float]],
    args: argparse.Namespace,
    train_time_ratio: float,
    destroy_count: int,
    repair_count: int,
) -> tuple[float, dict, list[dict]]:
    """Avalia um modelo DQN global em pares de instancia e semente."""
    rel, tts, fail, rows = [], [], 0, []
    raw = _execute_eval_pairs_model(
        pairs,
        model_path,
        params,
        args.action_dim,
        args.state_dim,
        int(destroy_count),
        int(repair_count),
        args,
        True,
    )
    for inst, seed in pairs:
        bcost, btime = baseline[(inst, seed)]
        row = {"trial": trial_no, "instance": inst, "seed": seed, "baseline_cost": bcost, "baseline_time_sec": btime, "status": "ok"}
        item = raw.get((inst, seed), {"status": "error", "error": "MissingResult"})
        if item.get("status") == "ok":
            ccost = float(item["cost"])
            ctime = float(item["time_sec"])
            rg = (ccost - bcost) / max(abs(bcost), 1e-9)
            tr = ctime / max(btime, 1e-9)
            rel.append(rg)
            tts.append(tr)
            row.update({"cost": ccost, "time_sec": ctime, "rel_gap": rg, "time_ratio": tr})
        else:
            fail += 1
            row["status"] = "error"
            row["error"] = item.get("error", "UnknownError")
        rows.append(row)
    obj = compute_obj(rel, tts, train_time_ratio, args, fail)
    met = {"objective": float(obj), "mean_rel_gap": float(np.mean(rel)) if rel else float("nan"), "std_rel_gap": float(np.std(rel)) if rel else float("nan"), "mean_time_ratio": float(np.mean(tts)) if tts else float("nan"), "failures": int(fail), "n_runs": int(len(pairs))}
    return obj, met, rows


def main() -> None:
    """Executa o fluxo principal do script a partir dos argumentos de linha de comando."""
    args = parse_args()
    try:
        import optuna
        from optuna.trial import TrialState
    except ImportError as e:
        raise SystemExit("Optuna nao instalado. Rode: pip install optuna") from e

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("alns_dqn.alns.engine").setLevel(logging.WARNING)
    if args.validation_ratio < 0 or args.validation_ratio >= 1:
        raise SystemExit("--validation-ratio deve estar em [0.0, 1.0).")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("Informe ao menos uma seed em --seeds.")

    fams = discover_families()
    selected = _select_families(fams, args.families)
    sampled, train_split, val_split = {}, {}, {}
    for fam in selected:
        if fam not in fams:
            logger.warning("Familia '%s' nao encontrada.", fam)
            continue
        s = sample_paths(fams[fam], args.max_instances_per_family, args.seed)
        tr, va = split_train_val(s, args.validation_ratio, args.seed)
        sampled[fam], train_split[fam], val_split[fam] = s, tr, va
        logger.info("Familia '%s': amostradas=%d treino=%d validacao=%d", fam, len(s), len(tr), len(va))
    if not sampled:
        raise SystemExit("Nenhuma familia valida para tuning global.")

    train_instances = _uniq([p for fam in sampled for p in train_split[fam]])
    val_instances = _uniq([p for fam in sampled for p in val_split[fam]])
    if not train_instances:
        raise SystemExit("Sem instancias de treino.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out / "progress.json"
    trial_runs_live_path = out / "trial_runs_live.csv"
    trial_summary_live_path = out / "trial_summary_live.csv"
    t_global_start = time.perf_counter()
    progress_state = {
        "scope": "global",
        "stage": "init",
        "n_trials_total": int(args.n_trials),
        "n_trials_complete": 0,
        "n_trials_pruned": 0,
        "current_trial": None,
        "current_trial_phase": "",
        "current_eval_step": 0,
        "current_eval_total": 0,
        "baseline_train_done": 0,
        "baseline_train_total": int(len(train_instances) * len(seeds)),
        "baseline_validation_done": 0,
        "baseline_validation_total": int(len(val_instances) * len(seeds)),
        "output_dir": str(out.resolve()),
        "last_update_ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    def _push_progress(**updates):
        """Atualiza o arquivo de progresso com novas informacoes de execucao."""
        progress_state.update(updates)
        progress_state["elapsed_sec"] = float(time.perf_counter() - t_global_start)
        progress_state["last_update_ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            _write_json_atomic(progress_path, progress_state)
        except Exception as exc:
            # Progress is observability only; it must never stop tuning.
            logger.warning("Falha ao atualizar progress.json (%s): %s", progress_path, exc)

    _push_progress(stage="baseline_train")

    def _on_baseline_train(done, total, inst, seed, item):
        """Atualiza o progresso da avaliacao baseline no conjunto de treino."""
        _push_progress(
            stage="baseline_train",
            baseline_train_done=int(done),
            baseline_train_total=int(total),
            current_instance=str(inst),
            current_seed=int(seed),
            current_status=str(item.get("status", "error")),
        )

    base_train, base_train_rows, hinfo = build_baseline(
        "GLOBAL",
        train_instances,
        seeds,
        args,
        True,
        "baseline_train",
        progress_callback=_on_baseline_train,
    )
    write_csv(out / "baseline_train.csv", base_train_rows, ["family", "phase", "instance", "seed", "status", "cost", "time_sec", "destroy_count", "repair_count", "action_dim", "state_dim", "error"])
    if not base_train:
        _push_progress(stage="failed", current_status="baseline_train_failed")
        raise SystemExit("Baseline de treino falhou.")

    base_val, val_keys = {}, []
    if val_instances:
        _push_progress(stage="baseline_validation")

        def _on_baseline_val(done, total, inst, seed, item):
            """Atualiza o progresso da avaliacao baseline no conjunto de validacao."""
            _push_progress(
                stage="baseline_validation",
                baseline_validation_done=int(done),
                baseline_validation_total=int(total),
                current_instance=str(inst),
                current_seed=int(seed),
                current_status=str(item.get("status", "error")),
            )

        base_val, base_val_rows, _ = build_baseline(
            "GLOBAL",
            val_instances,
            seeds,
            args,
            True,
            "baseline_validation",
            progress_callback=_on_baseline_val,
        )
        write_csv(out / "baseline_validation.csv", base_val_rows, ["family", "phase", "instance", "seed", "status", "cost", "time_sec", "destroy_count", "repair_count", "action_dim", "state_dim", "error"])
        val_keys = sorted(base_val.keys())

    args.action_dim = int(hinfo.get("action_dim", 0))
    args.state_dim = int(hinfo.get("state_dim", 0))
    if args.action_dim <= 0:
        raise SystemExit("action_dim invalido no baseline global.")
    train_pairs = sorted(base_train.keys())
    base_train_total_time = float(sum(v[1] for v in base_train.values()))

    trial_runs, trial_summary = [], []
    n_trials_complete = 0
    n_trials_pruned = 0

    _push_progress(
        stage="optuna",
        current_trial=None,
        current_trial_phase="",
        current_eval_step=0,
        current_eval_total=0,
        action_dim=int(args.action_dim),
        state_dim=int(args.state_dim),
    )

    def objective(trial):
        """Calcula a funcao objetivo de um trial de otimizacao."""
        nonlocal n_trials_complete, n_trials_pruned
        params = sample_params(trial, args)
        flat = params_to_cols(params)
        tseed = args.seed + trial.number * 1000
        train_subset = sample_paths(train_instances, int(args.train_instances_per_trial), tseed) or list(train_instances)
        eval_pairs = sample_paths(train_pairs, int(args.eval_pairs_per_trial), tseed + 17) or list(train_pairs)
        train_subset_str = _join_paths(train_subset)
        eval_instances_str = _join_paths(sorted({inst for (inst, _) in eval_pairs}))
        t0 = time.perf_counter()
        rel, tts, fail = [], [], 0
        _push_progress(
            stage="optuna",
            current_trial=int(trial.number),
            current_trial_phase="train",
            current_eval_step=0,
            current_eval_total=int(len(eval_pairs)),
            current_status="running_trial",
            trial_train_instances=int(len(train_subset)),
            trial_eval_pairs=int(len(eval_pairs)),
        )
        trainer = build_trainer(
            params,
            args.state_dim,
            args.action_dim,
            int(hinfo["destroy_count"]),
            int(hinfo["repair_count"]),
        )
        meta = train_trainer(trainer, train_subset, params, args, True, tseed)
        train_ratio = float(meta["train_time_sec"]) / max(1e-9, base_train_total_time)
        model_path = model_dir / f"trial_{trial.number}.pth"
        trainer.salvar_modelo(str(model_path))
        _push_progress(
            stage="optuna",
            current_trial=int(trial.number),
            current_trial_phase="eval",
            trial_train_time_sec=float(meta["train_time_sec"]),
            trial_train_time_ratio=float(train_ratio),
        )
        raw = _execute_eval_pairs_model(
            eval_pairs,
            model_path,
            params,
            args.action_dim,
            args.state_dim,
            int(hinfo["destroy_count"]),
            int(hinfo["repair_count"]),
            args,
            True,
        )
        for step, (inst, seed) in enumerate(eval_pairs, start=1):
            bcost, btime = base_train[(inst, seed)]
            row = {"trial": trial.number, "instance": inst, "seed": seed, "status": "ok", "baseline_cost": bcost, "baseline_time_sec": btime, "train_time_sec": meta["train_time_sec"], "train_time_ratio": train_ratio, "train_instances_used": meta["train_instances_used"], "train_episodes_total": meta["episodes_total"], "model_path": str(model_path), **flat}
            item = raw.get((inst, seed), {"status": "error", "error": "MissingResult"})
            if item.get("status") == "ok":
                ccost = float(item["cost"])
                ctime = float(item["time_sec"])
                rg = (ccost - bcost) / max(abs(bcost), 1e-9)
                tr = ctime / max(btime, 1e-9)
                rel.append(rg)
                tts.append(tr)
                row.update({"cost": ccost, "time_sec": ctime, "rel_gap": rg, "time_ratio": tr})
            else:
                fail += 1
                row["status"] = "error"
                row["error"] = item.get("error", "UnknownError")
            partial = compute_obj(rel, tts, train_ratio, args, fail)
            row["objective_partial"] = partial
            trial_runs.append(row)
            _append_csv_rows(trial_runs_live_path, [row], TRIAL_RUNS_FIELDS)
            trial.report(partial, step=step)
            _push_progress(
                stage="optuna",
                current_trial=int(trial.number),
                current_trial_phase="eval",
                current_eval_step=int(step),
                current_eval_total=int(len(eval_pairs)),
                current_instance=str(inst),
                current_seed=int(seed),
                current_status=str(row.get("status", "ok")),
                current_objective_partial=float(partial),
            )
            if trial.should_prune():
                summary_row = {
                    "trial": trial.number,
                    "status": "pruned",
                    "objective": partial,
                    "n_runs": step,
                    "failures": fail,
                    "duration_sec": time.perf_counter() - t0,
                    "model_path": str(model_path),
                    "train_instances": train_subset_str,
                    "eval_instances": eval_instances_str,
                    **flat,
                }
                trial_summary.append(summary_row)
                _append_csv_rows(trial_summary_live_path, [summary_row], TRIAL_SUMMARY_FIELDS)
                n_trials_pruned += 1
                _push_progress(
                    stage="optuna",
                    n_trials_pruned=int(n_trials_pruned),
                    current_trial=int(trial.number),
                    current_trial_phase="pruned",
                    current_status="trial_pruned",
                )
                raise optuna.TrialPruned()
        obj = compute_obj(rel, tts, train_ratio, args, fail)
        dur = time.perf_counter() - t0
        trial.set_user_attr("model_path", str(model_path))
        trial.set_user_attr("train_time_ratio", float(train_ratio))
        trial.set_user_attr("action_dim", args.action_dim)
        trial.set_user_attr("state_dim", args.state_dim)
        summary_row = {
            "trial": trial.number,
            "status": "complete",
            "objective": obj,
            "mean_rel_gap": float(np.mean(rel)) if rel else float("nan"),
            "std_rel_gap": float(np.std(rel)) if rel else float("nan"),
            "mean_time_ratio": float(np.mean(tts)) if tts else float("nan"),
            "train_time_ratio": train_ratio,
            "n_runs": len(eval_pairs),
            "failures": fail,
            "duration_sec": dur,
            "model_path": str(model_path),
            "train_instances": train_subset_str,
            "eval_instances": eval_instances_str,
            **flat,
        }
        trial_summary.append(summary_row)
        _append_csv_rows(trial_summary_live_path, [summary_row], TRIAL_SUMMARY_FIELDS)
        n_trials_complete += 1
        _push_progress(
            stage="optuna",
            n_trials_complete=int(n_trials_complete),
            current_trial=int(trial.number),
            current_trial_phase="complete",
            current_status="trial_complete",
            current_objective=float(obj),
        )
        return float(obj)

    sampler = optuna.samplers.RandomSampler(seed=args.seed) if args.sampler == "random" else optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=args.n_startup_trials)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=max(0, args.pruner_warmup_steps))
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner, study_name=f"{args.study_prefix}_global")
    study.optimize(objective, n_trials=args.n_trials, timeout=(args.timeout_sec or None), n_jobs=1, show_progress_bar=True)
    _push_progress(stage="optuna_finished", current_trial=None, current_trial_phase="")

    write_csv(out / "trial_runs.csv", trial_runs, ["trial", "instance", "seed", "status", "cost", "time_sec", "baseline_cost", "baseline_time_sec", "rel_gap", "time_ratio", "train_time_sec", "train_time_ratio", "train_episodes_total", "train_instances_used", "model_path", "objective_partial", "error"])
    write_csv(
        out / "trial_summary.csv",
        trial_summary,
        [
            "trial",
            "status",
            "objective",
            "mean_rel_gap",
            "std_rel_gap",
            "mean_time_ratio",
            "train_time_ratio",
            "n_runs",
            "failures",
            "duration_sec",
            "model_path",
            "train_instances",
            "eval_instances",
        ],
    )
    write_csv(out / "optuna_trials.csv", [{"trial": t.number, "state": t.state.name, "objective": t.value, "model_path": t.user_attrs.get("model_path", ""), **params_to_cols(t.params)} for t in study.trials], ["trial", "state", "objective", "model_path"])

    complete = [t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None]
    if not complete:
        raise SystemExit("Sem trials completos.")
    complete = sorted(complete, key=lambda t: float(t.value))
    top_trials = complete[: max(1, min(int(args.top_k_report), len(complete)))]
    val_rows = []
    val_run_rows = []
    _push_progress(stage="validation_topk", validation_topk_total=int(len(top_trials)), validation_topk_done=0)
    for t in top_trials:
        if not val_keys:
            break
        params = dict(t.params)
        model_path = Path(str(t.user_attrs.get("model_path", "")))
        tratio = float(t.user_attrs.get("train_time_ratio", 0.0))
        vobj, vmet, vruns = _eval_model_global(
            t.number,
            model_path,
            params,
            val_keys,
            base_val,
            args,
            tratio,
            int(hinfo["destroy_count"]),
            int(hinfo["repair_count"]),
        )
        val_rows.append({"trial": t.number, "validation_objective": vobj, "validation_mean_rel_gap": vmet["mean_rel_gap"], "validation_std_rel_gap": vmet["std_rel_gap"], "validation_mean_time_ratio": vmet["mean_time_ratio"], "validation_failures": vmet["failures"], "model_path": str(model_path), **params_to_cols(params)})
        for r in vruns:
            r.update(params_to_cols(params))
        val_run_rows.extend(vruns)
        _push_progress(
            stage="validation_topk",
            validation_topk_done=int(len(val_rows)),
            current_trial=int(t.number),
            current_status="validation_done",
        )
    write_csv(out / "validation_topk_runs.csv", val_run_rows, ["trial", "instance", "seed", "status", "cost", "time_sec", "baseline_cost", "baseline_time_sec", "rel_gap", "time_ratio", "error"])
    write_csv(out / "validation_topk_summary.csv", val_rows, ["trial", "validation_objective", "validation_mean_rel_gap", "validation_std_rel_gap", "validation_mean_time_ratio", "validation_failures", "model_path"])

    best = complete[0]
    sel_mode = "train_objective"
    best_validation_objective = None
    if val_rows:
        best_val = min(val_rows, key=lambda r: float(r["validation_objective"]))
        best = next(t for t in complete if t.number == int(best_val["trial"]))
        sel_mode = "validation_topk"
        best_validation_objective = float(best_val["validation_objective"])
    payload = {
        "scope": "global",
        "selection_mode": sel_mode,
        "best_trial": int(best.number),
        "best_train_objective": float(best.value),
        "best_validation_objective": best_validation_objective,
        "best_params": dict(best.params),
        "best_model_path": str(best.user_attrs.get("model_path", "")),
        "action_dim": args.action_dim,
        "state_dim": args.state_dim,
        "families_selected": list(sampled.keys()),
        "instances_sampled_by_family": {f: [str(p) for p in sampled[f]] for f in sampled},
        "instances_train_by_family": {f: [str(p) for p in train_split[f]] for f in train_split},
        "instances_validation_by_family": {f: [str(p) for p in val_split[f]] for f in val_split},
        "instances_train_global": [str(p) for p in train_instances],
        "instances_validation_global": [str(p) for p in val_instances],
        "seeds": seeds,
        "n_trials_total": len(study.trials),
        "n_trials_complete": len(complete),
        "num_iteracoes_eval": int(args.num_iteracoes_eval),
        "artifacts": {
            "baseline_train_csv": str((out / "baseline_train.csv").resolve()),
            "baseline_validation_csv": str((out / "baseline_validation.csv").resolve()) if val_instances else "",
            "trial_runs_csv": str((out / "trial_runs.csv").resolve()),
            "trial_summary_csv": str((out / "trial_summary.csv").resolve()),
            "optuna_trials_csv": str((out / "optuna_trials.csv").resolve()),
            "validation_topk_summary_csv": str((out / "validation_topk_summary.csv").resolve()),
            "validation_topk_runs_csv": str((out / "validation_topk_runs.csv").resolve()),
            "trial_runs_live_csv": str(trial_runs_live_path.resolve()),
            "trial_summary_live_csv": str(trial_summary_live_path.resolve()),
            "progress_json": str(progress_path.resolve()),
            "models_dir": str(model_dir.resolve()),
        },
    }
    (out / "best_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "tuning_summary.json").write_text(json.dumps({"global": payload}, indent=2), encoding="utf-8")
    write_csv(
        out / "tuning_summary.csv",
        [
            {
                "scope": "global",
                "selection_mode": sel_mode,
                "best_trial": payload["best_trial"],
                "best_train_objective": payload["best_train_objective"],
                "best_validation_objective": payload["best_validation_objective"],
                "best_model_path": payload["best_model_path"],
                "n_trials_total": payload["n_trials_total"],
                "n_trials_complete": payload["n_trials_complete"],
                "families": ",".join(payload["families_selected"]),
                "instances_train_global": _join_paths(payload["instances_train_global"]),
                "instances_validation_global": _join_paths(payload["instances_validation_global"]),
            }
        ],
        [
            "scope",
            "selection_mode",
            "best_trial",
            "best_train_objective",
            "best_validation_objective",
            "best_model_path",
            "n_trials_total",
            "n_trials_complete",
            "families",
            "instances_train_global",
            "instances_validation_global",
        ],
    )
    _push_progress(
        stage="finished",
        current_trial=None,
        current_trial_phase="",
        current_status="done",
        n_trials_complete=int(payload["n_trials_complete"]),
        best_trial=int(payload["best_trial"]),
        best_model_path=str(payload["best_model_path"]),
    )
    print(f"Tuning DQN global finalizado. Artefatos em: {out}")


if __name__ == "__main__":
    main()
