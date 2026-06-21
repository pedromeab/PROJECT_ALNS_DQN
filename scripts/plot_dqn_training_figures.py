"""Generate training/tuning figures for the DQN benchmark section.

This script uses the retained Solomon tuning artifacts to produce figures that
can be referenced in the paper's training section.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import Normalize
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TUNING_DIR = ROOT / "results" / "results_tuning_dqn_solomon_fastrobust_v4"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "resultado final" / "figures"
DEFAULT_REVALIDATION_DIR = DEFAULT_TUNING_DIR / "revalidation_all_unseen_2seeds"
DEFAULT_BENCHMARK_RESULTS = ROOT / "results" / "resultado final" / "benchmark_all_results.csv"
FAMILY_ORDER = ["Solomon", "B", "E", "F", "M", "P", "Set A"]
FAMILY_COLORS = {
    "Solomon": "#4c78a8",
    "B": "#f58518",
    "E": "#54a24b",
    "F": "#e45756",
    "M": "#72b7b2",
    "P": "#b279a2",
    "Set A": "#ff9da6",
}


def _parse_args() -> argparse.Namespace:
    """Define e interpreta os argumentos de linha de comando do script."""
    parser = argparse.ArgumentParser(
        description="Generate DQN training figures from retained tuning artifacts."
    )
    parser.add_argument(
        "--tuning-dir",
        type=Path,
        default=DEFAULT_TUNING_DIR,
        help=f"Directory with tuning CSV/JSON artifacts (default: {DEFAULT_TUNING_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save figures (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="Output DPI for raster figures.",
    )
    parser.add_argument(
        "--revalidation-dir",
        type=Path,
        default=DEFAULT_REVALIDATION_DIR,
        help=(
            "Directory with expanded revalidation CSV/JSON artifacts "
            f"(default: {DEFAULT_REVALIDATION_DIR})."
        ),
    )
    parser.add_argument(
        "--benchmark-results",
        type=Path,
        default=DEFAULT_BENCHMARK_RESULTS,
        help=(
            "CSV with paired benchmark results used for family-level figures "
            f"(default: {DEFAULT_BENCHMARK_RESULTS})."
        ),
    )
    return parser.parse_args()


def _load_best_trial(tuning_dir: Path) -> int | None:
    """Carrega best trial a partir dos artefatos de resultado."""
    best_config = tuning_dir / "best_config.json"
    if best_config.exists():
        payload = json.loads(best_config.read_text(encoding="utf-8"))
        best_trial = payload.get("best_trial")
        return int(best_trial) if best_trial is not None else None
    return None


def _read_csv(path: Path) -> pd.DataFrame:
    """Le um CSV em DataFrame com validacao basica de existencia."""
    if not path.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
    return pd.read_csv(path)


def _load_revalidation_best_trial(revalidation_dir: Path) -> int | None:
    """Carrega revalidation best trial a partir dos artefatos de resultado."""
    best_config = revalidation_dir / "revalidation_best_config.json"
    if best_config.exists():
        payload = json.loads(best_config.read_text(encoding="utf-8"))
        best_trial = payload.get("best_trial_revalidation")
        return int(best_trial) if best_trial is not None else None
    return None


def _save_figure(fig: plt.Figure, output_base: Path, dpi: int) -> list[Path]:
    """Salva uma figura Matplotlib nos formatos configurados e retorna os caminhos."""
    output_base.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for suffix in (".png", ".pdf"):
        out_path = output_base.with_suffix(suffix)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        saved_paths.append(out_path)
    plt.close(fig)
    return saved_paths


def _style_axes(ax: plt.Axes) -> None:
    """Aplica estilo visual padronizado aos eixos das figuras."""
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis="both", alpha=0.4, linewidth=0.9, linestyle="--")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _prepare_benchmark_pairs(benchmark_results: pd.DataFrame) -> pd.DataFrame:
    """Monta pares ALNS puro versus ALNS-DQN para cada instancia e semente."""
    df = benchmark_results.copy()
    df = df[df["run_status"].astype(str).str.lower() == "ok"].copy()
    keys = ["family", "instance_name", "seed", "compare_csv"]
    metrics = [
        "best_cost",
        "total_time_sec",
        "iter_best_found",
        "time_best_found_sec",
        "accept_rate_better",
        "accept_rate_worse",
        "reject_rate",
    ]
    alns = df[df["scenario"] == "alns_only"][keys + metrics].rename(
        columns={col: f"{col}_alns" for col in metrics}
    )
    dqn = df[df["scenario"] == "alns_dqn"][keys + metrics].rename(
        columns={col: f"{col}_dqn" for col in metrics}
    )
    pairs = alns.merge(dqn, on=keys, how="inner")
    pairs["delta"] = pairs["best_cost_dqn"] - pairs["best_cost_alns"]
    pairs["time_best_diff_sec"] = (
        pairs["time_best_found_sec_dqn"] - pairs["time_best_found_sec_alns"]
    )
    pairs["iter_best_diff"] = pairs["iter_best_found_dqn"] - pairs["iter_best_found_alns"]
    for metric in ["accept_rate_better", "accept_rate_worse", "reject_rate"]:
        pairs[f"{metric}_diff"] = pairs[f"{metric}_dqn"] - pairs[f"{metric}_alns"]
    return pairs


def _resolve_history_path(raw_path: str) -> Path:
    """Resolve o caminho do historico de iteracoes aceitando paths relativos ao projeto."""
    path = Path(str(raw_path))
    return path if path.is_absolute() else (ROOT / path)


def _select_representative_instances(benchmark_results: pd.DataFrame) -> list[dict[str, str]]:
    """Seleciona representative instances conforme filtros e limites configurados."""
    df = benchmark_results.copy()
    df = df[df["run_status"].astype(str).str.lower() == "ok"].copy()
    pair = df.drop_duplicates(subset=["compare_csv"]).dropna(
        subset=["delta_cost_dqn_minus_alns"]
    )
    inst = (
        pair.groupby(["family", "instance_name"], as_index=False)
        .agg(mean_delta=("delta_cost_dqn_minus_alns", "mean"))
    )
    inst["family"] = pd.Categorical(inst["family"], categories=FAMILY_ORDER, ordered=True)
    inst = inst.sort_values(["family", "mean_delta"]).reset_index(drop=True)

    representatives: list[dict[str, str]] = []
    for family in FAMILY_ORDER:
        family_rows = inst[inst["family"] == family]
        if family_rows.empty:
            continue
        best_row = family_rows.iloc[0]
        mean_delta = float(best_row["mean_delta"])
        representatives.append(
            {
                "kind": "Best DQN case" if mean_delta < 0 else "Least unfavorable case",
                "family": str(family),
                "instance_name": str(best_row["instance_name"]),
                "mean_delta": f"{mean_delta:.3f}",
            }
        )
    return representatives


def plot_optuna_curve(optuna_trials: pd.DataFrame, best_trial: int | None) -> plt.Figure:
    """Gera a curva de objetivo Optuna e o melhor valor acumulado por trial."""
    df = optuna_trials.copy()
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df["objective"] = pd.to_numeric(df["objective"], errors="coerce")
    df["state"] = df["state"].astype(str).str.upper()
    df = df.dropna(subset=["trial", "objective"]).sort_values("trial")
    df["best_so_far"] = df["objective"].cummin()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        df["trial"],
        df["objective"],
        color="#bdbdbd",
        linewidth=1.0,
        alpha=0.7,
        zorder=1,
    )
    complete_df = df[df["state"] == "COMPLETE"]
    pruned_df = df[df["state"] == "PRUNED"]
    if not complete_df.empty:
        ax.scatter(
            complete_df["trial"],
            complete_df["objective"],
            color="#4c78a8",
            s=36,
            label="Complete trial",
            zorder=3,
        )
    if not pruned_df.empty:
        ax.scatter(
            pruned_df["trial"],
            pruned_df["objective"],
            color="#7f7f7f",
            marker="x",
            s=52,
            linewidths=1.4,
            label="Pruned trial",
            zorder=4,
        )
    ax.plot(
        df["trial"],
        df["best_so_far"],
        color="#1b9e77",
        linewidth=2.2,
        label="Best objective so far",
    )

    if best_trial is not None:
        row = df[df["trial"] == best_trial]
        if not row.empty:
            x = float(row["trial"].iloc[0])
            y = float(row["objective"].iloc[0])
            ax.scatter([x], [y], color="#d95f02", s=90, zorder=5, label=f"Best trial ({best_trial})")
            ax.annotate(
                f"trial {best_trial}\nobjective={y:.4f}",
                xy=(x, y),
                xytext=(10, -32),
                textcoords="offset points",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#d95f02", "alpha": 0.95},
                arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.0},
            )

    ax.set_xlabel("Trial")
    ax.set_ylabel("Objective (lower is better)")
    _style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_quality_vs_cost(trial_summary: pd.DataFrame, best_trial: int | None) -> plt.Figure:
    """Compara qualidade media e custo computacional dos trials de tuning."""
    df = trial_summary.copy()
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df["objective"] = pd.to_numeric(df["objective"], errors="coerce")
    df["train_time_ratio"] = pd.to_numeric(df["train_time_ratio"], errors="coerce")
    df["mean_time_ratio"] = pd.to_numeric(df["mean_time_ratio"], errors="coerce")
    df["param_train_episodes_total"] = pd.to_numeric(
        df["param_train_episodes_total"], errors="coerce"
    )
    df["status"] = df["status"].astype(str).str.lower()
    df = df.dropna(subset=["trial", "objective", "train_time_ratio", "mean_time_ratio"])
    norm = Normalize(vmin=float(df["mean_time_ratio"].min()), vmax=float(df["mean_time_ratio"].max()))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    complete_df = df[df["status"] == "complete"]
    pruned_df = df[df["status"] == "pruned"]
    scatter = None
    if not complete_df.empty:
        scatter = ax.scatter(
            complete_df["train_time_ratio"],
            complete_df["objective"],
            c=complete_df["mean_time_ratio"],
            cmap="viridis",
            norm=norm,
            s=40 + (complete_df["param_train_episodes_total"].fillna(0) / 12.0),
            alpha=0.9,
            edgecolor="white",
            linewidth=0.7,
            label="Complete trial",
        )
    if not pruned_df.empty:
        ax.scatter(
            pruned_df["train_time_ratio"],
            pruned_df["objective"],
            c=pruned_df["mean_time_ratio"],
            cmap="viridis",
            norm=norm,
            s=55 + (pruned_df["param_train_episodes_total"].fillna(0) / 12.0),
            alpha=0.95,
            marker="X",
            edgecolor="white",
            linewidth=0.7,
            label="Pruned trial",
        )

    if best_trial is not None:
        row = df[df["trial"] == best_trial]
        if not row.empty:
            x = float(row["train_time_ratio"].iloc[0])
            y = float(row["objective"].iloc[0])
            ax.scatter([x], [y], color="#d95f02", s=120, marker="*", zorder=6)
            ax.annotate(
                f"best trial {best_trial}",
                xy=(x, y),
                xytext=(10, 10),
                textcoords="offset points",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#d95f02", "alpha": 0.95},
            )

    top_rows = df.nsmallest(3, "objective")
    for _, row in top_rows.iterrows():
        ax.annotate(
            f"{int(row['trial'])}",
            xy=(float(row["train_time_ratio"]), float(row["objective"])),
            xytext=(6, -6),
            textcoords="offset points",
            fontsize=8,
            color="#333333",
        )

    if scatter is None:
        scatter = ax.scatter([], [], c=[], cmap="viridis", norm=norm)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Mean evaluation runtime ratio")
    ax.set_xlabel("Training time ratio")
    ax.set_ylabel("Objective (lower is better)")
    _style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def _short_instance_name(raw: str) -> str:
    """Extrai um nome curto de instancia a partir de caminho ou identificador longo."""
    try:
        return Path(str(raw)).stem
    except Exception:
        return str(raw)


def plot_trial_rel_gap_all(trial_runs: pd.DataFrame, trial_summary: pd.DataFrame, best_trial: int | None) -> plt.Figure:
    """Mostra a distribuicao de gap relativo por trial nas execucoes de validacao."""
    df = trial_runs.copy()
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df["rel_gap"] = pd.to_numeric(df["rel_gap"], errors="coerce")
    df = df.dropna(subset=["trial", "rel_gap"]).sort_values(["trial"])
    df["rel_gap_pct"] = 100.0 * df["rel_gap"]
    df["instance_short"] = df["instance"].map(_short_instance_name)
    summary = trial_summary.copy()
    summary["trial"] = pd.to_numeric(summary["trial"], errors="coerce")
    summary["status"] = summary["status"].astype(str).str.lower()
    mean_df = (
        df.groupby("trial", as_index=False)
        .agg(mean_rel_gap_pct=("rel_gap_pct", "mean"), n_runs=("rel_gap_pct", "size"))
        .merge(summary[["trial", "status"]], on="trial", how="left")
        .sort_values("trial")
    )

    trials = mean_df["trial"].astype(int).tolist()
    x_positions = list(range(len(trials)))
    fig, ax = plt.subplots(figsize=(11, 5.5))

    bar_colors = [
        "#4c78a8" if str(status) == "complete" else "#9e9e9e"
        for status in mean_df["status"].tolist()
    ]
    ax.bar(
        x_positions,
        mean_df["mean_rel_gap_pct"],
        color=bar_colors,
        alpha=0.75,
        width=0.72,
        zorder=2,
    )

    offsets = [-0.18, -0.06, 0.06, 0.18]
    for idx, trial in enumerate(trials):
        sub = df[df["trial"] == trial].reset_index(drop=True)
        for j, (_, row) in enumerate(sub.iterrows()):
            ax.scatter(
                idx + offsets[j % len(offsets)],
                float(row["rel_gap_pct"]),
                color="#222222",
                s=18,
                alpha=0.7,
                zorder=3,
            )

    ax.plot(
        x_positions,
        mean_df["mean_rel_gap_pct"],
        color="#1b1b1b",
        linewidth=1.2,
        alpha=0.8,
        zorder=4,
    )

    if best_trial is not None and best_trial in trials:
        best_idx = trials.index(best_trial)
        ax.axvspan(best_idx - 0.5, best_idx + 0.5, color="#fff2cc", alpha=0.65, zorder=0)
        best_y = float(mean_df.loc[mean_df["trial"] == best_trial, "mean_rel_gap_pct"].iloc[0])
        ax.scatter(best_idx, best_y, color="#d95f02", s=120, marker="*", zorder=5, label="Best trial")

    ax.axhline(0.0, color="#222222", linewidth=1.0)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Mean relative gap to baseline (%)")
    ax.set_xticks(x_positions)
    ax.set_xticklabels([str(t) for t in trials])
    _style_axes(ax)
    handles = [
        plt.Line2D([0], [0], color="#4c78a8", lw=8, alpha=0.75, label="Complete trial mean"),
        plt.Line2D([0], [0], color="#9e9e9e", lw=8, alpha=0.75, label="Pruned trial mean"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#222222", markersize=6, label="Individual runs"),
    ]
    if best_trial is not None and best_trial in trials:
        handles.append(
            plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#d95f02", markersize=12, label="Best trial")
        )
    ax.legend(handles=handles, frameon=False, ncols=2)
    fig.tight_layout()
    return fig


def plot_validation_metric_by_seed(
    validation_runs: pd.DataFrame,
    metric_col: str,
    y_label: str,
    *,
    best_trial: int | None,
    scale: float = 1.0,
) -> plt.Figure:
    """Plota a variacao por semente de uma metrica de validacao escolhida."""
    df = validation_runs.copy()
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce")
    df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")
    df = df.dropna(subset=["trial", "seed", metric_col]).sort_values(["seed", "trial"])

    trials = sorted(df["trial"].unique())
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
    markers = ["o", "s", "^", "D"]

    if best_trial is not None and best_trial in trials:
        best_idx = trials.index(best_trial)
        ax.axvspan(best_idx - 0.4, best_idx + 0.4, color="#fff2cc", alpha=0.65, zorder=0)

    for idx, seed in enumerate(sorted(df["seed"].unique())):
        sub = df[df["seed"] == seed].sort_values("trial")
        xs = [trials.index(float(t)) for t in sub["trial"].tolist()]
        ys = [float(v) * scale for v in sub[metric_col].tolist()]
        ax.plot(
            xs,
            ys,
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            linewidth=1.8,
            markersize=5.5,
            label=f"Seed {int(seed)}",
        )

    ax.set_xlabel("Top-k validation trial")
    ax.set_ylabel(y_label)
    ax.set_xticks(list(range(len(trials))))
    ax.set_xticklabels([str(int(t)) for t in trials])
    _style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_revalidation_ranking(
    optuna_trials: pd.DataFrame,
    revalidation_summary: pd.DataFrame,
    best_trial: int | None,
) -> plt.Figure:
    """Ordena candidatos revalidados pelo desempenho agregado de holdout."""
    trials_df = optuna_trials.copy()
    trials_df["trial"] = pd.to_numeric(trials_df["trial"], errors="coerce")
    trials_df["objective"] = pd.to_numeric(trials_df["objective"], errors="coerce")
    trials_df["state"] = trials_df["state"].astype(str).str.upper()
    trials_df = trials_df.dropna(subset=["trial", "objective"]).sort_values("trial")

    reval_df = revalidation_summary.copy()
    numeric_cols = ["trial", "revalidation_objective", "mean_rel_gap", "mean_time_ratio"]
    for col in numeric_cols:
        reval_df[col] = pd.to_numeric(reval_df[col], errors="coerce")
    reval_df = reval_df.dropna(subset=numeric_cols)
    reval_df["mean_rel_gap_pct"] = 100.0 * reval_df["mean_rel_gap"]

    merged = trials_df.merge(
        reval_df[["trial", "revalidation_objective", "mean_rel_gap_pct", "mean_time_ratio"]],
        on="trial",
        how="left",
    )
    merged["trial_int"] = merged["trial"].astype(int)

    fig, ax = plt.subplots(figsize=(11.8, 5.8))

    if not reval_df.empty:
        xmin = float(reval_df["trial"].min()) - 0.5
        xmax = float(reval_df["trial"].max()) + 0.5
        ax.axvspan(xmin, xmax, color="#f3f3f3", alpha=0.9, zorder=0)
        ymax_hint = max(
            float(merged["objective"].max()),
            float(reval_df["revalidation_objective"].max()),
        )
        ax.text(
            (xmin + xmax) / 2.0,
            ymax_hint * 1.045,
            "Expanded holdout reevaluated subset",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#555555",
        )

    ax.plot(
        merged["trial_int"],
        merged["objective"],
        color="#b0b0b0",
        linewidth=1.2,
        alpha=0.9,
        label="Original tuning objective",
        zorder=1,
    )

    complete_df = merged[merged["state"] == "COMPLETE"]
    pruned_df = merged[merged["state"] == "PRUNED"]
    if not complete_df.empty:
        ax.scatter(
            complete_df["trial_int"],
            complete_df["objective"],
            color="#4c78a8",
            s=36,
            edgecolor="white",
            linewidth=0.5,
            label="Complete trial",
            zorder=3,
        )
    if not pruned_df.empty:
        ax.scatter(
            pruned_df["trial_int"],
            pruned_df["objective"],
            color="#7f7f7f",
            marker="x",
            s=48,
            linewidths=1.3,
            label="Pruned trial",
            zorder=4,
        )

    reevaluated = merged.dropna(subset=["revalidation_objective"]).sort_values("trial_int")
    if not reevaluated.empty:
        ax.plot(
            reevaluated["trial_int"],
            reevaluated["revalidation_objective"],
            color="#1b9e77",
            linewidth=2.2,
            marker="s",
            markersize=5.8,
            label="Expanded-holdout revalidation",
            zorder=5,
        )
        for _, row in reevaluated.iterrows():
            ax.annotate(
                f"{int(row['trial_int'])}",
                xy=(float(row["trial_int"]), float(row["revalidation_objective"])),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#1b9e77",
            )

    if best_trial is not None:
        row = reevaluated[reevaluated["trial_int"] == int(best_trial)]
        if not row.empty:
            x = float(row["trial_int"].iloc[0])
            y = float(row["revalidation_objective"].iloc[0])
            gap = float(row["mean_rel_gap_pct"].iloc[0])
            time_ratio = float(row["mean_time_ratio"].iloc[0])
            ax.scatter([x], [y], color="#d95f02", s=120, marker="*", zorder=6)
            ax.annotate(
                f"best after revalidation: trial {best_trial}\n"
                f"gap {gap:+.2f}% | {time_ratio:.2f}x",
                xy=(x, y),
                xytext=(10, -34),
                textcoords="offset points",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#d95f02", "alpha": 0.95},
                arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.0},
            )

    ax.set_xlabel("Trial")
    ax.set_ylabel("Objective (lower is better)")
    ax.set_xticks(merged["trial_int"].tolist())
    _style_axes(ax)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    fig.tight_layout()
    return fig


def plot_revalidation_family_profile(
    revalidation_runs: pd.DataFrame, best_trial: int | None
) -> plt.Figure:
    """Resume gaps de revalidacao por familia de instancias."""
    if best_trial is None:
        raise ValueError("Best revalidation trial is required for family profile plots.")

    df = revalidation_runs.copy()
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df["rel_gap"] = pd.to_numeric(df["rel_gap"], errors="coerce")
    df["time_ratio"] = pd.to_numeric(df["time_ratio"], errors="coerce")
    df = df[
        (df["trial"] == float(best_trial))
        & (df["status"].astype(str).str.lower() == "ok")
    ].dropna(subset=["rel_gap", "time_ratio"])

    family_stats = (
        df.groupby("family", as_index=False)
        .agg(
            mean_rel_gap=("rel_gap", "mean"),
            mean_time_ratio=("time_ratio", "mean"),
            n_runs=("rel_gap", "size"),
        )
    )
    family_stats["mean_rel_gap_pct"] = 100.0 * family_stats["mean_rel_gap"]
    family_stats["family"] = pd.Categorical(
        family_stats["family"], categories=FAMILY_ORDER, ordered=True
    )
    family_stats = family_stats.sort_values("family")

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.axhline(0.0, color="#222222", linewidth=1.0)
    ax.axvline(1.0, color="#666666", linewidth=1.0, linestyle="--")

    label_offsets = {
        "Solomon": (8, 7),
        "B": (8, -10),
        "E": (8, 5),
        "F": (8, -10),
        "M": (8, 8),
        "P": (8, -9),
        "Set A": (8, 7),
    }

    for _, row in family_stats.iterrows():
        family = str(row["family"])
        x = float(row["mean_time_ratio"])
        y = float(row["mean_rel_gap_pct"])
        size = 40 + (float(row["n_runs"]) * 3.2)
        ax.scatter(
            [x],
            [y],
            s=size,
            color=FAMILY_COLORS.get(family, "#4c78a8"),
            edgecolor="white",
            linewidth=0.8,
            alpha=0.95,
            zorder=3,
        )
        dx, dy = label_offsets.get(family, (8, 6))
        ax.annotate(
            f"{family}\n{row['n_runs']} runs",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.8,
            color="#333333",
        )

    ax.text(
        1.02,
        float(family_stats["mean_rel_gap_pct"].max()) + 0.12,
        "slower than ALNS",
        fontsize=8.5,
        color="#666666",
        ha="left",
        va="bottom",
    )
    ax.text(
        1.0,
        0.05,
        "better quality",
        fontsize=8.5,
        color="#666666",
        ha="right",
        va="bottom",
    )

    x_min = min(0.85, float(family_stats["mean_time_ratio"].min()) - 0.15)
    x_max = float(family_stats["mean_time_ratio"].max()) + 0.45
    y_span = max(abs(float(family_stats["mean_rel_gap_pct"].min())), abs(float(family_stats["mean_rel_gap_pct"].max())), 0.5)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-1.2 * y_span, 1.2 * y_span)
    ax.set_xlabel("Mean runtime ratio to ALNS")
    ax.set_ylabel("Mean relative gap to baseline (%)")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_revalidation_instance_distribution(
    revalidation_instance_summary: pd.DataFrame, best_trial: int | None
) -> plt.Figure:
    """Mostra a distribuicao de desempenho de revalidacao por instancia."""
    if best_trial is None:
        raise ValueError("Best revalidation trial is required for instance distribution plots.")

    df = revalidation_instance_summary.copy()
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df["mean_rel_gap"] = pd.to_numeric(df["mean_rel_gap"], errors="coerce")
    df["mean_time_ratio"] = pd.to_numeric(df["mean_time_ratio"], errors="coerce")
    df = df[df["trial"] == float(best_trial)].dropna(
        subset=["mean_rel_gap", "mean_time_ratio"]
    ).copy()
    df["mean_rel_gap_pct"] = 100.0 * df["mean_rel_gap"]
    df["instance_label"] = (
        df["instance_name"].map(_short_instance_name) + " (" + df["family"].astype(str) + ")"
    )
    df = df.sort_values("mean_rel_gap_pct").reset_index(drop=True)

    focus = pd.concat([df.head(6), df.tail(6)], axis=0, ignore_index=True)
    focus = focus.drop_duplicates(subset=["instance_label"]).sort_values("mean_rel_gap_pct")

    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    colors = [FAMILY_COLORS.get(str(f), "#4c78a8") for f in focus["family"].tolist()]
    bars = ax.barh(
        focus["instance_label"],
        focus["mean_rel_gap_pct"],
        color=colors,
        alpha=0.9,
    )
    ax.axvline(0.0, color="#222222", linewidth=1.0)

    span = max(
        abs(float(focus["mean_rel_gap_pct"].min())),
        abs(float(focus["mean_rel_gap_pct"].max())),
        1.0,
    )
    ax.set_xlim(-1.15 * span, 1.15 * span)
    for bar, (_, row) in zip(bars, focus.iterrows()):
        value = float(row["mean_rel_gap_pct"])
        offset = 0.03 * span if value >= 0 else -0.03 * span
        ax.text(
            value + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{row['mean_time_ratio']:.2f}x",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8.6,
            color="#333333",
        )

    ax.set_xlabel("Mean relative gap to baseline (%)")
    ax.set_ylabel("Extreme holdout instances")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_benchmark_family_profile(benchmark_results: pd.DataFrame) -> plt.Figure:
    """Compara o delta ALNS-DQN menos ALNS puro agregado por familia."""
    df = benchmark_results.copy()
    df["delta_cost_dqn_minus_alns"] = pd.to_numeric(
        df["delta_cost_dqn_minus_alns"], errors="coerce"
    )
    df = df.drop_duplicates(subset=["compare_csv"]).dropna(
        subset=["family", "delta_cost_dqn_minus_alns"]
    )

    family_stats = (
        df.groupby("family", as_index=False)
        .agg(
            runs=("delta_cost_dqn_minus_alns", "size"),
            dqn_better=("delta_cost_dqn_minus_alns", lambda s: int((s < -1e-9).sum())),
            alns_better=("delta_cost_dqn_minus_alns", lambda s: int((s > 1e-9).sum())),
            ties=("delta_cost_dqn_minus_alns", lambda s: int((s.abs() <= 1e-9).sum())),
            mean_delta=("delta_cost_dqn_minus_alns", "mean"),
        )
    )
    family_stats["family"] = pd.Categorical(
        family_stats["family"], categories=FAMILY_ORDER, ordered=True
    )
    family_stats = family_stats.sort_values("family")

    outcome_share = family_stats.set_index("family")[["dqn_better", "ties", "alns_better"]]
    outcome_share = outcome_share.div(outcome_share.sum(axis=1), axis=0)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.3), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )

    delta_colors = [
        "#1b9e77" if value < 0 else "#d95f02"
        for value in family_stats["mean_delta"].tolist()
    ]
    ax1.barh(
        family_stats["family"].astype(str),
        family_stats["mean_delta"],
        color=delta_colors,
        alpha=0.85,
    )
    ax1.axvline(0.0, color="#222222", linewidth=1.0)
    xmin = float(family_stats["mean_delta"].min())
    xmax = float(family_stats["mean_delta"].max())
    span = max(abs(xmin), abs(xmax), 2.0)
    ax1.set_xlim(-1.15 * span, 1.15 * span)
    for _, row in family_stats.iterrows():
        xpos = float(row["mean_delta"])
        offset = 0.05 * span if xpos >= 0 else -0.05 * span
        ax1.text(
            xpos + offset,
            str(row["family"]),
            f"n={int(row['runs'])}",
            va="center",
            ha="left" if xpos >= 0 else "right",
            fontsize=9,
            color="#333333",
        )
    ax1.set_xlabel("Mean Delta (cost DQN minus cost ALNS)")
    ax1.set_ylabel("Family")
    _style_axes(ax1)
    ax1.invert_yaxis()

    left = pd.Series(0.0, index=outcome_share.index, dtype=float)
    outcome_colors = {
        "dqn_better": "#1b9e77",
        "ties": "#bdbdbd",
        "alns_better": "#d95f02",
    }
    outcome_labels = {
        "dqn_better": "DQN better",
        "ties": "Tie",
        "alns_better": "ALNS better",
    }
    for outcome in ["dqn_better", "ties", "alns_better"]:
        widths = outcome_share.get(outcome, pd.Series(0.0, index=outcome_share.index))
        ax2.barh(
            outcome_share.index,
            widths * 100.0,
            left=left * 100.0,
            color=outcome_colors[outcome],
            alpha=0.88,
            label=outcome_labels[outcome],
        )
        left = left + widths
    ax2.set_xlabel("Share of paired runs (%)")
    ax2.set_ylabel("Family")
    ax2.set_xlim(0.0, 100.0)
    _style_axes(ax2)
    ax2.invert_yaxis()
    ax2.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    return fig


def plot_benchmark_instance_distribution(benchmark_results: pd.DataFrame) -> plt.Figure:
    """Mostra a distribuicao de deltas por instancia no benchmark final."""
    df = benchmark_results.copy()
    df["delta_cost_dqn_minus_alns"] = pd.to_numeric(
        df["delta_cost_dqn_minus_alns"], errors="coerce"
    )
    df = df.drop_duplicates(subset=["compare_csv"]).dropna(
        subset=["family", "instance_name", "delta_cost_dqn_minus_alns"]
    )

    instance_stats = (
        df.groupby(["family", "instance_name"], as_index=False)
        .agg(mean_delta=("delta_cost_dqn_minus_alns", "mean"))
        .sort_values("mean_delta")
        .reset_index(drop=True)
    )
    instance_stats["instance_short"] = instance_stats["instance_name"].map(_short_instance_name)
    instance_stats["order"] = instance_stats.index + 1

    fig, ax = plt.subplots(figsize=(12.8, 5.8))
    ax.plot(
        instance_stats["order"],
        instance_stats["mean_delta"],
        color="#8f8f8f",
        linewidth=1.0,
        alpha=0.55,
        zorder=1,
    )

    for family in FAMILY_ORDER:
        sub = instance_stats[instance_stats["family"] == family]
        if sub.empty:
            continue
        ax.scatter(
            sub["order"],
            sub["mean_delta"],
            s=34,
            color=FAMILY_COLORS.get(family, "#4c78a8"),
            edgecolor="white",
            linewidth=0.4,
            alpha=0.92,
            label=family,
            zorder=3,
        )

    annotations = pd.concat(
        [instance_stats.head(3), instance_stats.tail(3)],
        axis=0,
        ignore_index=True,
    ).drop_duplicates(subset=["instance_short"])
    x_offsets = [-10, 0, 10, -16, 0, 16]
    for idx, (_, row) in enumerate(annotations.iterrows()):
        direction = 12 if idx < 3 else -18
        ax.annotate(
            row["instance_short"],
            xy=(float(row["order"]), float(row["mean_delta"])),
            xytext=(x_offsets[idx % len(x_offsets)], direction),
            textcoords="offset points",
            ha="center",
            va="bottom" if direction > 0 else "top",
            fontsize=8.5,
            color="#333333",
        )

    max_order = int(instance_stats["order"].max())
    xticks = sorted({1, 20, 40, 60, 80, 100, max_order})
    ax.axhline(0.0, color="#222222", linewidth=1.0)
    ax.set_xlabel("Benchmark instances ordered by mean Delta")
    ax.set_ylabel("Mean Delta (cost DQN minus cost ALNS)")
    ax.set_xticks(xticks)
    _style_axes(ax)
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    return fig


def plot_benchmark_time_to_best(pairs: pd.DataFrame) -> plt.Figure:
    """Compara o tempo ate a melhor solucao entre ALNS puro e ALNS-DQN."""
    family_stats = (
        pairs.groupby("family", as_index=False)
        .agg(
            median_time_best_diff_sec=("time_best_diff_sec", "median"),
            median_iter_best_diff=("iter_best_diff", "median"),
        )
    )
    family_stats["family"] = pd.Categorical(
        family_stats["family"], categories=FAMILY_ORDER, ordered=True
    )
    family_stats = family_stats.sort_values("family")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 5.3), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    time_colors = [
        "#1b9e77" if value < 0 else "#d95f02"
        for value in family_stats["median_time_best_diff_sec"].tolist()
    ]
    ax1.barh(
        family_stats["family"].astype(str),
        family_stats["median_time_best_diff_sec"],
        color=time_colors,
        alpha=0.88,
    )
    ax1.axvline(0.0, color="#222222", linewidth=1.0)
    span1 = max(
        abs(float(family_stats["median_time_best_diff_sec"].min())),
        abs(float(family_stats["median_time_best_diff_sec"].max())),
        1.0,
    )
    ax1.set_xlim(-1.15 * span1, 1.15 * span1)
    ax1.set_xlabel("Median difference in time-to-best (DQN - ALNS, s)")
    ax1.set_ylabel("Family")
    _style_axes(ax1)
    ax1.invert_yaxis()

    iter_colors = [
        "#1b9e77" if value < 0 else "#d95f02"
        for value in family_stats["median_iter_best_diff"].tolist()
    ]
    ax2.barh(
        family_stats["family"].astype(str),
        family_stats["median_iter_best_diff"],
        color=iter_colors,
        alpha=0.88,
    )
    ax2.axvline(0.0, color="#222222", linewidth=1.0)
    span2 = max(
        abs(float(family_stats["median_iter_best_diff"].min())),
        abs(float(family_stats["median_iter_best_diff"].max())),
        1.0,
    )
    ax2.set_xlim(-1.2 * span2, 1.2 * span2)
    ax2.set_xlabel("Median difference in best iteration (DQN - ALNS)")
    ax2.set_ylabel("Family")
    _style_axes(ax2)
    ax2.invert_yaxis()

    fig.tight_layout()
    return fig


def plot_benchmark_acceptance_deltas(pairs: pd.DataFrame) -> plt.Figure:
    """Plota diferencas nas taxas de aceitacao entre os dois cenarios."""
    family_stats = (
        pairs.groupby("family", as_index=False)
        .agg(
            diff_accept_better=("accept_rate_better_diff", "mean"),
            diff_accept_worse=("accept_rate_worse_diff", "mean"),
            diff_reject=("reject_rate_diff", "mean"),
        )
    )
    family_stats["family"] = pd.Categorical(
        family_stats["family"], categories=FAMILY_ORDER, ordered=True
    )
    family_stats = family_stats.sort_values("family")

    metrics = [
        ("diff_accept_better", "Mean delta accepted improving (p.p.)"),
        ("diff_accept_worse", "Mean delta accepted worsening (p.p.)"),
        ("diff_reject", "Mean delta rejected (p.p.)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.4), sharey=True)
    for ax, (col, xlabel) in zip(axes, metrics):
        values = 100.0 * family_stats[col]
        colors = ["#1b9e77" if value >= 0 else "#d95f02" for value in values.tolist()]
        ax.barh(family_stats["family"].astype(str), values, color=colors, alpha=0.88)
        ax.axvline(0.0, color="#222222", linewidth=1.0)
        span = max(abs(float(values.min())), abs(float(values.max())), 0.5)
        ax.set_xlim(-1.2 * span, 1.2 * span)
        ax.set_xlabel(xlabel)
        _style_axes(ax)
        ax.invert_yaxis()
    axes[0].set_ylabel("Family")
    fig.tight_layout()
    return fig


def plot_benchmark_delta_distribution(pairs: pd.DataFrame) -> plt.Figure:
    """Visualiza a distribuicao geral do delta de custo DQN menos baseline."""
    delta = pd.to_numeric(pairs["delta"], errors="coerce").dropna()
    negative = delta[delta < -1e-9]
    positive = delta[delta > 1e-9]
    ties = int((delta.abs() <= 1e-9).sum())

    nonzero = delta[delta.abs() > 1e-9]
    wil = stats.wilcoxon(nonzero)
    wins = int((delta < -1e-9).sum())
    losses = int((delta > 1e-9).sum())
    sign = stats.binomtest(wins, wins + losses, 0.5, alternative="two-sided")

    fig, ax = plt.subplots(figsize=(10.8, 5.5))
    bins = 32
    ax.hist(negative, bins=bins, color="#1b9e77", alpha=0.82, label="DQN better")
    ax.hist(positive, bins=bins, color="#d95f02", alpha=0.76, label="ALNS better")
    ax.axvline(0.0, color="#222222", linewidth=1.0, label="Tie threshold")
    ax.axvline(float(delta.mean()), color="#4c78a8", linewidth=1.6, linestyle="--", label="Mean Delta")
    ax.axvline(float(delta.median()), color="#7b6fd0", linewidth=1.6, linestyle=":", label="Median Delta")

    stats_text = (
        f"Pairs: {len(delta)}\n"
        f"DQN better: {wins}\n"
        f"ALNS better: {losses}\n"
        f"Ties: {ties}\n"
        f"Sign test p = {sign.pvalue:.4g}\n"
        f"Wilcoxon p = {wil.pvalue:.4g}"
    )
    ax.text(
        0.985,
        0.98,
        stats_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#bdbdbd", "alpha": 0.96},
    )
    ax.set_xlabel("Paired Delta (cost DQN minus cost ALNS)")
    ax.set_ylabel("Number of paired runs")
    _style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_benchmark_convergence_profiles(benchmark_results: pd.DataFrame) -> plt.Figure:
    """Monta perfis representativos de convergencia a partir dos historicos salvos."""
    representatives = _select_representative_instances(benchmark_results)
    df = benchmark_results.copy()
    df = df[df["run_status"].astype(str).str.lower() == "ok"].copy()

    ncols = 4
    nrows = (len(representatives) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.0, 7.6), sharey=True)
    axes_flat = list(axes.flatten()) if hasattr(axes, "flatten") else [axes]
    scenario_specs = {
        "alns_only": {"color": "#d95f02", "label": "Classical ALNS"},
        "alns_dqn": {"color": "#1b9e77", "label": "ALNS+DQN"},
    }

    for ax, rep in zip(axes_flat, representatives):
        rep_rows = df[df["instance_name"] == rep["instance_name"]].copy()
        max_it = 0
        for scenario, spec in scenario_specs.items():
            curves = []
            scenario_rows = rep_rows[rep_rows["scenario"] == scenario]
            for _, row in scenario_rows.iterrows():
                history_path = _resolve_history_path(str(row["iter_history_csv"]))
                if not history_path.exists():
                    continue
                hist = pd.read_csv(history_path)
                if hist.empty or "best_cost_so_far" not in hist.columns or "cost_prev" not in hist.columns:
                    continue
                initial_cost = float(hist["cost_prev"].iloc[0])
                if abs(initial_cost) <= 1e-9:
                    continue
                improvement_pct = 100.0 * (
                    (initial_cost - pd.to_numeric(hist["best_cost_so_far"], errors="coerce")) / initial_cost
                )
                curve = pd.DataFrame(
                    {
                        "it": pd.to_numeric(hist["it"], errors="coerce"),
                        "improvement_pct": improvement_pct,
                    }
                ).dropna(subset=["it", "improvement_pct"])
                if curve.empty:
                    continue
                curve["seed"] = int(row["seed"])
                curves.append(curve)
                max_it = max(max_it, int(curve["it"].max()))

            if not curves:
                continue
            merged = pd.concat(curves, ignore_index=True)
            agg = (
                merged.groupby("it", as_index=False)
                .agg(
                    mean_improvement=("improvement_pct", "mean"),
                    std_improvement=("improvement_pct", "std"),
                )
                .sort_values("it")
            )
            std = agg["std_improvement"].fillna(0.0)
            ax.plot(
                agg["it"],
                agg["mean_improvement"],
                color=spec["color"],
                linewidth=2.0,
                label=spec["label"],
            )
            ax.fill_between(
                agg["it"],
                agg["mean_improvement"] - std,
                agg["mean_improvement"] + std,
                color=spec["color"],
                alpha=0.15,
            )

        ax.set_xlim(1, max(max_it, 1))
        ax.set_xlabel("Iteration")
        _style_axes(ax)
        ax.text(
            0.03,
            0.97,
            f"{rep['family']}\n{_short_instance_name(rep['instance_name'])}\n"
            f"{rep['kind']} | mean Delta {rep['mean_delta']}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.4,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#d9d9d9", "alpha": 0.95},
        )

    for ax in axes_flat[len(representatives):]:
        ax.set_visible(False)

    first_visible = axes_flat[0]
    first_visible.set_ylabel("Relative improvement from initial cost (%)")
    handles, labels = first_visible.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    return fig


def main() -> None:
    """Executa o fluxo principal do script a partir dos argumentos de linha de comando."""
    args = _parse_args()
    tuning_dir = args.tuning_dir.resolve()
    output_dir = args.output_dir.resolve()
    best_trial = _load_best_trial(tuning_dir)
    revalidation_dir = args.revalidation_dir.resolve()
    benchmark_results_path = args.benchmark_results.resolve()

    optuna_trials = _read_csv(tuning_dir / "optuna_trials.csv")
    trial_summary = _read_csv(tuning_dir / "trial_summary.csv")
    trial_runs = _read_csv(tuning_dir / "trial_runs.csv")
    validation_runs = _read_csv(tuning_dir / "validation_topk_runs.csv")

    figures: list[tuple[plt.Figure, Path]] = [
        (
            plot_optuna_curve(optuna_trials, best_trial),
            output_dir / "figure2_dqn_tuning_curve",
        ),
        (
            plot_quality_vs_cost(trial_summary, best_trial),
            output_dir / "figure3_dqn_quality_vs_cost",
        ),
        (
            plot_trial_rel_gap_all(trial_runs, trial_summary, best_trial),
            output_dir / "figure4_dqn_validation_rel_gap",
        ),
        (
            plot_validation_metric_by_seed(
                validation_runs,
                "rel_gap",
                "Validation relative gap to baseline (%)",
                best_trial=best_trial,
                scale=100.0,
            ),
            output_dir / "figure5_dqn_validation_instance_rel_gap",
        ),
        (
            plot_validation_metric_by_seed(
                validation_runs,
                "time_ratio",
                "Validation runtime ratio",
                best_trial=best_trial,
            ),
            output_dir / "figure6_dqn_validation_instance_time_ratio",
        ),
    ]

    if revalidation_dir.exists():
        revalidation_best_trial = _load_revalidation_best_trial(revalidation_dir)
        revalidation_summary = _read_csv(revalidation_dir / "revalidation_summary.csv")
        revalidation_runs = _read_csv(revalidation_dir / "revalidation_runs.csv")
        revalidation_instance_summary = _read_csv(
            revalidation_dir / "revalidation_instance_summary.csv"
        )
        figures.extend(
            [
                (
                    plot_revalidation_ranking(
                        optuna_trials, revalidation_summary, revalidation_best_trial
                    ),
                    output_dir / "figure7_dqn_revalidation_ranking",
                ),
                (
                    plot_revalidation_family_profile(revalidation_runs, revalidation_best_trial),
                    output_dir / "figure8_dqn_revalidation_family_profile",
                ),
                (
                    plot_revalidation_instance_distribution(
                        revalidation_instance_summary, revalidation_best_trial
                    ),
                    output_dir / "figure9_dqn_revalidation_instance_distribution",
                ),
            ]
        )

    if benchmark_results_path.exists():
        benchmark_results = _read_csv(benchmark_results_path)
        benchmark_pairs = _prepare_benchmark_pairs(benchmark_results)
        figures.extend(
            [
                (
                    plot_benchmark_family_profile(benchmark_results),
                    output_dir / "figure10_benchmark_family_profile",
                ),
                (
                    plot_benchmark_instance_distribution(benchmark_results),
                    output_dir / "figure11_benchmark_instance_distribution",
                ),
                (
                    plot_benchmark_time_to_best(benchmark_pairs),
                    output_dir / "figure12_benchmark_time_to_best",
                ),
                (
                    plot_benchmark_acceptance_deltas(benchmark_pairs),
                    output_dir / "figure13_benchmark_acceptance_deltas",
                ),
                (
                    plot_benchmark_delta_distribution(benchmark_pairs),
                    output_dir / "figure14_benchmark_delta_distribution",
                ),
                (
                    plot_benchmark_convergence_profiles(benchmark_results),
                    output_dir / "figure15_benchmark_convergence_profiles",
                ),
            ]
        )

    saved: list[Path] = []
    for fig, output_base in figures:
        saved.extend(_save_figure(fig, output_base, dpi=int(args.dpi)))

    print("Figuras geradas:")
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
