"""Generate final benchmark figures for the ALNS+DQN experiments.

The figures are based on the final multi-family 80/20 experiment and are saved
in a dedicated output directory. PNG is rasterized according to ``--dpi``;
PDF and EPS are vector formats when supported by the plotted Matplotlib artists.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_DIR = ROOT / "resultados_experimento_final_80_20_sem_xl"
DEFAULT_OUTPUT_DIR = ROOT / "figures" / "generated_all_candidates"
FAMILY_ORDER = ["Solomon", "B", "E", "F", "M", "P", "Set A", "DIMACS", "Golden", "X"]

COLORS = {
    "alns": "#4c78a8",
    "dqn": "#f58518",
    "dominant": "#54a24b",
    "tie": "#9d9d9d",
    "timeout": "#e45756",
    "accent": "#b279a2",
    "light": "#f2f2f2",
}

AGGREGATE_BLUES = {
    "planned": "#b9d7f0",
    "completed": "#7fb3e5",
    "timeout": "#d7e6f5",
    "dqn_cost": "#6f9ed0",
    "alns_cost": "#b5d2ec",
    "tie": "#edf5fc",
    "dqn_fast": "#7fb3e5",
    "alns_fast": "#d8e8f6",
    "dominant": "#5b9bd5",
    "edge": "#6f879e",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final benchmark figures.")
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=DEFAULT_EXPERIMENT_DIR,
        help=f"Final experiment directory (default: {DEFAULT_EXPERIMENT_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save figures (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument("--dpi", type=int, default=240, help="Raster output DPI, mainly for PNG.")
    parser.add_argument(
        "--formats",
        default="png,pdf",
        help="Comma-separated output formats, for example: png,pdf,eps.",
    )
    return parser.parse_args()


def parse_formats(raw: str) -> tuple[str, ...]:
    formats = tuple(
        fmt.strip().lower().lstrip(".")
        for fmt in str(raw).split(",")
        if fmt.strip()
    )
    allowed = {"png", "pdf", "eps", "svg"}
    invalid = sorted(set(formats) - allowed)
    if invalid:
        raise ValueError(f"Unsupported figure format(s): {', '.join(invalid)}")
    if not formats:
        raise ValueError("At least one output format must be provided.")
    return formats


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    return pd.read_csv(path)


def save_figure(fig: plt.Figure, output_base: Path, dpi: int, formats: tuple[str, ...]) -> list[Path]:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for fmt in formats:
        out = output_base.with_suffix(f".{fmt}")
        fig.savefig(out, dpi=dpi, bbox_inches="tight", format=fmt)
        paths.append(out)
    plt.close(fig)
    return paths


def style_axis(ax: plt.Axes, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, alpha=0.28, linewidth=0.8, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def completed_pairs(results: pd.DataFrame) -> pd.DataFrame:
    df = results.copy()
    df = df[(df["run_status"] == "ok") & (df["scenario_status"] == "ok")].copy()
    metrics = [
        "best_cost",
        "total_time_sec",
        "time_best_found_sec",
        "iter_best_found",
        "accept_rate_better",
        "accept_rate_worse",
        "reject_rate",
    ]
    numeric_cols = metrics + ["seed"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    keys = ["row_id", "family", "instance_name", "seed"]
    alns = df[df["scenario"] == "alns_only"][keys + metrics].rename(
        columns={col: f"{col}_alns" for col in metrics}
    )
    dqn = df[df["scenario"] == "alns_dqn"][keys + metrics].rename(
        columns={col: f"{col}_dqn" for col in metrics}
    )
    pairs = alns.merge(dqn, on=keys, how="inner")
    pairs["delta"] = pairs["best_cost_dqn"] - pairs["best_cost_alns"]
    pairs["runtime_ratio"] = pairs["total_time_sec_dqn"] / pairs["total_time_sec_alns"]
    pairs["dqn_cost_win"] = pairs["delta"] < -1e-9
    pairs["alns_cost_win"] = pairs["delta"] > 1e-9
    pairs["tie"] = pairs["delta"].abs() <= 1e-9
    pairs["dqn_faster"] = pairs["runtime_ratio"] < 1.0
    pairs["dominant_dqn"] = pairs["dqn_cost_win"] & pairs["dqn_faster"]
    pairs["time_to_best_diff"] = (
        pairs["time_best_found_sec_dqn"] - pairs["time_best_found_sec_alns"]
    )
    pairs["iter_best_diff"] = pairs["iter_best_found_dqn"] - pairs["iter_best_found_alns"]
    for metric in ("accept_rate_better", "accept_rate_worse", "reject_rate"):
        pairs[f"{metric}_diff"] = pairs[f"{metric}_dqn"] - pairs[f"{metric}_alns"]
    pairs["family"] = pd.Categorical(pairs["family"], categories=FAMILY_ORDER, ordered=True)
    return pairs.sort_values(["family", "instance_name", "seed"]).reset_index(drop=True)


def pct(value: float, total: float) -> float:
    return 100.0 * value / total if total else 0.0


def family_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for family, group in pairs.groupby("family", observed=True):
        n = len(group)
        rows.append(
            {
                "family": str(family),
                "completed": n,
                "dqn_cost_win_pct": pct(group["dqn_cost_win"].sum(), n),
                "dqn_faster_pct": pct(group["dqn_faster"].sum(), n),
                "dominant_pct": pct(group["dominant_dqn"].sum(), n),
                "dqn_cost_wins": int(group["dqn_cost_win"].sum()),
                "dqn_faster": int(group["dqn_faster"].sum()),
                "dominant": int(group["dominant_dqn"].sum()),
                "median_runtime_ratio": group["runtime_ratio"].median(),
                "mean_delta": group["delta"].mean(),
            }
        )
    out = pd.DataFrame(rows)
    out["family"] = pd.Categorical(out["family"], categories=FAMILY_ORDER, ordered=True)
    return out.sort_values("family").reset_index(drop=True)


def plot_aggregate_profile(pairs: pd.DataFrame, matrix: pd.DataFrame) -> plt.Figure:
    total_planned = len(matrix)
    completed = len(pairs)
    timeout = int((matrix["status"] == "timeout").sum())
    dqn_cost = int(pairs["dqn_cost_win"].sum())
    alns_cost = int(pairs["alns_cost_win"].sum())
    ties = int(pairs["tie"].sum())
    dqn_fast = int(pairs["dqn_faster"].sum())
    alns_fast = completed - dqn_fast
    dominant = int(pairs["dominant_dqn"].sum())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    ax = axes[0]
    labels = ["Planned", "Completed", "Timeout"]
    values = [total_planned, completed, timeout]
    colors = [AGGREGATE_BLUES["planned"], AGGREGATE_BLUES["completed"], AGGREGATE_BLUES["timeout"]]
    bars = ax.bar(labels, values, color=colors, edgecolor=AGGREGATE_BLUES["edge"], linewidth=0.7)
    ax.set_ylabel("Paired comparisons")
    style_axis(ax)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax = axes[1]
    labels = ["DQN lower cost", "ALNS lower cost", "Ties", "DQN faster", "ALNS faster", "Dominant DQN"]
    values = [dqn_cost, alns_cost, ties, dqn_fast, alns_fast, dominant]
    colors = [
        AGGREGATE_BLUES["dqn_cost"],
        AGGREGATE_BLUES["alns_cost"],
        AGGREGATE_BLUES["tie"],
        AGGREGATE_BLUES["dqn_fast"],
        AGGREGATE_BLUES["alns_fast"],
        AGGREGATE_BLUES["dominant"],
    ]
    bars = ax.barh(labels, values, color=colors, edgecolor=AGGREGATE_BLUES["edge"], linewidth=0.7)
    ax.set_xlabel("Completed pairs")
    style_axis(ax, "x")
    for bar, value in zip(bars, values):
        ax.text(
            value + max(values) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value} ({pct(value, completed):.1f}%)",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, max(values) * 1.22)
    return fig


def plot_aggregate_coverage(matrix: pd.DataFrame) -> plt.Figure:
    total_planned = len(matrix)
    completed = int((matrix["status"] == "ok").sum())
    timeout = int((matrix["status"] == "timeout").sum())

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    labels = ["Planned", "Completed", "Timeout"]
    values = [total_planned, completed, timeout]
    colors = [AGGREGATE_BLUES["planned"], AGGREGATE_BLUES["completed"], AGGREGATE_BLUES["timeout"]]
    bars = ax.bar(labels, values, color=colors, edgecolor=AGGREGATE_BLUES["edge"], linewidth=0.7)
    ax.set_ylabel("Paired comparisons")
    style_axis(ax)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylim(0, max(values) * 1.15)
    return fig


def plot_aggregate_cost_time_outcomes(pairs: pd.DataFrame) -> plt.Figure:
    completed = len(pairs)
    dqn_cost = int(pairs["dqn_cost_win"].sum())
    alns_cost = int(pairs["alns_cost_win"].sum())
    ties = int(pairs["tie"].sum())
    dqn_fast = int(pairs["dqn_faster"].sum())
    alns_fast = completed - dqn_fast
    dominant = int(pairs["dominant_dqn"].sum())

    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    labels = ["DQN lower cost", "ALNS lower cost", "Ties", "DQN faster", "ALNS faster", "Dominant DQN"]
    values = [dqn_cost, alns_cost, ties, dqn_fast, alns_fast, dominant]
    colors = [
        AGGREGATE_BLUES["dqn_cost"],
        AGGREGATE_BLUES["alns_cost"],
        AGGREGATE_BLUES["tie"],
        AGGREGATE_BLUES["dqn_fast"],
        AGGREGATE_BLUES["alns_fast"],
        AGGREGATE_BLUES["dominant"],
    ]
    bars = ax.barh(labels, values, color=colors, edgecolor=AGGREGATE_BLUES["edge"], linewidth=0.7)
    ax.set_xlabel("Completed pairs")
    style_axis(ax, "x")
    for bar, value in zip(bars, values):
        ax.text(
            value + max(values) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value} ({pct(value, completed):.1f}%)",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, max(values) * 1.22)
    return fig


def plot_family_outcomes(fam: pd.DataFrame) -> plt.Figure:
    x = range(len(fam))
    width = 0.26
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.bar(
        [i - width for i in x],
        fam["dqn_cost_win_pct"],
        width,
        label="DQN lower cost",
        color="#b5d2ec",
        edgecolor=AGGREGATE_BLUES["edge"],
        linewidth=0.55,
    )
    ax.bar(
        x,
        fam["dqn_faster_pct"],
        width,
        label="DQN faster",
        color="#7fb3e5",
        edgecolor=AGGREGATE_BLUES["edge"],
        linewidth=0.55,
    )
    ax.bar(
        [i + width for i in x],
        fam["dominant_pct"],
        width,
        label="Dominant DQN",
        color="#d8e8f6",
        edgecolor=AGGREGATE_BLUES["edge"],
        linewidth=0.55,
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(fam["family"], rotation=25, ha="right")
    ax.set_ylabel("Share of completed pairs (%)")
    ax.legend(frameon=False, ncols=3, loc="upper left")
    ax.set_ylim(0, 105)
    style_axis(ax)
    return fig


def plot_quality_time_map(fam: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    scatter = ax.scatter(
        fam["median_runtime_ratio"],
        fam["dqn_cost_win_pct"],
        s=70 + fam["completed"] * 1.5,
        c=fam["dominant_pct"],
        cmap="viridis",
        alpha=0.88,
        edgecolor="#222222",
        linewidth=0.7,
    )
    for _, row in fam.iterrows():
        ax.annotate(
            row["family"],
            (row["median_runtime_ratio"], row["dqn_cost_win_pct"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=9,
        )
    ax.axvline(1.0, color="#555555", linestyle="--", linewidth=1.0)
    ax.axhline(50.0, color="#555555", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Median runtime ratio, rho_t")
    ax.set_ylabel("DQN lower-cost pairs (%)")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Dominant DQN pairs (%)")
    style_axis(ax)
    return fig


def plot_bks_gap_by_family(bks: pd.DataFrame) -> plt.Figure:
    df = bks.copy()
    df = df[(df["scenario_status"] == "ok") & df["bks_cost"].notna()].copy()
    df["gap_pct"] = pd.to_numeric(df["gap_pct"], errors="coerce")
    df = df.dropna(subset=["gap_pct"])
    summary = (
        df.groupby(["family", "scenario"], observed=True)["gap_pct"]
        .median()
        .reset_index()
        .pivot(index="family", columns="scenario", values="gap_pct")
    )
    summary = summary.reindex([f for f in FAMILY_ORDER if f in summary.index])

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    x = range(len(summary))
    width = 0.36
    alns_values = summary.get("alns_only", pd.Series(index=summary.index, dtype=float))
    dqn_values = summary.get("alns_dqn", pd.Series(index=summary.index, dtype=float))
    ax.bar(
        [i - width / 2 for i in x],
        alns_values,
        width,
        label="ALNS",
        color="#b5d2ec",
        edgecolor=AGGREGATE_BLUES["edge"],
        linewidth=0.55,
    )
    ax.bar(
        [i + width / 2 for i in x],
        dqn_values,
        width,
        label="ALNS+DQN",
        color="#7fb3e5",
        edgecolor=AGGREGATE_BLUES["edge"],
        linewidth=0.55,
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary.index, rotation=25, ha="right")
    ax.set_ylabel("Median gap to BKS (%)")
    ax.legend(frameon=False)
    style_axis(ax)
    return fig


def plot_top_dqn_gains(pairs: pd.DataFrame, top_n: int = 12) -> plt.Figure:
    inst = (
        pairs.groupby(["family", "instance_name"], observed=True)
        .agg(
            mean_delta=("delta", "mean"),
            median_runtime_ratio=("runtime_ratio", "median"),
            completed=("row_id", "count"),
            dominant=("dominant_dqn", "sum"),
        )
        .reset_index()
        .sort_values("mean_delta")
        .head(top_n)
        .sort_values("mean_delta", ascending=True)
    )
    labels = [f"{r.family}: {r.instance_name}" for r in inst.itertuples()]
    y = range(len(inst))
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    bars = ax.barh(y, inst["mean_delta"], color=COLORS["dominant"], edgecolor="#333333", linewidth=0.6)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean Delta cost (DQN - ALNS)")
    ax.axvline(0, color="#333333", linewidth=1.0)
    style_axis(ax, "x")
    for bar, ratio, dom, completed in zip(
        bars, inst["median_runtime_ratio"], inst["dominant"], inst["completed"]
    ):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f"  rho={ratio:.2f}, dom={int(dom)}/{int(completed)}",
            va="center",
            ha="left",
            fontsize=8.5,
        )
    return fig


def plot_heldout_vs_full(full_pairs: pd.DataFrame, test_results: pd.DataFrame, test_matrix: pd.DataFrame) -> plt.Figure:
    test_pairs = completed_pairs(test_results)
    rows = []
    for label, pairs, matrix in [
        ("Held-out test", test_pairs, test_matrix),
        ("All selected", full_pairs, None),
    ]:
        completed = len(pairs)
        planned = len(matrix) if matrix is not None else 762
        timeout = int((matrix["status"] == "timeout").sum()) if matrix is not None else 96
        rows.append(
            {
                "stage": label,
                "DQN lower cost": pct(pairs["dqn_cost_win"].sum(), completed),
                "DQN faster": pct(pairs["dqn_faster"].sum(), completed),
                "Dominant DQN": pct(pairs["dominant_dqn"].sum(), completed),
                "Timeout": pct(timeout, planned),
            }
        )
    df = pd.DataFrame(rows).set_index("stage")

    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    df.plot(
        kind="bar",
        ax=ax,
        color=[
            AGGREGATE_BLUES["dqn_cost"],
            AGGREGATE_BLUES["dqn_fast"],
            AGGREGATE_BLUES["dominant"],
            AGGREGATE_BLUES["timeout"],
        ],
        edgecolor=AGGREGATE_BLUES["edge"],
        linewidth=0.55,
    )
    ax.set_ylabel("Share (%)")
    ax.set_xticklabels(df.index, rotation=0)
    ax.legend(frameon=False, ncols=2)
    style_axis(ax)
    return fig


def plot_search_dynamics(pairs: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.1))

    ax = axes[0]
    med_times = [
        pairs["time_best_found_sec_alns"].median(),
        pairs["time_best_found_sec_dqn"].median(),
    ]
    bars = ax.bar(
        ["ALNS", "ALNS+DQN"],
        med_times,
        color=[COLORS["alns"], COLORS["dqn"]],
        edgecolor="#333333",
        linewidth=0.7,
    )
    ax.set_ylabel("Median time-to-best (s)")
    style_axis(ax)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax = axes[1]
    labels = ["Improving", "Worsening", "Rejected"]
    values = [
        100 * pairs["accept_rate_better_diff"].mean(),
        100 * pairs["accept_rate_worse_diff"].mean(),
        100 * pairs["reject_rate_diff"].mean(),
    ]
    colors = [COLORS["dominant"] if v >= 0 else COLORS["timeout"] for v in values]
    bars = ax.bar(labels, values, color=colors, edgecolor="#333333", linewidth=0.7)
    ax.axhline(0, color="#333333", linewidth=1.0)
    ax.set_ylabel("ALNS+DQN - ALNS (percentage points)")
    style_axis(ax)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:+.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=9,
        )
    return fig


def family_color_map() -> dict[str, str]:
    palette = plt.get_cmap("tab10")
    return {family: palette(i % 10) for i, family in enumerate(FAMILY_ORDER)}


def plot_instance_delta_distribution(pairs: pd.DataFrame) -> plt.Figure:
    inst = (
        pairs.groupby(["family", "instance_name"], observed=True)
        .agg(mean_delta=("delta", "mean"), completed=("row_id", "count"))
        .reset_index()
        .sort_values("mean_delta")
        .reset_index(drop=True)
    )
    inst["rank"] = inst.index + 1
    colors = family_color_map()

    fig, ax = plt.subplots(figsize=(13.4, 5.8))
    for family in FAMILY_ORDER:
        family_rows = inst[inst["family"].astype(str) == family]
        if family_rows.empty:
            continue
        ax.scatter(
            family_rows["rank"],
            family_rows["mean_delta"],
            s=24,
            color=colors[family],
            label=family,
            alpha=0.88,
            edgecolor="white",
            linewidth=0.35,
        )

    ax.axhline(0, color="#333333", linewidth=1.0)
    ax.set_yscale("symlog", linthresh=50)
    ax.set_xlabel("Benchmark instances ordered by mean Delta")
    ax.set_ylabel("Mean Delta cost (DQN - ALNS)")
    ax.legend(frameon=False, ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.subplots_adjust(bottom=0.26)
    style_axis(ax)

    extreme_rows = pd.concat([inst.head(3), inst.tail(3)])
    label_offsets = [(-6, -22), (14, -8), (22, 8), (-86, -14), (-82, 2), (-76, 18)]
    for (_, row), (dx, dy) in zip(extreme_rows.iterrows(), label_offsets):
        va = "bottom" if dy >= 0 else "top"
        ax.annotate(
            str(row["instance_name"]).replace(".vrp", ""),
            (row["rank"], row["mean_delta"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            va=va,
            arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.7},
        )
    return fig


def plot_validation_checkpoint_evolution(validation_csv: Path) -> plt.Figure:
    validation = read_csv(validation_csv)
    for col in [
        "global_episode",
        "score",
        "best_score_so_far",
        "mean_rel_improvement",
        "mean_runtime_sec",
        "n_eval",
    ]:
        validation[col] = pd.to_numeric(validation[col], errors="coerce")
    validation = validation.dropna(subset=["global_episode", "score"]).copy()
    validation = validation.sort_values("global_episode").reset_index(drop=True)
    validation["checkpoint_idx"] = np.arange(len(validation))
    best_idx = validation["score"].idxmax()
    best_row = validation.loc[best_idx]

    fig, ax = plt.subplots(figsize=(11.2, 5.2))

    broad = validation[validation["n_eval"] > 5]
    capped = validation[validation["n_eval"] <= 5]
    if not capped.empty:
        first_capped_idx = float(capped["checkpoint_idx"].min()) - 0.5
        ax.axvspan(
            first_capped_idx,
            validation["checkpoint_idx"].max() + 0.5,
            color="#f0f0f0",
            alpha=0.85,
            zorder=0,
        )
        ax.text(
            (first_capped_idx + validation["checkpoint_idx"].max() + 0.5) / 2,
            validation["score"].max() + 0.004,
            "Capped validation subset",
            color="#6b6b6b",
            fontsize=9,
            ha="center",
            va="bottom",
        )

    ax.plot(
        validation["checkpoint_idx"],
        validation["score"],
        color="#bdbdbd",
        marker=None,
        linewidth=1.2,
        label="Validation score",
        zorder=1,
    )
    if not broad.empty:
        ax.scatter(
            broad["checkpoint_idx"],
            broad["score"],
            color="#4c78a8",
            edgecolor="white",
            linewidth=0.5,
            s=42,
            label="Full validation checkpoint",
            zorder=3,
        )
    if not capped.empty:
        ax.plot(
            capped["checkpoint_idx"],
            capped["score"],
            color="#1b9e77",
            marker="s",
            markersize=6.0,
            linewidth=2.2,
            label="Capped validation checkpoint",
            zorder=4,
        )
        for _, row in capped.iterrows():
            ax.annotate(
                f"{int(row['global_episode'])}",
                (row["checkpoint_idx"], row["score"]),
                xytext=(0, 8),
                textcoords="offset points",
                fontsize=8,
                ha="center",
                color="#1b9e77",
            )

    ax.scatter(
        [best_row["checkpoint_idx"]],
        [best_row["score"]],
        color="#d95f02",
        marker="*",
        s=210,
        edgecolor="white",
        linewidth=0.8,
        zorder=6,
        label="Selected checkpoint",
    )
    ax.annotate(
        f"selected checkpoint: episode {int(best_row['global_episode'])}\nscore={best_row['score']:.4f}",
        (best_row["checkpoint_idx"], best_row["score"]),
        xytext=(40, -42),
        textcoords="offset points",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#d95f02", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "linewidth": 0.9},
        zorder=7,
    )

    ax.set_xlabel("Validation checkpoint")
    ax.set_ylabel("Validation score (higher is better)")
    ymin = validation["score"].min() - 0.006
    ymax = validation["score"].max() + 0.008
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(-0.6, validation["checkpoint_idx"].max() + 0.6)
    ax.set_xticks(validation["checkpoint_idx"])
    ax.set_xticklabels([str(int(v)) for v in validation["global_episode"]], rotation=0)
    ax.legend(
        frameon=False,
        loc="upper left",
        ncols=2,
        fontsize=8.8,
        columnspacing=1.0,
        handlelength=2.2,
    )
    style_axis(ax, "both")
    return fig


def plot_dominant_dqn_by_family(pairs: pd.DataFrame) -> plt.Figure:
    fam = family_summary(pairs)
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    bars = ax.barh(
        fam["family"].astype(str),
        fam["dominant"],
        color=AGGREGATE_BLUES["completed"],
        edgecolor=AGGREGATE_BLUES["edge"],
        linewidth=0.6,
    )
    ax.set_xlabel("Dominant DQN pairs")
    ax.set_ylabel("Family")
    style_axis(ax, "x")
    max_value = max(fam["dominant"].max(), 1)
    for bar, dominant, completed in zip(bars, fam["dominant"], fam["completed"]):
        ax.text(
            dominant + max_value * 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{int(dominant)} ({pct(dominant, completed):.1f}%)",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, max_value * 1.28)
    return fig


def plot_runtime_ratio_distribution(pairs: pd.DataFrame) -> plt.Figure:
    ratios = pairs["runtime_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
    log_ratios = np.log10(ratios[ratios > 0])

    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    ax.hist(
        log_ratios,
        bins=34,
        color=AGGREGATE_BLUES["completed"],
        alpha=0.88,
        edgecolor=AGGREGATE_BLUES["edge"],
        linewidth=0.45,
    )
    ax.axvline(0, color="#6f879e", linestyle="--", linewidth=1.2, label="Runtime parity")
    median_ratio = ratios.median()
    ax.axvline(
        np.log10(median_ratio),
        color="#3f6f9f",
        linestyle="-",
        linewidth=1.4,
        label=f"Median rho={median_ratio:.2f}",
    )
    tick_values = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10]
    ax.set_xticks(np.log10(tick_values))
    ax.set_xticklabels([str(v) for v in tick_values])
    ax.set_xlabel("Runtime ratio, rho_t = time_DQN / time_ALNS")
    ax.set_ylabel("Completed pairs")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
    fig.subplots_adjust(bottom=0.25)
    style_axis(ax)
    return fig


def plot_cost_time_quadrants(pairs: pd.DataFrame) -> plt.Figure:
    df = pairs.copy()
    df["category"] = np.select(
        [
            df["dominant_dqn"],
            df["tie"],
            df["dqn_cost_win"] & ~df["dqn_faster"],
            df["alns_cost_win"] & df["dqn_faster"],
            df["alns_cost_win"] & ~df["dqn_faster"],
        ],
        [
            "DQN better cost and faster",
            "Tie in cost",
            "DQN better cost only",
            "DQN faster only",
            "ALNS lower cost and faster",
        ],
        default="Other",
    )
    category_colors = {
        "DQN better cost and faster": COLORS["dominant"],
        "DQN better cost only": COLORS["dqn"],
        "DQN faster only": COLORS["alns"],
        "Tie in cost": COLORS["tie"],
        "ALNS lower cost and faster": "#6f6f6f",
        "Other": "#c7c7c7",
    }
    order = [
        "DQN better cost and faster",
        "DQN better cost only",
        "DQN faster only",
        "Tie in cost",
        "ALNS lower cost and faster",
        "Other",
    ]

    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    for category in order:
        rows = df[df["category"] == category]
        if rows.empty:
            continue
        ax.scatter(
            rows["runtime_ratio"],
            rows["delta"],
            s=22,
            alpha=0.72,
            color=category_colors[category],
            label=f"{category} ({len(rows)})",
            edgecolor="white",
            linewidth=0.25,
        )
    ax.axvline(1, color="#333333", linestyle="--", linewidth=1.0)
    ax.axhline(0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=50)
    ax.set_xlabel("Runtime ratio, rho_t")
    ax.set_ylabel("Delta cost (DQN - ALNS)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
    fig.subplots_adjust(bottom=0.27)
    style_axis(ax)
    return fig


def plot_bks_gap_distribution(bks: pd.DataFrame) -> plt.Figure:
    df = bks.copy()
    df = df[(df["scenario_status"] == "ok") & df["bks_cost"].notna()].copy()
    df["gap_pct"] = pd.to_numeric(df["gap_pct"], errors="coerce")
    df = df.dropna(subset=["gap_pct"])
    alns = df[df["scenario"] == "alns_only"]["gap_pct"].to_numpy()
    dqn = df[df["scenario"] == "alns_dqn"]["gap_pct"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.8, 5.5))
    box = ax.boxplot(
        [alns, dqn],
        tick_labels=["ALNS", "ALNS+DQN"],
        patch_artist=True,
        showfliers=False,
        widths=0.5,
        medianprops={"color": "#222222", "linewidth": 1.4},
        whiskerprops={"color": "#333333"},
        capprops={"color": "#333333"},
    )
    for patch, color in zip(box["boxes"], [COLORS["alns"], COLORS["dqn"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.82)
        patch.set_edgecolor("#333333")
    ax.set_ylabel("Gap to BKS (%)")
    ax.set_ylim(bottom=0)
    style_axis(ax)
    return fig


def plot_timeout_by_family(matrix: pd.DataFrame) -> plt.Figure:
    rows = []
    for family in FAMILY_ORDER:
        group = matrix[matrix["family"] == family]
        if group.empty:
            continue
        timeout = int((group["status"] == "timeout").sum())
        rows.append(
            {
                "family": family,
                "planned": len(group),
                "timeout": timeout,
                "timeout_pct": pct(timeout, len(group)),
            }
        )
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    bars = ax.bar(
        df["family"],
        df["timeout"],
        color=COLORS["timeout"],
        edgecolor="#333333",
        linewidth=0.6,
    )
    ax.set_ylabel("Timeout pairs")
    ax.set_xlabel("Family")
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["family"], rotation=25, ha="right")
    style_axis(ax)
    max_value = max(df["timeout"].max(), 1)
    for bar, timeout_pct in zip(bars, df["timeout_pct"]):
        if bar.get_height() > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(bar.get_height())}\n({timeout_pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_ylim(0, max_value * 1.25)
    return fig


def plot_split_composition(experiment_dir: Path) -> plt.Figure:
    split_dir = experiment_dir / "split"
    train = read_csv(split_dir / "train_instances.csv")
    test = read_csv(split_dir / "test_instances.csv")
    train_counts = train.groupby("family").size()
    test_counts = test.groupby("family").size()
    df = pd.DataFrame(
        {
            "Training pool": train_counts,
            "Held-out test": test_counts,
        }
    ).fillna(0)
    df = df.reindex([f for f in FAMILY_ORDER if f in df.index]).astype(int)

    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    df.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=[AGGREGATE_BLUES["planned"], AGGREGATE_BLUES["completed"]],
        edgecolor=AGGREGATE_BLUES["edge"],
        linewidth=0.5,
    )
    ax.set_ylabel("Instances")
    ax.set_xlabel("Family")
    ax.set_xticklabels(df.index, rotation=25, ha="right")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
    fig.subplots_adjust(bottom=0.26)
    style_axis(ax)
    return fig


def main() -> None:
    args = parse_args()
    formats = parse_formats(args.formats)
    benchmark_dir = args.experiment_dir / "benchmark_all_instances"
    test_dir = args.experiment_dir / "benchmark_test"

    matrix = read_csv(benchmark_dir / "benchmark_matrix.csv")
    results = read_csv(benchmark_dir / "benchmark_all_results.csv")
    bks = read_csv(benchmark_dir / "benchmark_all_results_with_bks.csv")
    test_matrix = read_csv(test_dir / "benchmark_matrix.csv")
    test_results = read_csv(test_dir / "benchmark_all_results.csv")
    validation_csv = args.experiment_dir / "results_train" / "log_treino_final_80_20_validation.csv"

    pairs = completed_pairs(results)
    fam = family_summary(pairs)

    figures = {
        "resultado_final_01_aggregate_profile": plot_aggregate_profile(pairs, matrix),
        "resultado_final_01_1_aggregate_profile_coverage": plot_aggregate_coverage(matrix),
        "resultado_final_01_2_aggregate_profile_cost_time": plot_aggregate_cost_time_outcomes(pairs),
        "resultado_final_02_family_outcomes": plot_family_outcomes(fam),
        "resultado_final_03_quality_time_map": plot_quality_time_map(fam),
        "resultado_final_04_bks_gap_by_family": plot_bks_gap_by_family(bks),
        "resultado_final_05_top_dqn_instance_gains": plot_top_dqn_gains(pairs),
        "resultado_final_06_heldout_vs_full": plot_heldout_vs_full(pairs, test_results, test_matrix),
        "resultado_final_07_search_dynamics": plot_search_dynamics(pairs),
        "resultado_final_08_instance_delta_distribution": plot_instance_delta_distribution(pairs),
        "resultado_final_09_validation_checkpoint_evolution": plot_validation_checkpoint_evolution(
            validation_csv
        ),
        "resultado_final_10_dominant_dqn_by_family": plot_dominant_dqn_by_family(pairs),
        "resultado_final_11_runtime_ratio_distribution": plot_runtime_ratio_distribution(pairs),
        "resultado_final_12_cost_time_quadrants": plot_cost_time_quadrants(pairs),
        "resultado_final_13_bks_gap_distribution": plot_bks_gap_distribution(bks),
        "resultado_final_14_timeout_by_family": plot_timeout_by_family(matrix),
        "resultado_final_15_split_composition": plot_split_composition(args.experiment_dir),
    }

    saved: list[Path] = []
    for name, fig in figures.items():
        saved.extend(save_figure(fig, args.output_dir / name, args.dpi, formats))

    print(f"Saved {len(saved)} files in {args.output_dir}")
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
