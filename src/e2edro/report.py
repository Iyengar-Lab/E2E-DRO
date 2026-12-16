"""Figures and tables of an experiment, in the layout of the paper (Section 3, Appendix 6).

write_report(result, out_dir) writes:

    summary.csv                 Table 4: annualized return and volatility, Sharpe ratio, IHHI
                                (plus max drawdown and turnover)
    cv_losses.csv               Table A1: validation loss averaged over folds, per learning rate and
                                number of epochs, one column per system
    hyperparameters.csv         selected learning rate and epochs per system, with their CV loss
    learned_parameters.csv      initial and trained gamma and delta per system and retraining
    timing.csv                  runtime per system: wall time of the run, of cross-validation and
                                of the rolling test, summed worker time per stage, fallback rate
    profile.csv                 all stage timings, one row per system and stage
    wealth.{pdf,png}            Figure 2: wealth evolution
    cumulative_sharpe.{pdf,png} Figure 3: cumulative Sharpe ratio at each year-end (annualized)
    learned_parameters.{pdf,png} initial and trained gamma and delta per retraining
    time_breakdown.{pdf,png}    where each system's computation time went

The Sharpe ratio follows the paper's tables (CAGR over annualized volatility; see e2edro.metrics),
so the last bar of Figure 3 equals the Sharpe ratio of Table 4. Figures are drawn on matplotlib's
object-oriented API (no pyplot state), so this module can run in scripts, tests and notebooks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from e2edro import profiling
from e2edro.metrics import sharpe_ratio
from e2edro.runner import ExperimentResult

# Categorical slots in fixed order (validated for adjacent series in lines and bars), chart ink.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SURFACE = "#ffffff"

# Leaf stages of the layer, grouped for the time breakdown (see e2edro.profiling).
BREAKDOWN = {
    "Optimization solve": ("layer.solve", "layer.cvxpylayers"),
    "Implicit differentiation": ("layer.implicit",),
    "Fallback (cvxpylayers)": ("layer.fallback",),
    "Backward pass": ("backward",),
}


# ---------------------------------------------------------------------------------- tables
def cumulative_sharpe(returns: pd.Series, periods_per_year: int = 52) -> pd.Series:
    """Sharpe ratio of the returns from the start of the test through each year's last week."""
    years = pd.DatetimeIndex(returns.index).year
    values = {
        year: sharpe_ratio(returns[years <= year], periods_per_year) for year in sorted(set(years))
    }
    return pd.Series(values, name=returns.name)


def cv_losses(result: ExperimentResult) -> pd.DataFrame:
    """Validation loss averaged over folds: rows (lr, epochs), one column per tuned system."""
    columns = {
        name: r.cv.summary.set_index(["lr", "epochs"])["val_loss"]
        for name, r in result.systems.items()
        if r.cv is not None
    }
    return pd.DataFrame(columns).sort_index(level=["epochs", "lr"]) if columns else pd.DataFrame()


def hyperparameters(result: ExperimentResult) -> pd.DataFrame:
    """Selected learning rate and epochs per system (fixed or chosen by cross-validation)."""
    rows = {}
    for name, r in result.systems.items():
        loss = np.nan
        if r.cv is not None:
            summary = r.cv.summary.set_index(["lr", "epochs"])["val_loss"]
            loss = float(summary.get((r.lr, r.epochs), np.nan))
        lr = r.lr if r.epochs else np.nan  # untrained systems have no learning rate
        rows[name] = {"lr": lr, "epochs": r.epochs, "cv_loss": loss, "tuned": r.cv is not None}
    return pd.DataFrame(rows).T


def learned_parameters(result: ExperimentResult) -> pd.DataFrame:
    """Initial and trained gamma and delta per system and retraining (one row per retraining)."""
    frames = []
    for name, r in result.systems.items():
        rolls = r.backtest.rolls
        if rolls.empty:
            continue
        keep = [c for c in ("start", "gamma_init", "gamma", "delta_init", "delta") if c in rolls]
        frame = rolls[keep].copy()
        frame.insert(0, "retraining", range(1, len(frame) + 1))
        frame.insert(0, "system", name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _stage_total(profile: profiling.StageTimer, leaf: str) -> float:
    """Total time of every stage whose last path component is leaf."""
    return sum(
        s for path, s in profile.seconds.items() if path.rpartition(profiling.SEP)[2] == leaf
    )


def _worker_time(profile: profiling.StageTimer) -> float:
    """Time summed over the work units of a run: CV folds and test windows (or the whole
    rolling stage for systems without windows, such as equal weights)."""
    units = profile.seconds.get("cv/fold", 0.0) + profile.seconds.get("rolling/window", 0.0)
    return units if units > 0 else profile.seconds.get("rolling", 0.0)


def timing(result: ExperimentResult) -> pd.DataFrame:
    """Runtime per system: wall times, summed worker time per stage group and fallback rate.

    Columns (seconds unless noted): wall (whole run), cv_wall, rolling_wall, worker (summed over
    CV folds and test windows; worker / wall is the effective parallelism), one column per group
    of BREAKDOWN, implicit_samples and fallback_samples (counts), fallback_rate, solves (conic
    solves) and inaccurate_rate (share of solves Clarabel ended at reduced accuracy),
    native_samples and native_fallback_rate (native forward solves, and the share sent to
    Clarabel).
    """
    rows = {}
    for name, r in result.systems.items():
        p = r.profile
        row: dict[str, float | int | None] = {
            "n_jobs": r.n_jobs,
            "wall": r.runtime_s,
            "cv_wall": p.seconds.get("cv", 0.0),
            "rolling_wall": p.seconds.get("rolling", 0.0),
            "worker": _worker_time(p),
        }
        for group, leaves in BREAKDOWN.items():
            row[group] = sum(_stage_total(p, leaf) for leaf in leaves)
        implicit = sum(n for k, n in p.counters.items() if k.endswith("layer.implicit_samples"))
        fallback = sum(n for k, n in p.counters.items() if k.endswith("layer.fallback_samples"))
        solves = sum(n for k, n in p.counters.items() if k.endswith("layer.solves"))
        inaccurate = sum(n for k, n in p.counters.items() if k.endswith("layer.inaccurate_solves"))
        row["implicit_samples"] = implicit
        row["fallback_samples"] = fallback
        row["fallback_rate"] = fallback / implicit if implicit else np.nan
        row["solves"] = solves
        row["inaccurate_rate"] = inaccurate / solves if solves else np.nan
        native = sum(n for k, n in p.counters.items() if k.endswith("layer.native_samples"))
        native_fallback = sum(
            n for k, n in p.counters.items() if k.endswith("layer.native_fallbacks")
        )
        row["native_samples"] = native
        row["native_fallback_rate"] = native_fallback / native if native else np.nan
        rows[name] = row
    table = pd.DataFrame(rows).T
    counts = ("implicit_samples", "fallback_samples", "solves", "native_samples")
    return table.astype(dict.fromkeys(counts, int))


def profile_table(result: ExperimentResult) -> pd.DataFrame:
    """All stage timings in long format (system, stage, seconds, calls, ...)."""
    frames = [r.profile.to_frame().assign(system=name) for name, r in result.systems.items()]
    frames.append(result.profile.to_frame().assign(system="(experiment)"))
    frame = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    return frame[["system", *[c for c in frame.columns if c != "system"]]]


# --------------------------------------------------------------------------------- figures
def _style(ax: Axes, ylabel: str) -> None:
    """Recessive grid and axes, secondary ink for ticks and labels."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=10)


def _legend(fig: Figure, ax: Axes, ncol: int) -> None:
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=ncol,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
        handlelength=1.4,
    )


def _colors(names: list[str]) -> dict[str, str]:
    return {n: SERIES_COLORS[i % len(SERIES_COLORS)] for i, n in enumerate(names)}


def wealth_figure(result: ExperimentResult, initial: float = 100.0) -> Figure:
    """Figure 2: wealth of each system from initial, one week before the first decision."""
    names = list(result.systems)
    colors = _colors(names)
    fig = Figure(figsize=(7.0, 4.2), facecolor=SURFACE)
    ax = fig.add_subplot()
    for name, r in result.systems.items():
        wealth = r.backtest.wealth(initial)
        start = pd.Series([initial], index=[wealth.index[0] - pd.Timedelta(days=7)])
        path = pd.concat([start, wealth])
        ax.plot(path.index, path.to_numpy(), color=colors[name], linewidth=1.5, label=name)
    _style(ax, "Total wealth")
    ax.set_title("Wealth evolution", loc="left", color=INK, fontsize=11)
    _legend(fig, ax, ncol=len(names))
    fig.tight_layout()
    return fig


def cumulative_sharpe_figure(result: ExperimentResult) -> Figure:
    """Figure 3: cumulative Sharpe ratio at each year-end, grouped by year."""
    names = list(result.systems)
    colors = _colors(names)
    table = pd.DataFrame(
        {n: cumulative_sharpe(r.backtest.returns) for n, r in result.systems.items()}
    )
    fig = Figure(figsize=(7.0, 4.2), facecolor=SURFACE)
    ax = fig.add_subplot()
    x = np.arange(len(table))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        ax.bar(
            x - 0.4 + (i + 0.5) * width,
            table[name].to_numpy(),
            width,
            color=colors[name],
            edgecolor=SURFACE,
            linewidth=1.0,  # surface gap between adjacent bars
            label=name,
        )
    ax.axhline(0.0, color=AXIS, linewidth=0.8)
    ax.set_xticks(x, [str(y) for y in table.index])
    _style(ax, "Cumulative Sharpe ratio")
    ax.set_title(
        "Cumulative Sharpe ratio at year-end (annualized)", loc="left", color=INK, fontsize=11
    )
    _legend(fig, ax, ncol=len(names))
    fig.tight_layout()
    return fig


def learned_parameters_figure(result: ExperimentResult) -> Figure | None:
    """Initial and trained gamma (left) and delta (right) per retraining, for learning systems."""
    params = learned_parameters(result)
    if params.empty:
        return None
    names = list(result.systems)
    colors = _colors(names)
    panels = [("gamma", "Risk appetite γ"), ("delta", "Ambiguity size δ")]
    panels = [(c, t) for c, t in panels if c in params and params[c].notna().any()]
    n_retrain = int(params.groupby("system").size().max())
    labels = ["Initial"] + [f"Retrain {k}" for k in range(1, n_retrain + 1)]
    fig = Figure(figsize=(3.6 * len(panels) + 0.4, 3.8), facecolor=SURFACE)
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    for ax, (column, title) in zip(axes, panels, strict=True):
        for name, frame in params.groupby("system", sort=False):
            values = frame[column].to_numpy(dtype=float)
            initial = frame[f"{column}_init"].to_numpy(dtype=float)
            if np.isnan(values).all() or np.allclose(values, initial, equal_nan=True):
                continue  # parameter not used or not learned
            series = np.concatenate([[initial[0]], values])
            ax.plot(
                range(len(series)), series, color=colors[str(name)], linewidth=1.5,
                marker="o", markersize=5, label=str(name),
            )  # fmt: skip
        ax.set_xticks(range(len(labels)), labels, rotation=30)
        _style(ax, "")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    return fig


def time_breakdown_figure(result: ExperimentResult) -> Figure:
    """Summed worker time per system, split into the stage groups of BREAKDOWN and the rest."""
    table = timing(result)
    table = table[table["worker"].astype(float) > 0]
    groups = [*BREAKDOWN, "Other (predictor, loss, optimizer, setup)"]
    fig = Figure(figsize=(7.0, 0.6 * max(len(table), 2) + 1.6), facecolor=SURFACE)
    ax = fig.add_subplot()
    y = np.arange(len(table))
    left = np.zeros(len(table))
    for i, group in enumerate(groups):
        if group in table:
            values = table[group].to_numpy(dtype=float)
        else:
            values = table["worker"].to_numpy(dtype=float) - table[list(BREAKDOWN)].to_numpy(
                dtype=float
            ).sum(axis=1)
            values = np.maximum(values, 0.0)
        ax.barh(
            y, values, left=left, color=SERIES_COLORS[i], edgecolor=SURFACE, linewidth=1.0,
            height=0.6, label=group,
        )  # fmt: skip
        left += values
    for yi, total, wall in zip(y, left, table["wall"].to_numpy(dtype=float), strict=True):
        ax.text(
            total,
            float(yi),
            f"  {total:,.1f} s (wall {wall:,.1f} s)",
            va="center",
            color=INK,
            fontsize=8,
        )
    ax.set_yticks(y, list(table.index))
    ax.invert_yaxis()
    _style(ax, "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel("Computation time summed over workers (s)", color=INK_SECONDARY, fontsize=10)
    ax.set_xlim(0, left.max() * 1.35 if left.max() > 0 else 1)
    ax.set_title("Where the time goes", loc="left", color=INK, fontsize=11)
    _legend(fig, ax, ncol=3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------- writer
def _save(fig: Figure, path: Path) -> list[Path]:
    out = [path.with_suffix(".pdf"), path.with_suffix(".png")]
    fig.savefig(out[0], bbox_inches="tight")
    fig.savefig(out[1], bbox_inches="tight", dpi=150)
    return out


def write_report(result: ExperimentResult, out_dir: Path | str) -> list[Path]:
    """Write the experiment's tables (CSV) and figures (PDF and PNG) to out_dir.

    Args:
        result: Experiment result (fresh or loaded from the cache).
        out_dir: Output folder (created if needed).

    Returns:
        Paths of the files written.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    tables = {
        "summary": result.summary,
        "cv_losses": cv_losses(result),
        "hyperparameters": hyperparameters(result),
        "learned_parameters": learned_parameters(result),
        "timing": timing(result),
    }
    for name, table in tables.items():
        path = out_dir / f"{name}.csv"
        table.to_csv(path, index=name not in ("learned_parameters",))
        written.append(path)
    path = out_dir / "profile.csv"
    profile_table(result).to_csv(path, index=False)
    written.append(path)

    written += _save(wealth_figure(result), out_dir / "wealth")
    written += _save(cumulative_sharpe_figure(result), out_dir / "cumulative_sharpe")
    fig = learned_parameters_figure(result)
    if fig is not None:
        written += _save(fig, out_dir / "learned_parameters")
    written += _save(time_breakdown_figure(result), out_dir / "time_breakdown")
    return written
