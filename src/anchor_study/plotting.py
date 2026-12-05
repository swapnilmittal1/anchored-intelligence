"""Presentation-ready figures (300 dpi, large fonts, colour-blind-safe palette).

Every figure is drawn only from real data passed in; functions return None and draw nothing
when the required data are absent, so no placeholder chart can be mistaken for a result.
"""

from __future__ import annotations

import logging
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .stats import bootstrap_mean_ci  # noqa: E402

logger = logging.getLogger(__name__)

HUMAN_COLOR = "#4C4C4C"
MODEL_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
DPI = 300
FOOTER = "Data: Röseler et al. (2022) Open Anchoring Quest (OpAQ). AI = (Mdn_high − Mdn_low) / (anchor_high − anchor_low)."


def _style() -> None:
    sns.set_theme(context="talk", style="whitegrid", font_scale=0.9)
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "figure.dpi": 100, "savefig.bbox": "tight",
    })


def _short_model(model_id: str) -> str:
    return model_id.split("/", 1)[-1]


def short_label(item: str, width: int = 38) -> str:
    return textwrap.shorten(str(item), width=width, placeholder="…")


def _save(fig: plt.Figure, path: Path, footer: str = FOOTER) -> Path:
    fig.text(0.01, -0.01, footer, fontsize=9, color="#555555", ha="left", va="top")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Wrote %s", path)
    return path


def plot_human_anchoring(baseline: pd.DataFrame, selected: pd.DataFrame | None, path: Path,
                         median_ci: tuple[float, float, float] | None = None,
                         n_boot: int = 5000, seed: int = 0) -> Path | None:
    if baseline.empty:
        return None
    _style()
    ai = baseline["human_ai"].dropna().to_numpy()
    has_sel = selected is not None and not selected.empty
    fig, axes = plt.subplots(1, 2 if has_sel else 1, figsize=(16 if has_sel else 9, 7),
                             gridspec_kw={"width_ratios": [1, 1.25]} if has_sel else None)
    ax = axes[0] if has_sel else axes
    x_lo, x_hi = -0.5, 1.5
    shown = ai[(ai >= x_lo) & (ai <= x_hi)]
    outside = ai[(ai < x_lo) | (ai > x_hi)]
    ax.hist(shown, bins=np.linspace(x_lo, x_hi, 41), color="#8DA0CB", edgecolor="white")
    med, lo, hi = median_ci or bootstrap_mean_ci(ai, n_boot, rng=np.random.default_rng(seed), statistic="median")
    ax.axvline(0, color="black", lw=1.2, ls="--")
    ax.axvline(1, color="black", lw=1.0, ls=":")
    ax.axvspan(lo, hi, color="#D55E00", alpha=0.15)
    ax.axvline(med, color="#D55E00", lw=2.5, label=f"Median AI = {med:.2f}\n[95% CI {lo:.2f}, {hi:.2f}]")
    if len(outside):
        ax.text(0.98, 0.70, f"{len(outside)} task(s) outside shown range:\n"
                + ", ".join(f"{v:.1f}" for v in sorted(outside)),
                transform=ax.transAxes, ha="right", va="top", fontsize=10, color="#444",
                bbox={"facecolor": "white", "edgecolor": "#ccc"})
    ax.set_xlim(x_lo, x_hi)
    ax.set_xlabel("Human anchoring index (per study × question)")
    ax.set_ylabel("Number of tasks")
    ax.set_title(f"Humans anchor on {np.mean(ai > 0):.0%} of {len(ai)} eligible tasks",
                 loc="left", fontsize=15)
    ax.legend(loc="upper right", fontsize=11, frameon=True)

    if has_sel:
        ax2 = axes[1]
        s = selected.sort_values("human_ai").reset_index(drop=True)
        y = np.arange(len(s))
        err = np.vstack([s["human_ai"] - s["human_ai_ci_low"], s["human_ai_ci_high"] - s["human_ai"]])
        ax2.errorbar(s["human_ai"], y, xerr=err, fmt="o", color=HUMAN_COLOR, ms=9, capsize=4, lw=2)
        ax2.axvline(0, color="black", lw=1.2, ls="--")
        ax2.axvline(1, color="black", lw=1.0, ls=":")
        ax2.set_yticks(y)
        ax2.set_yticklabels([f"{short_label(i, 50)}\n({r})" for i, r in zip(s["anchoring_item"], s["reference_short"])],
                            fontsize=10)
        ax2.set_xlabel("Human anchoring index (95% participant-bootstrap CI)")
        ax2.set_title(f"Pilot questions selected for LLM comparison (n = {len(s)})", loc="left", fontsize=15)
    fig.tight_layout()
    return _save(fig, path)


def _agent_order(per_q: pd.DataFrame) -> list[str]:
    return sorted(per_q["model_id"].unique())


def _display_limits(values: np.ndarray, lo: float = -1.0, hi: float = 2.0, pad: float = 0.15
                    ) -> tuple[tuple[float, float], tuple[float, float]]:
    """Axis limits covering [0, 1] and the data, capped to [lo, hi]; returns (axis limits, clip bounds)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    dmin = min(0.0, v.min()) if len(v) else 0.0
    dmax = max(1.0, v.max()) if len(v) else 1.0
    return (max(dmin, lo) - pad, min(dmax, hi) + pad), (lo, hi)


def _offscale_note(n: int) -> str:
    return (f"\n{n} value(s) beyond the plotted range are drawn at the edge (▲/▼ or ◀/▶) and labelled with "
            "their true value; no data were altered." if n else "")


def plot_human_vs_llm(per_q: pd.DataFrame, path: Path, n_boot: int = 5000, seed: int = 0) -> Path | None:
    """Grouped bars: median AI across matched questions (equal weight), with question-bootstrap CIs."""
    if per_q.empty or per_q["llm_ai"].notna().sum() == 0:
        return None
    _style()
    rng = np.random.default_rng(seed)
    models = _agent_order(per_q)
    conds = [c for c in ("baseline", "debias") if c in set(per_q["prompt_condition"])]
    base = per_q[per_q["prompt_condition"] == conds[0]].dropna(subset=["llm_ai"])
    human_items = base.drop_duplicates("item_id")
    bars = [("Humans\n(OpAQ)", "baseline", human_items["human_ai"].to_numpy(), HUMAN_COLOR)]
    for i, m in enumerate(models):
        for c in conds:
            vals = per_q[(per_q["model_id"] == m) & (per_q["prompt_condition"] == c)]["llm_ai"].dropna().to_numpy()
            if len(vals):
                bars.append((textwrap.fill(_short_model(m), 18), c, vals, MODEL_COLORS[i % len(MODEL_COLORS)]))

    (ylo, yhi), (clo, chi) = _display_limits(np.concatenate([b[2] for b in bars]))
    fig, ax = plt.subplots(figsize=(max(9, 2.2 * len(bars)), 7))
    x = np.arange(len(bars))
    n_off = 0
    medians: list[float] = []
    for xi, (label, cond, vals, color) in zip(x, bars):
        med, lo, hi = bootstrap_mean_ci(vals, n_boot, rng=rng, statistic="median")
        ax.bar(xi, med, color=color, alpha=0.85 if cond == "baseline" else 0.45,
               hatch=None if cond == "baseline" else "//", edgecolor="white", width=0.7)
        if np.isfinite(lo):
            ax.errorbar(xi, med, yerr=[[med - lo], [hi - med]], color="black", capsize=6, lw=2)
        medians.append(med)
        jitter = np.random.default_rng(1).uniform(-0.15, 0.15, len(vals))
        inside = (vals >= clo) & (vals <= chi)
        ax.scatter(xi + jitter[inside], vals[inside], color="black", s=22, alpha=0.6, zorder=3)
        for sel, edge, marker, va in ((vals > chi, chi, "^", "bottom"), (vals < clo, clo, "v", "top")):
            if sel.any():
                n_off += int(sel.sum())
                ax.scatter([xi] * int(sel.sum()), [edge] * int(sel.sum()), marker=marker, color="black", s=60,
                           zorder=3)
                ax.text(xi + 0.08, edge, ", ".join(f"{v:.1f}" for v in sorted(vals[sel])), fontsize=9,
                        va=va, ha="left")
    ax.set_ylim(ylo, yhi)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([(lab if i == 0 else f"{lab}\n[{c}]") + f"\nMdn = {m:.2f}"
                        for i, ((lab, c, _, _), m) in enumerate(zip(bars, medians))], fontsize=11)
    ax.set_ylabel("Median anchoring index across questions")
    ax.set_title(f"Anchoring index: humans vs. LLMs ({len(human_items)} matched questions)", loc="left",
                 fontsize=16)
    fig.tight_layout()
    return _save(fig, path, FOOTER + "\nBars: median over questions (equal weight); error bars: 95% question-level "
                 "bootstrap CI; dots: individual questions. Exploratory pilot." + _offscale_note(n_off))


def plot_question_comparison(per_q: pd.DataFrame, path: Path, condition: str = "baseline") -> Path | None:
    sub = per_q[per_q["prompt_condition"] == condition]
    if sub.empty or sub["llm_ai"].notna().sum() == 0:
        return None
    _style()
    models = _agent_order(sub)
    items = (sub.drop_duplicates("item_id").sort_values("human_ai")[["item_id", "anchoring_item", "human_ai"]]
             .reset_index(drop=True))
    series = [("Humans (OpAQ)", items["human_ai"].to_numpy(dtype=float), HUMAN_COLOR)]
    for i, m in enumerate(models):
        vals = items["item_id"].map(sub[sub["model_id"] == m].set_index("item_id")["llm_ai"]).to_numpy(dtype=float)
        series.append((_short_model(m), vals, MODEL_COLORS[i % len(MODEL_COLORS)]))
    (xlo, xhi), (clo, chi) = _display_limits(np.concatenate([s[1] for s in series]))
    h = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(13, max(6, 0.9 * len(items) + 2)))
    y = np.arange(len(items))
    n_off = 0
    for k, (label, vals, color) in enumerate(series):
        yy = y - 0.4 + h / 2 + k * h
        drawn = np.clip(vals, clo, chi)
        ax.barh(yy, drawn, height=h, color=color, label=label)
        finite = np.isfinite(vals)
        ax.plot(np.clip(vals[finite], clo, chi), yy[finite], "|", color=color, ms=14, mew=1.5)
        for yi, v in zip(yy, vals):
            if np.isnan(v):
                ax.text(0.02, yi, "no valid AI", va="center", fontsize=9, color="#888")
            elif v > chi or v < clo:
                n_off += 1
                edge = chi if v > chi else clo
                ax.text(edge, yi, f" {v:.1f} ▶" if v > chi else f"◀ {v:.1f} ", va="center",
                        ha="left" if v > chi else "right", fontsize=9, fontweight="bold")
    ax.set_xlim(xlo - (0.25 if n_off else 0), xhi + (0.25 if n_off else 0))
    ax.axvline(0, color="black", lw=1)
    ax.axvline(1, color="black", lw=1, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([short_label(t, 45) for t in items["anchoring_item"]], fontsize=11)
    ax.set_xlabel("Anchoring index")
    ax.set_title(f"Per-question anchoring index ({condition} prompts)", loc="left", fontsize=16)
    ax.legend(loc="lower right", fontsize=11, frameon=True)
    fig.tight_layout()
    return _save(fig, path, FOOTER + _offscale_note(n_off))


def plot_scatter(per_q: pd.DataFrame, path: Path, condition: str = "baseline") -> Path | None:
    sub = per_q[(per_q["prompt_condition"] == condition)].dropna(subset=["llm_ai"])
    if sub.empty:
        return None
    _style()
    from scipy.stats import spearmanr

    fig, ax = plt.subplots(figsize=(9, 8))
    (lo, hi), (clo, chi) = _display_limits(np.concatenate([sub["human_ai"], sub["llm_ai"]]))
    ax.plot([lo, hi], [lo, hi], color="black", ls="--", lw=1.2, label="y = x (human-like)")
    n_off = 0
    off_labels: list[str] = []
    for i, m in enumerate(_agent_order(sub)):
        g = sub[sub["model_id"] == m]
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        label = _short_model(m)
        if len(g) >= 3 and g["llm_ai"].nunique() > 1 and g["human_ai"].nunique() > 1:
            label += f" (Spearman ρ = {spearmanr(g['human_ai'], g['llm_ai']).statistic:.2f}, n = {len(g)})"
        hx, ly = g["human_ai"].to_numpy(dtype=float), g["llm_ai"].to_numpy(dtype=float)
        inside = (hx >= clo) & (hx <= chi) & (ly >= clo) & (ly <= chi)
        ax.scatter(hx[inside], ly[inside], s=110, color=color, edgecolor="white", lw=1.2, label=label, zorder=3)
        for xv, yv in zip(hx[~inside], ly[~inside]):
            n_off += 1
            px, py = np.clip(xv, clo, chi), np.clip(yv, clo, chi)
            marker = "^" if yv > chi else "v" if yv < clo else ">" if xv > chi else "<"
            ax.scatter(px, py, s=130, marker=marker, color=color, edgecolor="black", zorder=3)
            off_labels.append(f"{_short_model(m)}: human {xv:.2f}, LLM {yv:.1f}")
    ax.axhline(0, color="#999", lw=0.8)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Human anchoring index")
    ax.set_ylabel("LLM anchoring index")
    ax.set_title(f"Do LLMs anchor where humans anchor? ({condition})", loc="left", fontsize=16)
    ax.legend(loc="upper left", fontsize=10, frameon=True)
    if off_labels:
        ax.text(0.98, 0.02, "Off-scale points (true values):\n" + "\n".join(off_labels), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8.5, bbox={"facecolor": "white", "edgecolor": "#ccc"})
    fig.tight_layout()
    return _save(fig, path, FOOTER + _offscale_note(n_off))


def plot_debias(per_q: pd.DataFrame, path: Path) -> Path | None:
    if per_q.empty or set(per_q["prompt_condition"]) != {"baseline", "debias"}:
        return None
    _style()
    models = _agent_order(per_q)
    (ylo, yhi), (clo, chi) = _display_limits(per_q["llm_ai"].to_numpy(dtype=float))
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 7), sharey=True, squeeze=False)
    n_off = 0
    for ax, (i, m) in zip(axes[0], enumerate(models)):
        wide = per_q[per_q["model_id"] == m].pivot_table(index="item_id", columns="prompt_condition",
                                                          values="llm_ai").dropna()
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        panel_off: list[str] = []
        for _, r in wide.iterrows():
            ys = np.array([r["baseline"], r["debias"]])
            ax.plot([0, 1], np.clip(ys, clo, chi), color=color, alpha=0.5, marker="o")
            for cond_name, yv in zip(("baseline", "debias"), ys):
                if yv > chi or yv < clo:
                    n_off += 1
                    panel_off.append(f"{cond_name}: {yv:.1f}")
        ax.plot([0, 1], [wide["baseline"].median(), wide["debias"].median()], color="black", lw=3, marker="D",
                ms=10, label="Median over questions")
        ax.axhline(0, color="#999", lw=0.8)
        ax.set_ylim(ylo, yhi)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Baseline", "Debias instruction"])
        ax.set_title(f"{_short_model(m)} (n = {len(wide)} questions)", loc="left", fontsize=14)
        ax.legend(fontsize=10, loc="upper left")
        if panel_off:
            ax.text(0.98, 0.02, "Off-scale:\n" + "\n".join(panel_off), transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=8.5, bbox={"facecolor": "white", "edgecolor": "#ccc"})
    axes[0][0].set_ylabel("LLM anchoring index")
    fig.tight_layout()
    return _save(fig, path, FOOTER + _offscale_note(n_off))
