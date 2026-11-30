"""Figures for judged runs, in the style of EU-AI-Safety/eu_ai_safety (per-language bars, metric vs
language resource level), plus base-vs-DPO views. Works for one run, one base/DPO pair, or many models.

Same run arguments as eug_dpo.compare (--eval-dir [MODEL=]DIR, --run NAME=PATH, --delta RUN:BASELINE).
Needs matplotlib: `uv sync --extra plots` (add `--extra mlx` on the Mac so the MLX extra stays installed).

    uv run python -m eug_dpo.figures --eval-dir aya8b=runs/eval/eug-dpo-aya8b_dpo_onpolicy/test --out figures/aya8b

Writes to --out (pdf by default; --format png for quick looks):

    overall                     macro F1 / FCR / FRR per run
    macro_f1_by_language        grouped bars, one bar per run, languages highest-resource first
    fcr_frr_by_language         FCR and FRR stacked, shared language axis and legend
    {macro_f1,fcr,frr}_vs_resource   per-language metric vs HPLT v2 tokens (log x), OLS fit + Pearson r per run
    macro_f1_by_language_range  (>= 3 runs) mean over runs with min/max whiskers, as in the leaderboard repo
    delta_by_language           (with deltas) Δ macro F1 and Δ FCR per language, run − baseline
    shift_vs_resource           (with deltas) baseline → run arrows per language, against resource level

Languages without an HPLT estimate are left out of the resource plots (and listed on stdout).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .runs import (
    HPLT_TOKENS,
    LANGUAGE_NAMES,
    Run,
    add_subset_args,
    align,
    apply_subsets,
    by_language,
    languages_by_resource,
    parse_pairs,
    parse_runs,
)
from .score import metrics

LABEL = {"macro_f1": "Macro-F1 (↑)", "fcr": "FCR (↓)", "frr": "FRR (↓)"}
TAB20 = plt.get_cmap("tab20").colors


def short(name: str) -> str:
    return name.removesuffix("-instruct").removesuffix("-it")


def colors_for(runs: list[Run]) -> dict[str, tuple]:
    """base/DPO of the same model share a hue (base light, DPO dark); other runs get their own hue."""
    out, slot = {}, {}
    for r in runs:
        if r.role:
            i = slot.setdefault(r.model, len(slot))
            out[r.name] = TAB20[(2 * i + (1 if r.role == "base" else 0)) % 20]
    n = len(slot)
    for r in runs:
        if r.name not in out:
            out[r.name] = TAB20[(2 * n) % 20]
            n += 1
    if n > 10:
        print(f"[figures] {n} colour groups > 10: tab20 hues repeat")
    return out


def _style(ax, grid_axis="y"):
    ax.tick_params(labelsize=7)
    ax.grid(axis=grid_axis, which="both", alpha=0.25)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _legend(fig, ax, ncol):
    handles, labels = ax.get_legend_handles_labels()
    ncol = max(1, min(ncol, len(handles)))
    nrow = -(-len(handles) // ncol)
    order = [r * ncol + c for c in range(ncol) for r in range(nrow) if r * ncol + c < len(handles)]
    ax.legend([handles[k] for k in order], [labels[k] for k in order], loc="upper center",
              bbox_to_anchor=(0.5, 1.0), bbox_transform=fig.transFigure, ncol=ncol, frameon=False,
              fontsize=6, handlelength=1, columnspacing=0.8, labelspacing=0.2)


def _fit(x, y):
    lx = np.log10(x)
    slope, icpt = np.polyfit(lx, y, 1)
    r = float(np.corrcoef(lx, y)[0, 1]) if np.std(y) > 0 else float("nan")
    return slope, icpt, r


class Plotter:
    def __init__(self, runs, pairs, out: Path, fmt: str, sort: str):
        self.runs, self.pairs, self.out, self.fmt = runs, pairs, out, fmt
        self.names = [r.name for r in runs]
        self.color = colors_for(runs)
        self.lang = {r.name: by_language(r.rows) for r in runs}
        all_langs = {c for v in self.lang.values() for c in v}
        if sort == "resource":
            self.order = languages_by_resource(all_langs)
        else:  # by the first run's macro F1, best first
            first = self.lang[self.names[0]]
            self.order = sorted(all_langs, key=lambda c: -(first.get(c, {}).get("macro_f1") or 0))
        self.written = []
        self.average = True  # black mean-over-runs line in the per-language bar plots
        self.pooled = True  # black fit over all runs together in the vs-resource plots

    def value(self, run, c, k):
        v = self.lang[run].get(c, {}).get(k)
        return np.nan if v is None else v

    def save(self, fig, name):
        p = self.out / f"{name}.{self.fmt}"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        self.written.append(p)

    # ---- overall -------------------------------------------------------------------------------
    def overall(self):
        keys = ["macro_f1", "fcr", "frr"]
        vals = {r.name: metrics(r.rows) for r in self.runs}
        n = len(self.names)
        w = 0.8 / n
        fig, ax = plt.subplots(figsize=(max(2.6, 1.2 + 0.35 * n * len(keys)), 2.3))
        x = np.arange(len(keys))
        for i, name in enumerate(self.names):
            ys = [vals[name][k] for k in keys]
            bars = ax.bar(x + (i - (n - 1) / 2) * w, ys, width=w, color=self.color[name], label=short(name))
            if n <= 4:
                ax.bar_label(bars, fmt="%.2f", fontsize=5, padding=1)
        ax.set_xticks(x, [LABEL[k] for k in keys])
        ax.set_ylim(0, 1)
        _style(ax)
        ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=1 if n <= 4 else 2)
        fig.tight_layout()
        self.save(fig, "overall")

    # ---- grouped bars per language -----------------------------------------------------------------
    def _bars(self, ax, k, xticks=True):
        n = len(self.names)
        w = 0.85 / n
        x = np.arange(len(self.order))
        for i, name in enumerate(self.names):
            ys = [self.value(name, c, k) for c in self.order]
            ax.bar(x + (i - (n - 1) / 2) * w, ys, width=w, color=self.color[name], linewidth=0, label=short(name))
        if n >= 3 and self.average:
            mean = np.nanmean([[self.value(nm, c, k) for c in self.order] for nm in self.names], axis=0)
            ax.plot(x, mean, color="black", lw=1, marker="o", ms=2, zorder=4, label="average")
        ax.set_xticks(x, [LANGUAGE_NAMES.get(c, c) for c in self.order] if xticks else [])
        ax.tick_params(axis="x", rotation=90)
        ax.set_ylabel(LABEL[k], fontsize=8)
        top = np.nanmax([[self.value(nm, c, k) for c in self.order] for nm in self.names])
        ax.set_ylim(0, min(1.0, 1.08 * top) if top > 0 else 1.0)
        ax.margins(x=0.005)
        _style(ax)

    def by_language(self):
        fig, ax = plt.subplots(figsize=(6.75, 2.4))
        self._bars(ax, "macro_f1")
        _legend(fig, ax, ncol=7)
        fig.subplots_adjust(left=0.09, right=0.99, bottom=0.3, top=0.86)
        self.save(fig, "macro_f1_by_language")

        fig, axes = plt.subplots(2, 1, figsize=(6.75, 3.4), sharex=True)
        self._bars(axes[0], "fcr", xticks=False)
        self._bars(axes[1], "frr")
        _legend(fig, axes[0], ncol=7)
        fig.subplots_adjust(left=0.09, right=0.99, bottom=0.21, top=0.9, hspace=0.08)
        self.save(fig, "fcr_frr_by_language")

    def by_language_range(self):
        """Leaderboard-repo style: mean over runs, min/max whiskers, sorted best first."""
        if len(self.names) < 3:
            return
        table = np.array([[self.value(n, c, "macro_f1") for c in self.order] for n in self.names])
        mean, lo, hi = np.nanmean(table, 0), np.nanmin(table, 0), np.nanmax(table, 0)
        idx = np.argsort(-mean)
        shade = 0.35 + 0.55 * (mean[idx] - mean.min()) / max(mean.max() - mean.min(), 1e-9)
        fig, ax = plt.subplots(figsize=(6.75, 2.1))
        ax.bar([LANGUAGE_NAMES.get(self.order[i], self.order[i]) for i in idx], mean[idx], width=0.7,
               color=plt.cm.Blues(shade), yerr=[mean[idx] - lo[idx], hi[idx] - mean[idx]],
               error_kw={"ecolor": "#333333", "elinewidth": 0.7, "capsize": 1.5})
        ax.set_ylabel(f"Macro-F1 (↑)\n(mean over {len(self.names)} runs)", fontsize=8)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=90)
        ax.margins(x=0.01)
        _style(ax)
        fig.tight_layout()
        self.save(fig, "macro_f1_by_language_range")

    # ---- vs resource -------------------------------------------------------------------------------
    def vs_resource(self, k):
        langs = [c for c in self.order if c in HPLT_TOKENS]
        x_all = np.array([HPLT_TOKENS[c] for c in langs])
        fit_x = np.logspace(math.log10(x_all.min()), math.log10(x_all.max()), 100)
        many = len(self.names) >= 3
        fig, ax = plt.subplots(figsize=(4.6 if len(self.names) > 1 else 3.2, 2.8))
        pooled_x, pooled_y = [], []
        for name in self.names:
            y = np.array([self.value(name, c, k) for c in langs])
            ok = ~np.isnan(y)
            slope, icpt, r = _fit(x_all[ok], y[ok])
            col = self.color[name]
            ax.scatter(x_all[ok], y[ok], s=9, color=col, alpha=0.8, edgecolor="none", zorder=3)
            ax.plot(fit_x, slope * np.log10(fit_x) + icpt, color=col, lw=1.1, alpha=0.8, zorder=2,
                    label=f"{short(name)} (r={r:+.2f})")
            pooled_x += list(x_all[ok])
            pooled_y += list(y[ok])
            if len(self.names) <= 2:
                for c, xx, yy in zip(np.array(langs)[ok], x_all[ok], y[ok]):
                    ax.annotate(c, (xx, yy), xytext=(2, 1.5), textcoords="offset points", fontsize=4.5,
                                color=col)
        if many and self.pooled:
            slope, icpt, r = _fit(np.array(pooled_x), np.array(pooled_y))
            ax.plot(fit_x, slope * np.log10(fit_x) + icpt, color="black", lw=1.8, zorder=4,
                    label=f"pooled (r={r:+.2f})")
        ax.set_xscale("log")
        ax.set_xlabel("HPLT v2 tokens (log scale)", fontsize=8)
        ax.set_ylabel(f"{LABEL[k]}\n(per language)", fontsize=8)
        _style(ax, grid_axis="both")
        if len(self.names) > 1:
            ax.legend(bbox_to_anchor=(1.01, 1.02), loc="upper left", frameon=False, fontsize=6,
                      title="run (Pearson r, log tokens)", title_fontsize=6, handlelength=1.5, labelspacing=0.2)
        else:
            ax.legend(frameon=False, fontsize=6, loc="best")
        fig.tight_layout()
        self.save(fig, f"{k}_vs_resource")

    # ---- base vs DPO -------------------------------------------------------------------------------
    def deltas(self):
        if not self.pairs:
            return
        n = len(self.pairs)
        w = 0.85 / n
        x = np.arange(len(self.order))
        fig, axes = plt.subplots(2, 1, figsize=(6.75, 3.4), sharex=True)
        for ax, k in zip(axes, ("macro_f1", "fcr")):
            for i, (a, b) in enumerate(self.pairs):
                d = [self.value(a, c, k) - self.value(b, c, k) for c in self.order]
                ax.bar(x + (i - (n - 1) / 2) * w, d, width=w, color=self.color[a], linewidth=0,
                       label=f"{short(a)} − {short(b)}")
            ax.axhline(0, color="#333333", lw=0.6)
            ax.set_ylabel(f"Δ {LABEL[k]}", fontsize=8)
            ax.margins(x=0.005)
            _style(ax)
        axes[1].set_xticks(x, [LANGUAGE_NAMES.get(c, c) for c in self.order])
        axes[1].tick_params(axis="x", rotation=90)
        _legend(fig, axes[0], ncol=4)
        fig.subplots_adjust(left=0.09, right=0.99, bottom=0.21, top=0.9, hspace=0.08)
        self.save(fig, "delta_by_language")

        langs = [c for c in self.order if c in HPLT_TOKENS]
        xs = np.array([HPLT_TOKENS[c] for c in langs])
        fit_x = np.logspace(math.log10(xs.min()), math.log10(xs.max()), 100)
        fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 2.8), squeeze=False, sharey=True)
        for ax, (a, b) in zip(axes[0], self.pairs):
            ya = np.array([self.value(a, c, "macro_f1") for c in langs])
            yb = np.array([self.value(b, c, "macro_f1") for c in langs])
            for xx, y0, y1 in zip(xs, yb, ya):
                ax.annotate("", (xx, y1), (xx, y0),
                            arrowprops={"arrowstyle": "-|>", "color": "#888888", "lw": 0.6, "mutation_scale": 5})
            for name, y in ((b, yb), (a, ya)):
                slope, icpt, r = _fit(xs, y)
                ax.scatter(xs, y, s=9, color=self.color[name], edgecolor="none", zorder=3)
                ax.plot(fit_x, slope * np.log10(fit_x) + icpt, color=self.color[name], lw=1.1,
                        label=f"{short(name)} (r={r:+.2f})")
            for c, xx, yy in zip(langs, xs, ya):
                ax.annotate(c, (xx, yy), xytext=(2, 1.5), textcoords="offset points", fontsize=4.5, color="#555555")
            ax.set_xscale("log")
            ax.set_xlabel("HPLT v2 tokens (log scale)", fontsize=8)
            ax.legend(frameon=False, fontsize=6, loc="lower right")
            _style(ax, grid_axis="both")
        axes[0][0].set_ylabel("Macro-F1 (↑)\n(per language)", fontsize=8)
        fig.tight_layout()
        self.save(fig, "shift_vs_resource")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", action="append", default=[], metavar="[MODEL=]DIR")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--delta", action="append", default=[], metavar="RUN:BASELINE")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--format", default="pdf", choices=["pdf", "png", "svg"])
    ap.add_argument("--sort", default="resource", choices=["resource", "score"],
                    help="language order in bar plots: HPLT tokens (default) or the first run's macro F1")
    ap.add_argument("--no-average", action="store_true",
                    help="leave out the mean-over-runs line in the per-language bar plots")
    ap.add_argument("--no-pooled", action="store_true",
                    help="leave out the fit over all runs together in the vs-resource plots")
    add_subset_args(ap)
    a = ap.parse_args()

    runs, auto = parse_runs(a.run, a.eval_dir, a.split)
    if not runs:
        ap.error("give at least one --eval-dir or --run")
    pairs = parse_pairs(a.delta, runs, auto)
    if a.subset:
        print(f"[figures] subset: {apply_subsets(runs, a.subset, a.bench, a.flagged)}")
    if align(runs):
        print(f"[figures] restricted all runs to their {len(runs[0].rows)} shared example_ids")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = Plotter(runs, pairs, out, a.format, a.sort)
    f.average, f.pooled = not a.no_average, not a.no_pooled
    missing = [c for c in f.order if c not in HPLT_TOKENS]
    if missing:
        print(f"[figures] no HPLT estimate, left out of resource plots: {missing}")
    f.overall()
    f.by_language()
    f.by_language_range()
    for k in ("macro_f1", "fcr", "frr"):
        f.vs_resource(k)
    f.deltas()
    for p in f.written:
        print(f"[figures] wrote {p}")


if __name__ == "__main__":
    main()
