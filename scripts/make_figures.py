"""Generate the five README figures: E1 overview, E2 fresh out-of-sample test, E1b Cornell
checkpoints (uncapped density), E3 primary conditions (A-D), and E3 diagnostics (matched controls, 2 seeds).
All figures share one style (STYLE) and color semantics: blue good / red harmful / gray idle for
retraction classes; ink A / orange B / aqua C / violet D for RL conditions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


# ---------------------------------------------------------------------------
# Figures 1-2: redesigned for README readability (large type at ~880 px width,
# one meaning per color, no dashed rules, direct labels, hairline grid).
# Colors: diverging blue (good) <-> red (harmful) with neutral gray (idle),
# validated with the dataviz palette checker (CVD dE 23.1, normal dE 34.2).
# ---------------------------------------------------------------------------
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
GOOD, HARM, IDLE = "#257de0", "#ec4647", "#9c9c9c"
NEUTRAL = "#666666"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.labelsize": 13,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 7,
    "ytick.major.pad": 7,
    "grid.color": GRID,
    "grid.linewidth": 1.0,
    "legend.frameon": False,
    "legend.fontsize": 12,
    "text.color": INK,
    "figure.dpi": 100,
    "savefig.dpi": 200,
}


def _m(s: str) -> str:
    """Typographic minus for text labels."""
    return s.replace("-", "−")


def _r1(v: float) -> str:
    """One-decimal half-up rounding (matches README tables; avoids 56.55 -> '56.5' float artefacts)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(round(v, 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _title(ax, title, subtitle=None):
    ax.set_title(title, pad=(32 if subtitle else 12))
    if subtitle:
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=12, color=INK2)


def _swatch_label(ax, xy, color, head, body, xybox=None, align=(0, 0.5)):
    """Direct label = colored swatch + ink text (text never wears the series color)."""
    da = DrawingArea(13, 13, 0, 0)
    da.add_artist(Rectangle((0, 0), 13, 13, fc=color, ec="none"))
    texts = VPacker(children=[TextArea(head, textprops=dict(fontsize=13, fontweight="bold", color=INK)),
                              TextArea(body, textprops=dict(fontsize=12, color=INK2))],
                    align="left", pad=0, sep=3)
    box = HPacker(children=[da, texts], align="top", pad=0, sep=7)
    ab = AnnotationBbox(box, xy, xybox=xybox or xy, xycoords="data", boxcoords="data",
                        frameon=False, box_alignment=align,
                        arrowprops=(dict(arrowstyle="-", color=INK2, lw=1.0, shrinkA=4, shrinkB=3)
                                    if xybox else None))
    ax.add_artist(ab)


def make_fig1(results_dir: Path, runs_dir: Path, fig_dir: Path):
    e1 = json.loads((results_dir / "e1_summary.json").read_text())
    judges = [  # (summary file, legend label, color, marker, emphasize)
        ("e1_judge_tau1_summary.json", "Δ, τ = 1.0", INK, "o", True),
        ("e1_judge_summary.json", "Δ, τ = 0.25 (training)", NEUTRAL, "s", False),
        ("e1_static_cpmi_judge_summary.json", "Static CPMI", IDLE, "^", False),
    ]
    deltas = []
    for p in sorted((runs_dir / "e1").glob("ec_labeled_shard*.jsonl")):
        for l in open(p):
            for r in json.loads(l)["rollouts"]:
                deltas.extend(e["delta"] for e in r["episodes"])
    deltas = np.asarray(deltas, float)
    kc = e1["kind_counts"]
    total = sum(kc.values())
    lim = 6.0
    outside = float(np.mean(np.abs(deltas) > lim)) * 100

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11, 9.6), layout="constrained")
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.12])
        axA = fig.add_subplot(gs[0, :])
        axB = fig.add_subplot(gs[1, 0])
        axC = fig.add_subplot(gs[1, 1])

        # A. Distribution of the gold log-odds shift, split at tau = 0.25
        shown = deltas[np.abs(deltas) <= lim]
        bins = np.arange(-lim, lim + 1e-9, 0.25)
        for mask, col in ((shown < -0.25, HARM), (np.abs(shown) <= 0.25, IDLE), (shown > 0.25, GOOD)):
            axA.hist(shown[mask], bins=bins, color=col, edgecolor="white", linewidth=0.9, zorder=2)
        axA.set_xlim(-lim, lim)
        axA.set_ylim(0, 6900)
        axA.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        axA.yaxis.grid(True)
        axA.set_axisbelow(True)
        axA.spines["left"].set_visible(False)
        axA.set_xlabel("Gold log-odds shift Δ across the episode")
        axA.set_ylabel("Episodes")
        _swatch_label(axA, (-5.85, 3300), HARM, "Harmful  (Δ < −0.25)",
                      f"{kc['harmful']:,} episodes · {kc['harmful'] / total:.1%}")
        _swatch_label(axA, (5.85, 3300), GOOD, "Good  (Δ > 0.25)",
                      f"{kc['good']:,} episodes · {kc['good'] / total:.1%}", align=(1, 0.5))
        _swatch_label(axA, (0.12, 5950), IDLE, "Idle  (|Δ| ≤ 0.25)",
                      f"{kc['idle']:,} episodes · {kc['idle'] / total:.1%}", xybox=(1.25, 6000))
        _title(axA, f"A  How E1 retraction episodes score ({total:,} episodes)",
               f"Scored by frozen Qwen3-4B; τ = 0.25.  Axis cut at ±6 ({outside:.1f}% of episodes lie outside).")

        # B. Accuracy by bad-retraction count (descriptive only)
        ks, names = ["0", "1", "2", "3"], ["0", "1", "2", "3+"]
        accs = [e1["acc_by_bad_count"][k]["acc"] * 100 for k in ks]
        ns = [e1["acc_by_bad_count"][k]["n"] for k in ks]
        x = np.arange(len(ks))
        axB.bar(x, accs, width=0.32, color=NEUTRAL, zorder=2)
        for xi, a in zip(x, accs):
            axB.text(xi, a + 2.2, f"{a:.0f}%", ha="center", va="bottom", fontsize=13, color=INK)
        axB.set_xticks(x, [f"{nm}\nn = {n:,}" for nm, n in zip(names, ns)])
        axB.set_ylim(0, 108)
        axB.set_yticks([0, 25, 50, 75, 100])
        axB.yaxis.grid(True)
        axB.set_axisbelow(True)
        axB.spines["left"].set_visible(False)
        axB.set_xlabel("Bad retractions in the rollout (Δ ≤ 0.25)")
        axB.set_ylabel("Rollouts answered correctly (%)")
        _title(axB, "B  Accuracy by bad-retraction count", "Descriptive only, not validation evidence")

        # C. Judge check: static CPMI inverts, gold log-odds shift does not
        cats = ["good", "idle", "harmful"]
        xc = np.arange(3)
        for fname, label, col, mk, emph in reversed(judges):
            j = json.loads((results_dir / fname).read_text())
            ys = [j["by_cpmi_kind_judge_good_rate"][c] * 100 for c in cats]
            axC.plot(xc, ys, color=col, lw=2.2, marker=mk, ms=10, mec="white", mew=2,
                     label=f"{label} · {j['binary_agreement']:.0%} agree", zorder=3 if emph else 2)
            if emph:
                for xi, yv in zip(xc, ys):
                    right = xi == len(xc) - 1
                    axC.annotate(f"{yv:.0f}%", (xi, yv), xytext=((13, 0) if right else (0, 13)),
                                 textcoords="offset points", ha=("left" if right else "center"),
                                 va=("center" if right else "bottom"), fontsize=12.5, color=INK, fontweight="bold")
        axC.set_xticks(xc, ["Good", "Idle", "Harmful"])
        axC.set_xlim(-0.3, 2.3)
        axC.set_ylim(0, 84)
        axC.set_yticks([0, 20, 40, 60])
        axC.yaxis.grid(True)
        axC.set_axisbelow(True)
        axC.spines["left"].set_visible(False)
        axC.set_xlabel("Class assigned by the scorer")
        axC.set_ylabel("Judged GOOD by Gemma-4 (%)")
        h, l = axC.get_legend_handles_labels()
        axC.legend(h[::-1], l[::-1], loc="upper right", fontsize=11.5, handlelength=1.8,
                   borderaxespad=0.1, labelspacing=0.4, title="Scorer · binary agreement",
                   title_fontproperties={"size": 11.5, "weight": "bold"}, alignment="left")
        _title(axC, "C  Judge check: static CPMI inverts", "Blind judge, n = 100 per scorer; G2 target 70% not met")

        fig.savefig(fig_dir / "fig1_e1_overview.png", bbox_inches="tight", pad_inches=0.2, facecolor="white")
        plt.close(fig)


def make_fig2(results_dir: Path, fig_dir: Path):
    # Primary E2 result: fully out-of-sample fresh 300 episodes (seed=101).
    e2 = json.loads((results_dir / "e2_fresh300_summary.json").read_text())
    unchanged = 236 / 300 * 100  # zero-change episodes in runs/e2/ec_ablation_fresh300_s101.jsonl (verified 236/300)
    rows = [  # (name, condition, key, color)
        ("Good", "Δ > 0.25", "good", GOOD),
        ("Idle*", "|Δ| ≤ 0.25", "idle", IDLE),
        ("Harmful", "Δ < −0.25", "harmful", HARM),
        ("Bad (idle + harmful)", "Δ ≤ 0.25", "bad", NEUTRAL),
    ]

    def ci_row(ax, y, mean, lo, hi, col, marker="o"):
        ax.plot([lo, hi], [y, y], color=col, lw=2.4, solid_capstyle="round", zorder=2)
        ax.plot(mean, y, marker, ms=11, color=col, mec="white", mew=2, zorder=3)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11, 6.0), layout="constrained")
        fig.get_layout_engine().set(wspace=0.07)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1])
        axA = fig.add_subplot(gs[0, 0])
        axB = fig.add_subplot(gs[0, 1])

        # A. Accuracy change when the episode is kept (after - before), with 95% CI
        ys = [5, 4, 3, 2]
        labels = []
        for y, (nm, cond, key, col) in zip(ys, rows):
            d = e2[key]["mc_delta"]
            ci_row(axA, y, d["mean"] * 100, d["ci95"][0] * 100, d["ci95"][1] * 100, col)
            labels.append(f"{nm}\n{cond} · n = {d['n_ep']}")
        c = e2["good_minus_bad_mc_delta"]
        cy = 0.7
        ci_row(axA, cy, c["diff"] * 100, c["ci95"][0] * 100, c["ci95"][1] * 100, INK, marker="D")
        dtxt = "0.00" if abs(c["diff"]) < 5e-5 else f"{c['diff'] * 100:+.2f}"
        axA.annotate(_m(f"{dtxt}%p  [{c['ci95'][0] * 100:+.2f}, {c['ci95'][1] * 100:+.2f}]   p = {c['p_le_0']:.2f}"),
                     (c["ci95"][0] * 100, cy), xytext=(0, 14), textcoords="offset points",
                     ha="left", va="bottom", fontsize=12.5, color=INK, fontweight="bold")
        labels.append("Good − Bad\ncontrast · n = 300")
        axA.axhline(1.45, color=GRID, lw=1.0)
        axA.axvline(0, color=AXIS, lw=1.2, zorder=1)
        axA.set_yticks(ys + [cy], labels)
        axA.get_yticklabels()[-1].set_fontweight("bold")
        axA.get_yticklabels()[-1].set_color(INK)
        axA.set_ylim(0.15, 5.6)
        axA.set_xlim(-4, 6.5)
        axA.set_xticks([-4, -2, 0, 2, 4, 6])
        axA.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _m(f"{v:+.0f}") if v else "0"))
        axA.xaxis.grid(True)
        axA.set_axisbelow(True)
        axA.spines["left"].set_visible(False)
        axA.set_xlabel("Accuracy change when the episode is kept (%p)")
        _title(axA, "A  Continuation accuracy", f"{unchanged:.1f}% of episodes show no change at all")

        # B. Total trace-length change when the episode is kept
        lrows = [("Good", "good", GOOD), ("Bad", "bad", NEUTRAL)]
        lys = [5, 2]
        for y, (nm, key, col) in zip(lys, lrows):
            d = e2[key]["len_delta"]
            ci_row(axB, y, d["mean"], d["ci95"][0], d["ci95"][1], col)
            axB.annotate(_m(f"{d['mean']:+.1f}"), (d["mean"], y), xytext=(0, 13), textcoords="offset points",
                         ha="center", va="bottom", fontsize=12.5, color=INK)
        axB.axvline(0, color=AXIS, lw=1.2, zorder=1)
        axB.set_yticks(lys, ["", ""])  # rows align with panel A's Good / Bad labels
        axB.set_ylim(0.15, 5.6)
        axB.axhline(1.45, color=GRID, lw=1.0)
        axB.set_xlim(-10, 30)
        axB.set_xticks([-10, 0, 10, 20, 30])
        axB.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _m(f"{v:+.0f}") if v else "0"))
        axB.xaxis.grid(True)
        axB.set_axisbelow(True)
        axB.spines["left"].set_visible(False)
        axB.set_xlabel("Trace length change when kept (tokens)")
        _title(axB, "B  Trace length (same rows)", "Both intervals include 0")

        fig.suptitle("E2 · Fresh out-of-sample test: 300 episodes × 8 continuations, τ = 0.25",
                     x=0.0, ha="left", fontsize=15.5, fontweight="bold", color=INK)
        fig.text(0.0, -0.02, "Dots: mean; lines: 95% question-cluster bootstrap CI.  "
                 "*Idle is one of five unadjusted tests in panel A; its positive shift may be chance.",
                 ha="left", va="top", fontsize=12, color=INK2)
        fig.savefig(fig_dir / "fig2_e2_ablation.png", bbox_inches="tight", pad_inches=0.2, facecolor="white")
        plt.close(fig)


ORANGE, AQUA, VIOLET = "#f47230", "#00b894", "#6a4ce2"  # condition hues B / C / D (validated all-pairs)


def _ci_row(ax, y, mean, lo, hi, col, marker="o", hollow=False, ms=11):
    ax.plot([lo, hi], [y, y], color=col, lw=2.4, solid_capstyle="round", zorder=2)
    if hollow:
        ax.plot(mean, y, marker, ms=ms - 1, mfc="white", mec=col, mew=2.4, zorder=3)
    else:
        ax.plot(mean, y, marker, ms=ms, color=col, mec="white", mew=2, zorder=3)


def _clean(ax, grid_axis="y"):
    getattr(ax, f"{grid_axis}axis").grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def make_fig3(results_dir: Path, fig_dir: Path):
    e1b = json.loads((results_dir / "e1b_summary.json").read_text())["runs"]
    unc = json.loads((results_dir / "e1b_uncapped_summary.json").read_text())["runs"]
    keys = ["base", "step212", "step424"]
    xs = np.arange(3)
    xl = ["0 (base)", "212", "424"]

    def frame(ax, ylabel, ylim, yticks):
        ax.set_xticks(xs, xl)
        ax.set_xlim(-0.3, 2.45)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        _clean(ax)
        ax.set_xlabel("Cornell GRPO step")
        ax.set_ylabel(ylabel)

    def series(ax, vals, fmt, lo=None, hi=None, where=("above", "above", "above")):
        if lo is not None:
            for x, l, h in zip(xs, lo, hi):
                ax.plot([x, x], [l, h], color=INK, lw=2.4, alpha=0.3, solid_capstyle="round", zorder=1)
        ax.plot(xs, vals, color=INK, lw=2.2, marker="o", ms=11, mec="white", mew=2, zorder=3)
        for i, (x, v) in enumerate(zip(xs, vals)):
            anchor = hi[i] if (lo is not None and where[i] == "above") else v
            up = where[i] == "above"
            ax.annotate(fmt(v), (x, anchor), xytext=(0, 12 if up else -14), textcoords="offset points",
                        ha="center", va="bottom" if up else "top", fontsize=12.5, color=INK)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11, 9.0), layout="constrained")
        gs = fig.add_gridspec(2, 2)
        axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

        acc = [e1b[k]["acc"]["mean"] * 100 for k in keys]
        series(axA, acc, lambda v: f"{_r1(v)}%",
               [e1b[k]["acc"]["ci95"][0] * 100 for k in keys], [e1b[k]["acc"]["ci95"][1] * 100 for k in keys])
        frame(axA, "Test accuracy (%)", (45, 66), [45, 50, 55, 60, 65])
        _title(axA, "A  Test accuracy", "Plateaus after step 212 (light bars: 95% CI)")

        series(axB, [e1b[k]["mean_tokens"]["mean"] for k in keys], lambda v: f"{v:.0f}")
        frame(axB, "Mean response length (tokens)", (0, 600), [0, 200, 400, 600])
        _title(axB, "B  Response length", "Answers keep getting shorter")

        series(axC, [unc[k]["uncapped_density_per_100tok"] for k in keys], lambda v: f"{v:.2f}",
               where=("above", "below", "above"))
        frame(axC, "Retractions per 100 tokens", (0, 4.2), [0, 1, 2, 3, 4])
        ratio = unc["step424"]["uncapped_density_per_100tok"] / unc["base"]["uncapped_density_per_100tok"]
        _title(axC, "C  Retraction density (uncapped)", f"Step 424 reaches {ratio:.1f}× the base model")

        for key, name, col, mk in (("good_per_rollout", "Good  (Δ > 0.25)", GOOD, "o"),
                                   ("harmful_per_rollout", "Harmful  (Δ < −0.25)", HARM, "^"),
                                   ("idle_per_rollout", "Idle  (|Δ| ≤ 0.25)", IDLE, "s")):
            axD.plot(xs, [e1b[k][key]["mean"] for k in keys], color=col, lw=2.2, marker=mk, ms=10,
                     mec="white", mew=2, label=name, zorder=3)
        frame(axD, "Episodes per rollout (first 12)", (0, 4.2), [0, 1, 2, 3, 4])
        axD.legend(loc="upper left", fontsize=12, handlelength=1.8, borderaxespad=0.1)
        _title(axD, "D  Episodes per rollout, by class", "First 12 episodes; all three classes rise at step 424")

        fig.suptitle("E1b · Cornell public checkpoints: 500 test questions × 4 rollouts",
                     x=0.0, ha="left", fontsize=15.5, fontweight="bold", color=INK)
        fig.savefig(fig_dir / "fig3_e1b_cornell.png", bbox_inches="tight", pad_inches=0.2, facecolor="white")
        plt.close(fig)


def smooth(xs, w=15):
    xs = np.asarray(xs, float)
    if len(xs) < w:
        return xs
    out = np.empty_like(xs)
    for i in range(len(xs)):
        lo = max(0, i - w + 1)
        out[i] = xs[lo: i + 1].mean()
    return out


def make_fig4(results_dir: Path, runs_dir: Path, fig_dir: Path, tau: float = 0.25):
    ev = json.loads((results_dir / "e3_eval_summary.json").read_text())["runs"]
    conds = [  # (run folder / eval key, row label, color)
        ("a_outcome", "A  Outcome only", INK),
        ("b_penalize_all", "B  Penalize all", ORANGE),
        ("c_penalize_bad", "C  Penalize bad", AQUA),
        ("d_cpmi_offset", "D  Signed Δ offset", VIOLET),
    ]
    curves = {}
    for folder, label, color in conds:
        logs = [json.loads(l) for l in open(runs_dir / "e3" / folder / "train_log.jsonl")]
        rdir = runs_dir / "e3" / folder / "rollouts"
        steps, good, bad = [], [], []
        for entry in logs:
            st = entry["step"]
            rf = rdir / f"step{st:04d}.jsonl"
            steps.append(st)
            if rf.exists():
                recs = [json.loads(l) for l in open(rf)]
                good.append(sum(e["delta"] > tau for r in recs for e in r["episodes"]) / max(1, len(recs)))
                bad.append(sum(e["delta"] <= tau for r in recs for e in r["episodes"]) / max(1, len(recs)))
            else:
                good.append(entry["good_per_rollout"]); bad.append(entry["bad_per_rollout"])
        curves[folder] = (label, color, steps, good, bad)

    rows = [("base", "Base (no RL)", IDLE)] + conds
    ys = np.arange(len(rows))[::-1] + 1

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11, 9.6), layout="constrained")
        fig.get_layout_engine().set(wspace=0.06)
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
        axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

        for ax, metric, xmax in ((axA, "bad_per_rollout", 5.0), (axB, "good_per_rollout", 3.0)):
            for y, (k, _, col) in zip(ys, rows):
                m = ev[k][metric]
                _ci_row(ax, y, m["mean"], m["ci95"][0], m["ci95"][1], col)
                ax.annotate(f"{m['mean']:.2f}", (m["ci95"][1], y), xytext=(9, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=12, color=INK)
            ax.set_xlim(0, xmax)
            ax.set_ylim(0.4, len(rows) + 0.6)
            _clean(ax, "x")
            ax.set_xlabel("Episodes per rollout")
        axA.set_yticks(ys, [lbl for _, lbl, _ in rows])
        axB.set_yticks(ys, [""] * len(rows))
        _title(axA, "A  Bad retractions (test, step 250)", "Δ ≤ 0.25, first 12 episodes; dot = mean, line = 95% CI")
        _title(axB, "B  Good retractions (same rows)", "Δ > 0.25")

        for ax, idx, ttl in ((axC, 4, "C  Bad retractions during training"), (axD, 3, "D  Good retractions during training")):
            for folder, (label, color, st, g, b) in curves.items():
                ax.plot(st, smooth((g, b)[idx - 3], 20), lw=2.2, color=color, label=label)
            _clean(ax)
            ax.set_xlim(0, 252)
            ax.set_xlabel("GRPO step")
            ax.set_ylabel("Episodes per rollout")
            _title(ax, ttl, "Per rollout, 20-step moving average")
        axC.set_ylim(0, 4.6)
        axD.set_ylim(0, 2.9)
        axC.legend(loc="lower left", fontsize=12, handlelength=1.8, borderaxespad=0.1)

        fig.suptitle("E3 · Retraction-shaping conditions (Qwen3-4B LoRA GRPO, 250 steps, seed 0)",
                     x=0.0, ha="left", fontsize=15.5, fontweight="bold", color=INK)
        fig.text(0.0, -0.01, "Test: 1,000 questions × 4 rollouts. CIs are question-cluster bootstrap and exclude "
                 "training-seed variance. Test accuracy for all runs is in Figure 5.",
                 ha="left", va="top", fontsize=12, color=INK2)
        fig.savefig(fig_dir / "fig4_e3_results.png", bbox_inches="tight", pad_inches=0.2, facecolor="white")
        plt.close(fig)


def make_fig5(results_dir: Path, fig_dir: Path):
    diag = json.loads((results_dir / "e3_diagnostics_summary.json").read_text())
    runs = diag["all_vs_a"]["runs"]
    tk = diag["training_kl_and_offset"]
    order = [  # (key, row label, color, hollow = matched control)
        ("a_outcome", "A  seed 0", INK, False),
        ("a_outcome_s1", "A  seed 1", INK, False),
        ("d_cpmi_offset", "D  seed 0", VIOLET, False),
        ("d_cpmi_offset_s1", "D  seed 1", VIOLET, False),
        ("d_shuffle", "D-shuffle (control)", VIOLET, True),
        ("b_penalize_all", "B  Penalize all", ORANGE, False),
        ("c_penalize_bad", "C  Penalize bad", AQUA, False),
        ("c_random", "C-random (control)", AQUA, True),
        ("c_nomarker", "C-nomarker (control)", AQUA, True),
        ("base", "Base (no RL)", IDLE, False),
    ]
    ys = [10.6, 9.8, 8.4, 7.6, 6.8, 5.4, 4.0, 3.2, 2.4, 1.0]
    seps = [9.1, 6.1, 4.7, 1.7]
    a_mean = 0.5 * (runs["a_outcome"]["acc"]["mean"] + runs["a_outcome_s1"]["acc"]["mean"]) * 100

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11, 10.4), layout="constrained")
        fig.get_layout_engine().set(wspace=0.06)
        gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1.45, 1])
        axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        axC = fig.add_subplot(gs[1, 0])
        axD = fig.add_subplot(gs[1, 1], sharey=axC)

        # A. Test accuracy, grouped by family; value column at right
        for y, (k, lbl, col, hol) in zip(ys, order):
            a = runs[k]["acc"]
            _ci_row(axA, y, a["mean"] * 100, a["ci95"][0] * 100, a["ci95"][1] * 100, col, hollow=hol)
            axA.text(65.6, y, _r1(a["mean"] * 100), ha="right", va="center", fontsize=12.5, color=INK)
        axA.axvline(a_mean, color=AXIS, lw=1.4, zorder=1)
        axA.text(a_mean, 11.25, f"A mean {_r1(a_mean)}", ha="center", va="bottom", fontsize=11.5, color=INK2)
        axA.set_xlim(40, 66)
        axA.set_xticks([40, 45, 50, 55, 60])
        axA.set_xlabel("Test accuracy (%)")
        _title(axA, "A  Test accuracy at step 250", "No shaping condition beats outcome-only A")

        # B. Good-retraction share, same rows
        base_share = runs["base"]["good_share_of_episodes"] * 100
        for y, (k, lbl, col, hol) in zip(ys, order):
            s = runs[k]["good_share_of_episodes"] * 100
            if hol:
                axB.plot(s, y, "o", ms=10, mfc="white", mec=col, mew=2.4, zorder=3)
            else:
                axB.plot(s, y, "o", ms=11, color=col, mec="white", mew=2, zorder=3)
        axB.axvline(base_share, color=AXIS, lw=1.4, zorder=1)
        axB.set_xlim(30, 50)
        axB.set_xticks([30, 35, 40, 45, 50])
        axB.set_xlabel("Good share of episodes (%)")
        _title(axB, "B  Good-retraction share (same rows)", "Stays near 40% in every run")

        for ax in (axA, axB):
            for s in seps:
                ax.axhline(s, color=GRID, lw=1.0)
            ax.set_ylim(0.4, 11.9)
            _clean(ax, "x")
        axA.set_yticks(ys, [lbl for _, lbl, _, _ in order])
        axB.set_yticks(ys, [""] * len(ys))

        # C, D. Accuracy vs final KL and vs early penalty mass (same y)
        rl = [o for o in order if o[0] != "base"]

        def scatter(ax, xkey, labels):
            for k, lbl, col, hol in rl:
                xv, yv = tk[k][xkey], runs[k]["acc"]["mean"] * 100
                if hol:
                    ax.plot(xv, yv, "o", ms=11, mfc="white", mec=col, mew=2.4, zorder=3)
                else:
                    ax.plot(xv, yv, "o", ms=12, color=col, mec="white", mew=2, zorder=3)
            for text, (x, y), (dx, dy), ha in labels:
                ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                            fontsize=12, color=INK)
            _clean(ax)

        acc = {k: runs[k]["acc"]["mean"] * 100 for k, _, _, _ in rl}
        kl = {k: tk[k]["last20_kl"] for k, _, _, _ in rl}
        off = {k: tk[k]["approx_offset_per_rollout_s1_60"] for k, _, _, _ in rl}
        r_kl = float(np.corrcoef(list(kl.values()), list(acc.values()))[0, 1])
        r_off = float(np.corrcoef(list(off.values()), list(acc.values()))[0, 1])
        scatter(axC, "last20_kl", [
            ("A ×2", (kl["a_outcome"], acc["a_outcome"]), (0, 16), "center"),
            ("D-shuffle", (kl["d_shuffle"], acc["d_shuffle"]), (12, 6), "left"),
            ("D ×2", (0.5 * (kl["d_cpmi_offset"] + kl["d_cpmi_offset_s1"]), acc["d_cpmi_offset_s1"]), (0, -20), "center"),
            ("B", (kl["b_penalize_all"], acc["b_penalize_all"]), (-14, 0), "right"),
            ("C", (kl["c_penalize_bad"], acc["c_penalize_bad"]), (14, 0), "left"),
            ("C-random", (kl["c_random"], acc["c_random"]), (14, 0), "left"),
            ("C-nomarker", (kl["c_nomarker"], acc["c_nomarker"]), (-14, 0), "right"),
        ])
        axC.set_xlim(0.3, 2.15)
        axC.set_ylim(43.5, 58.5)
        axC.set_xlabel("Mean KL from frozen base, last 20 steps")
        axC.set_ylabel("Test accuracy (%)")
        _title(axC, "C  Accuracy vs final KL drift", "r = " + _m(f"{r_kl:.2f}") + " across 9 runs; co-occurrence, not cause")

        scatter(axD, "approx_offset_per_rollout_s1_60", [
            ("A, D, D-shuffle", (-3, acc["a_outcome"]), (0, 16), "center"),
            ("B", (off["b_penalize_all"], acc["b_penalize_all"]), (14, 0), "left"),
            ("C", (off["c_penalize_bad"], acc["c_penalize_bad"]), (14, 0), "left"),
            ("C-random", (off["c_random"], acc["c_random"]), (14, 0), "left"),
            ("C-nomarker", (off["c_nomarker"], acc["c_nomarker"]), (14, 0), "left"),
        ])
        axD.set_xlim(-72, 8)
        axD.set_xticks([-60, -40, -20, 0])
        axD.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _m(f"{v:.0f}")))
        axD.tick_params(labelleft=False)
        axD.set_xlabel("Penalty per rollout, steps 1–60")
        _title(axD, "D  Accuracy vs early penalty", "r = " + _m(f"{r_off:+.2f}") + "; same penalty (≈ \u221240), 45% to 54%")

        fig.suptitle("E3 diagnostics · matched controls and second seeds (test 1,000 questions × 4, step 250)",
                     x=0.0, ha="left", fontsize=15.5, fontweight="bold", color=INK)
        fig.text(0.0, -0.01, "Color = condition family. Hollow = diagnostic control: C-random and D-shuffle randomize "
                 "the labels; C-nomarker exempts marker tokens.\nCIs exclude training-seed variance "
                 "(A seeds differ by 0.7%p).",
                 ha="left", va="top", fontsize=12, color=INK2)
        fig.savefig(fig_dir / "fig5_e3_diagnostics.png", bbox_inches="tight", pad_inches=0.2, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--fig_dir", default="results/figures")
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--figs", default="1,2,3,4,5", help="comma-separated figure numbers to regenerate")
    args = ap.parse_args()
    rdir, runs_dir, fdir = Path(args.results), Path(args.runs), Path(args.fig_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    want = {int(s) for s in args.figs.split(",") if s.strip()}
    makers = {1: lambda: make_fig1(rdir, runs_dir, fdir), 2: lambda: make_fig2(rdir, fdir),
              3: lambda: make_fig3(rdir, fdir), 4: lambda: make_fig4(rdir, runs_dir, fdir, tau=args.tau),
              5: lambda: make_fig5(rdir, fdir)}
    for k in sorted(want):
        makers[k]()
    print("generated figures", sorted(want), "in", fdir)
