"""Generate publication-grade figures for Part 2 (Math Reasoning + Generation-Time Observable
Retraction Control) and integrated Part 1 (TriviaQA) vs Part 2 (MATH-500) synthesis.

Follows the exact visual system from scripts/make_figures.py:
- Large typography readable at ~860 px README / Notion width
- CVD-validated palettes: blue/red/gray for semantic E1/E2; ink/orange/aqua/violet/gray for E3
- Zero dashed lines, zero dual y-axes, direct ink labels, typographic minus, half-up rounding
"""
import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
GOOD, HARM, IDLE = "#257de0", "#ec4647", "#9c9c9c"
ORANGE, AQUA, VIOLET = "#f47230", "#00b894", "#6a4ce2"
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
    return s.replace("-", "−")


def _r1(v: float) -> str:
    return str(Decimal(repr(round(v, 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _r2(v: float) -> str:
    return str(Decimal(repr(round(v, 9))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _r3(v: float) -> str:
    return str(Decimal(repr(round(v, 9))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def _s1(v: float) -> str:
    """Signed 1-decimal half-up string with typographic minus."""
    r = Decimal(repr(round(v, 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if r > 0:
        return f"+{r}"
    if r < 0:
        return f"−{abs(r)}"
    return "0.0"


def _title(ax, title, subtitle=None):
    ax.set_title(title, pad=(32 if subtitle else 12))
    if subtitle:
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=11.8, color=INK2)


def _clean(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis == "x":
        ax.spines["left"].set_visible(False)
    else:
        ax.spines["bottom"].set_color(AXIS)


def _ci_row(ax, y, mean, lo, hi, col, marker="o", hollow=False, ms=10.5):
    ax.plot([lo, hi], [y, y], color=col, lw=2.6, solid_capstyle="round", zorder=2)
    if hollow:
        ax.plot(mean, y, marker, ms=ms, mfc="white", mec=col, mew=2.4, zorder=3)
    else:
        ax.plot(mean, y, marker, ms=ms + 0.5, color=col, mec="white", mew=1.8, zorder=3)


def _swatch_label(ax, xy, color, head, body, xybox=None, align=(0, 0.5)):
    da = DrawingArea(13, 13, 0, 0)
    da.add_artist(Rectangle((0, 0), 13, 13, fc=color, ec="none"))
    texts = VPacker(children=[TextArea(head, textprops=dict(fontsize=12.5, fontweight="bold", color=INK)),
                              TextArea(body, textprops=dict(fontsize=11.5, color=INK2))],
                    align="left", pad=0, sep=3)
    box = HPacker(children=[da, texts], align="top", pad=0, sep=7)
    ab = AnnotationBbox(box, xy, xybox=xybox or xy, xycoords="data", boxcoords="data",
                        frameon=False, box_alignment=align,
                        arrowprops=(dict(arrowstyle="-", color=INK2, lw=1.0, shrinkA=4, shrinkB=3)
                                    if xybox else None))
    ax.add_artist(ab)


def smooth(vals, w=20):
    arr = np.asarray(vals, dtype=float)
    if len(arr) < w:
        return arr
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - w + 1)
        out[i] = arr[lo:i + 1].mean()
    return out


# ---------------------------------------------------------------------------
# Figure 1: Math E1 Overview + Gemma-4 Blind Judge Signal AUROC Comparison
# ---------------------------------------------------------------------------
def make_fig1(root: Path, out_dirs: list[Path]):
    e1 = json.loads((root / "results/math/e1_summary.json").read_text())["e1"]
    judge = json.loads((root / "results/math/e1_judge_summary.json").read_text())

    deltas = []
    for p in sorted((root / "runs/math").glob("e1_labeled_shard*.jsonl")):
        with open(p) as f:
            for l in f:
                for r in json.loads(l)["rollouts"]:
                    deltas.extend(e["delta"] for e in r["episodes"])
    deltas = np.asarray(deltas, float)
    kc = e1["kind_counts"]
    tot = sum(kc.values())
    lim = 6.0
    outside = float(np.mean(np.abs(deltas) > lim)) * 100.0

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(12.6, 10.6))
        # Explicit decoupled layout so Panel A spans full width and Panels B & C get wide data areas
        axA = fig.add_axes([0.08, 0.58, 0.89, 0.285])
        axB = fig.add_axes([0.23, 0.085, 0.27, 0.365])
        axC = fig.add_axes([0.70, 0.085, 0.27, 0.365])

        # Panel A: delta distribution
        edges = np.linspace(-lim, lim, 61)
        counts, _ = np.histogram(deltas[(deltas >= -lim) & (deltas <= lim)], bins=edges)
        ctrs = 0.5 * (edges[:-1] + edges[1:])
        cols = [HARM if c < -0.25 else (GOOD if c > 0.25 else IDLE) for c in ctrs]
        axA.bar(ctrs, counts, width=(edges[1] - edges[0]) * 0.90, color=cols, ec="none", zorder=2)
        axA.axvline(-0.25, color=INK2, lw=1.1, zorder=3)
        axA.axvline(0.25, color=INK2, lw=1.1, zorder=3)
        axA.set_xlim(-lim, lim)
        ymax = counts.max() * 1.18
        axA.set_ylim(0, ymax)
        axA.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _m(f"{v:.0f}")))
        axA.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        axA.set_xlabel("Post-hoc gold log-odds shift  Δ  (truncated at ±6)")
        axA.set_ylabel("Episodes")
        _clean(axA, "y")
        _title(axA, "A  Post-hoc Δ across 24,095 Math E1 episodes (500 questions × 8)",
               f"Frozen Qwen3-4B (MATH L1–L5, 2,048 tok); {outside:.1f}% outside ±6; "
               f"{e1['online_signals']['redundant_recheck_rate']*100:.1f}% keep identical forced answer")

        _swatch_label(axA, (-3.6, ymax * 0.72), HARM, "Harmful  (Δ < −0.25)",
                      f"{kc['harmful']:,}  ({kc['harmful']/tot*100:.1f}%)", align=(0.5, 0.5))
        _swatch_label(axA, (0.0, counts.max() * 0.92), IDLE, "Idle  (|Δ| ≤ 0.25)",
                      f"{kc['idle']:,}  ({kc['idle']/tot*100:.1f}%)",
                      xybox=(2.5, ymax * 0.86), align=(0, 0.5))
        _swatch_label(axA, (3.4, ymax * 0.54), GOOD, "Good  (Δ > +0.25)",
                      f"{kc['good']:,}  ({kc['good']/tot*100:.1f}%)", align=(0.5, 0.5))

        # Panel B: Blind Gemma-4-31B-it Judge AUROC comparison
        au = judge["signal_aurocs"]
        sigs = [
            ("pre_seq_entropy", "Pre-seq entropy (online)", GOOD, False),
            ("pre_first_entropy", "Pre-1st entropy (E)", VIOLET, True),
            ("neg_pre_seq_conf", "1 − pre-seq conf (online)", GOOD, False),
            ("not_redundant_recheck", "Answer changed (0-param)", GOOD, False),
            ("self_cert_first_delta", "Self-certainty Δ (online)", GOOD, False),
            ("onset_entropy", "Marker-onset entropy", IDLE, False),
            ("static_cpmi_delta", "Static CPMI (post-hoc)", HARM, False),
            ("delta (exact_complement)", "Exact-comp Δ (post-hoc C)", HARM, True),
        ]
        ys = np.arange(len(sigs))[::-1] + 1
        axB.axvline(0.50, color=AXIS, lw=1.4, zorder=1)
        axB.text(0.50, len(sigs) + 0.58, "chance 0.50", ha="center", va="bottom", fontsize=11, color=INK2)
        for y, (key, lbl, col, bold) in zip(ys, sigs):
            val = au[key]["auroc_good_vs_bad"]
            axB.plot([0.50, val], [y, y], color=col, lw=3.2, solid_capstyle="round", zorder=2)
            axB.plot(val, y, "o", ms=10.0, color=col, mec="white", mew=1.8, zorder=3)
            dx = 9 if val >= 0.50 else -9
            ha = "left" if val >= 0.50 else "right"
            axB.annotate(_r3(val), (val, y), xytext=(dx, 0), textcoords="offset points",
                         ha=ha, va="center", fontsize=11.8, fontweight=("bold" if bold else "normal"), color=INK)
        axB.set_yticks(ys, [lbl for _, lbl, _, _ in sigs])
        axB.set_xlim(0.32, 0.78)
        axB.set_xticks([0.40, 0.50, 0.60, 0.70])
        axB.set_ylim(0.3, len(sigs) + 0.9)
        axB.set_xlabel("AUROC (judge GOOD vs non-GOOD)")
        _clean(axB, "x")
        _title(axB, "B  Blind Gemma-4-31B judge AUROC", "100 distinct Qs (24 GOOD / 74 IDLE / 2 HARM)")

        # Panel C: Judge GOOD rate by predicted class (Online vs Post-hoc)
        rr = judge["redundant_recheck_zero_param"]
        d25 = judge["delta_by_tau"]["0.25"]["by_kind_judge_good_rate"]
        bars = [
            ("Changed (online, n=9)", rr["judge_good_rate_if_non_redundant"] * 100, GOOD),
            ("Redundant (online, n=91)", rr["judge_good_rate_if_redundant"] * 100, IDLE),
            ("Δ > +0.25 (Good, n=40)", d25["good"] * 100, HARM),
            ("|Δ| ≤ 0.25 (Idle, n=30)", d25["idle"] * 100, IDLE),
            ("Δ < −0.25 (Harm, n=30)", d25["harmful"] * 100, HARM),
        ]
        y_c = [5.2, 4.2, 2.7, 1.8, 0.9]
        axC.axhline(3.45, color=GRID, lw=1.2)
        for y, (lbl, val, col) in zip(y_c, bars):
            axC.barh(y, val, height=0.56, color=col, ec="none", zorder=2)
            axC.annotate(f"{_r1(val)}%", (val, y), xytext=(7, 0), textcoords="offset points",
                         ha="left", va="center", fontsize=11.8, color=INK)
        axC.axvline(24.0, color=AXIS, lw=1.3, zorder=1)
        axC.text(24.0, 5.72, "base rate 24%", ha="center", va="bottom", fontsize=11, color=INK2)
        axC.set_yticks(y_c, [b[0] for b in bars])
        axC.set_xlim(0, 86)
        axC.set_xticks([0, 20, 40, 60, 80])
        axC.set_ylim(0.2, 6.0)
        axC.set_xlabel("Judge-labeled GOOD rate (%)")
        _clean(axC, "x")
        _title(axC, "C  Calibration to blind judge", "Online 3.4× lift (79% agr); post-hoc inverted (54%)")

        fig.text(0.02, 0.98, "Math E1 · Generation-time signals beat post-hoc Δ on blind judge validation",
                 ha="left", va="top", fontsize=15.5, fontweight="bold", color=INK)
        fig.text(0.02, 0.015, "Gemma-4-31B-it judged 100 stratified episodes from 100 distinct MATH train questions "
                 "without seeing scores. Post-hoc Δ fails near P ≈ 1 logit noise (κ = −0.03).",
                 ha="left", va="bottom", fontsize=11.5, color=INK2)
        for d in out_dirs:
            d.mkdir(parents=True, exist_ok=True)
            fig.savefig(d / "01_math_e1_judge_auroc.png", bbox_inches="tight", pad_inches=0.22, facecolor="white")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Fresh OOS E2 Continuation Ablation (TriviaQA vs Math)
# ---------------------------------------------------------------------------
def make_fig2(root: Path, out_dirs: list[Path]):
    tqa = json.loads((root / "results/e2_fresh300_summary.json").read_text())
    m_e2 = json.loads((root / "results/math/phase1_gate_summary.json").read_text())["e2"]
    mp = m_e2["posthoc_delta"]
    mo = m_e2["online_e2_rules"]["low_pre_first_entropy@0.165"]

    rows = [
        # (y, label, mean_acc, lo_acc, hi_acc, col, hollow, len_tuple_or_None)
        (10.0, "TriviaQA · Good (Δ > 0.25)", tqa["good"]["mc_delta"]["mean"]*100, tqa["good"]["mc_delta"]["ci95"][0]*100, tqa["good"]["mc_delta"]["ci95"][1]*100, GOOD, False,
         (tqa["good"]["len_delta"]["mean"], tqa["good"]["len_delta"]["ci95"][0], tqa["good"]["len_delta"]["ci95"][1])),
        (9.2,  "TriviaQA · Bad (Δ ≤ 0.25)",  tqa["bad"]["mc_delta"]["mean"]*100,  tqa["bad"]["mc_delta"]["ci95"][0]*100,  tqa["bad"]["mc_delta"]["ci95"][1]*100,  HARM, False,
         (tqa["bad"]["len_delta"]["mean"],  tqa["bad"]["len_delta"]["ci95"][0],  tqa["bad"]["len_delta"]["ci95"][1])),
        (8.4,  "TriviaQA · Good − Bad",      tqa["good_minus_bad_mc_delta"]["diff"]*100, tqa["good_minus_bad_mc_delta"]["ci95"][0]*100, tqa["good_minus_bad_mc_delta"]["ci95"][1]*100, INK, True, None),

        (6.8,  "MATH · Post-hoc Good (Δ > 0.25)", mp["good"]["mc_delta"]["mean"]*100, mp["good"]["mc_delta"]["ci95"][0]*100, mp["good"]["mc_delta"]["ci95"][1]*100, GOOD, False,
         (mp["good"]["len_delta"]["mean"], mp["good"]["len_delta"]["ci95"][0], mp["good"]["len_delta"]["ci95"][1])),
        (6.0,  "MATH · Post-hoc Bad (Δ ≤ 0.25)",  mp["bad"]["mc_delta"]["mean"]*100,  mp["bad"]["mc_delta"]["ci95"][0]*100,  mp["bad"]["mc_delta"]["ci95"][1]*100,  HARM, False,
         (mp["bad"]["len_delta"]["mean"],  mp["bad"]["len_delta"]["ci95"][0],  mp["bad"]["len_delta"]["ci95"][1])),
        (5.2,  "MATH · Post-hoc Good − Bad",      mp["good_minus_bad_mc_delta"]["diff"]*100, mp["good_minus_bad_mc_delta"]["ci95"][0]*100, mp["good_minus_bad_mc_delta"]["ci95"][1]*100, INK, True, None),

        (3.6,  "MATH · Online High-ent (2,048 cap)", mo["good_mc_cap"]["mean"]*100, mo["good_mc_cap"]["ci95"][0]*100, mo["good_mc_cap"]["ci95"][1]*100, VIOLET, False,
         (mo["good_len"]["mean"], mo["good_len"]["ci95"][0], mo["good_len"]["ci95"][1])),
        (2.8,  "MATH · Online Low-ent (2,048 cap)",  mo["bad_mc_cap"]["mean"]*100,  mo["bad_mc_cap"]["ci95"][0]*100,  mo["bad_mc_cap"]["ci95"][1]*100,  IDLE, False,
         (mo["bad_len"]["mean"],  mo["bad_len"]["ci95"][0],  mo["bad_len"]["ci95"][1])),
        (2.0,  "MATH · Online High − Low (cap)",     mo["good_minus_bad_mc_cap"]["diff"]*100, mo["good_minus_bad_mc_cap"]["ci95"][0]*100, mo["good_minus_bad_mc_cap"]["ci95"][1]*100, INK, True, None),
    ]
    seps = [7.6, 4.4]

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11.8, 7.2), layout="constrained")
        fig.get_layout_engine().set(wspace=0.11)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0])
        axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

        axA.axvline(0.0, color=AXIS, lw=1.4, zorder=1)
        axB.axvline(0.0, color=AXIS, lw=1.4, zorder=1)
        for y, lbl, m, lo, hi, col, hol, linfo in rows:
            _ci_row(axA, y, m, lo, hi, col, marker=("D" if hol else "o"), hollow=hol, ms=9.5)
            axA.text(9.0, y, f"{_s1(m)}%p", ha="right", va="center",
                     fontsize=11.8, fontweight=("bold" if hol else "normal"), color=INK)
            if linfo is not None:
                lm, llo, lhi = linfo
                _ci_row(axB, y, lm, llo, lhi, col, ms=9.5)
                axB.text(78.0, y, _s1(lm), ha="right", va="center", fontsize=11.8, color=INK)

        for ax in (axA, axB):
            for s in seps:
                ax.axhline(s, color=GRID, lw=1.2)
            ax.set_ylim(1.3, 10.7)
            _clean(ax, "x")

        axA.set_yticks([r[0] for r in rows], [r[1] for r in rows])
        axB.set_yticks([r[0] for r in rows], [""] * len(rows))
        axA.set_xlim(-4.8, 9.4)
        axA.set_xticks([-4, -2, 0, 2, 4])
        axA.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _m(f"{v:+.0f}" if v != 0 else "0")))
        axA.set_xlabel("Accuracy change, keep − delete (%p)")
        _title(axA, "A  Accuracy Δ (keep − delete)", "All 95% CIs cross 0 (p = 0.53 / 0.07 / 0.19)")

        axB.set_xlim(-15, 81)
        axB.set_xticks([-10, 0, 20, 40, 60])
        axB.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _m(f"{v:+.0f}" if v != 0 else "0")))
        axB.set_xlabel("Length change (tokens)")
        _title(axB, "B  Length Δ (keep − delete)", "Math adds ~+28 tok vs ~+9 tok in TriviaQA")

        fig.suptitle("Fresh OOS E2 · Single-retraction accuracy effects are weak in both tasks; math pays 3× token tax",
                     x=0.0, ha="left", fontsize=15.0, fontweight="bold", color=INK)
        fig.text(0.0, -0.01, "Each block = 300 strictly out-of-sample episodes × 8 continuations (question-cluster bootstrap 95% CI). "
                 "Unchanged fraction: TriviaQA 78.7%, MATH 74.7%.",
                 ha="left", va="top", fontsize=11.8, color=INK2)
        for d in out_dirs:
            d.mkdir(parents=True, exist_ok=True)
            fig.savefig(d / "02_math_e2_vs_triviaqa.png", bbox_inches="tight", pad_inches=0.22, facecolor="white")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Math E3 Headline (All 10 Runs + High-Ent Share + Budget Curve + Penalty Audit)
# ---------------------------------------------------------------------------
def make_fig3(root: Path, out_dirs: list[Path]):
    e3 = json.loads((root / "results/math/e3_final_summary.json").read_text())
    b4 = json.loads((root / "results/math/e3_eval4096_summary.json").read_text())
    b8_path = root / "results/math/e3_eval8192_summary.json"
    b8 = json.loads(b8_path.read_text()) if b8_path.exists() else None
    audit = json.loads((root / "results/math/e3_training_audit.json").read_text())
    runs = e3["runs"]

    order = [
        ("a_outcome", "A  Outcome (s0)", INK, False),
        ("a_outcome_s1", "A  Outcome (s1)", INK, False),
        ("b_penalize_all", "B  Penalize all", ORANGE, False),
        ("c_penalize_bad", "C  Post-hoc bad Δ", AQUA, False),
        ("c_random", "C-random (s0, ctrl)", AQUA, True),
        ("c_random_s1", "C-random (s1, ctrl)", AQUA, True),
        ("e_online_low_ent", "E  Online low-ent (s0)", VIOLET, False),
        ("e_online_low_ent_s1", "E  Online low-ent (s1)", VIOLET, False),
        ("e_random", "E-random (ctrl)", VIOLET, True),
        ("base", "Base (no RL)", IDLE, False),
    ]
    order = [o for o in order if o[0] in runs]
    ys = [10.6, 9.8, 8.4, 7.0, 6.2, 5.4, 4.0, 3.2, 2.4, 1.0][:len(order)]
    seps = [9.1, 7.7, 4.7, 1.7]
    a_mean = 0.5 * (runs["a_outcome"]["acc"]["mean"] + runs["a_outcome_s1"]["acc"]["mean"]) * 100.0
    a_he = 0.5 * (runs["a_outcome"]["high_ent_share_of_episodes"] + runs["a_outcome_s1"]["high_ent_share_of_episodes"]) * 100.0

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(12.8, 11.4))
        axA = fig.add_axes([0.18, 0.545, 0.37, 0.355])
        axB = fig.add_axes([0.60, 0.545, 0.37, 0.355])
        axC = fig.add_axes([0.08, 0.09, 0.40, 0.34])
        axD = fig.add_axes([0.61, 0.09, 0.36, 0.34])

        # Panel A: MATH-500 2,048 accuracy
        for y, (k, lbl, col, hol) in zip(ys, order):
            a = runs[k]["acc"]
            _ci_row(axA, y, a["mean"] * 100, a["ci95"][0] * 100, a["ci95"][1] * 100, col, hollow=hol, ms=9.5)
            axA.text(85.2, y, _r1(a["mean"] * 100) + "%", ha="right", va="center", fontsize=11.8, color=INK)
        axA.axvline(a_mean, color=AXIS, lw=1.4, zorder=1)
        axA.text(a_mean, 11.25, f"A mean {_r1(a_mean)}%", ha="center", va="bottom", fontsize=11.2, color=INK2)
        axA.set_xlim(50, 86.0)
        axA.set_xticks([50, 55, 60, 65, 70, 75])
        axA.set_xlabel("MATH-500 accuracy at 2,048 tokens (%)")
        _title(axA, "A  MATH-500 accuracy (2,048 tok, step 250)", "Every penalty beats A (+4.7 to +8.3%p); B wins")

        # Panel B: High-entropy retraction share (same rows)
        for y, (k, lbl, col, hol) in zip(ys, order):
            s = runs[k]["high_ent_share_of_episodes"] * 100
            lo, hi = runs[k]["high_ent_share_ci95"][0] * 100, runs[k]["high_ent_share_ci95"][1] * 100
            _ci_row(axB, y, s, lo, hi, col, hollow=hol, ms=9.0)
            axB.text(56.5, y, _r1(s) + "%", ha="right", va="center", fontsize=11.8, color=INK)
        axB.axvline(a_he, color=AXIS, lw=1.4, zorder=1)
        axB.text(a_he, 11.25, f"A {_r1(a_he)}%", ha="center", va="bottom", fontsize=11.2, color=INK2)
        axB.set_xlim(33, 57.2)
        axB.set_xticks([35, 40, 45, 50])
        axB.set_xlabel("High-entropy share of retractions (%)")
        _title(axB, "B  Online selectivity (same rows)", "E raises high-ent share (+4.4%p vs A, +2.6%p vs E-rand)")

        for ax in (axA, axB):
            for s in seps:
                ax.axhline(s, color=GRID, lw=1.0)
            ax.set_ylim(0.3, 11.9)
            _clean(ax, "x")
        axA.set_yticks(ys, [lbl for _, lbl, _, _ in order])
        axB.set_yticks(ys, [""] * len(order))

        # Panel C: Accuracy vs Token Budget relaxation (2,048 -> 4,096 -> 8,192)
        budgets = [(2048, runs), (4096, b4["runs"])]
        if b8 is not None and len(b8.get("runs", {})) >= 4:
            budgets.append((8192, b8["runs"]))
        series_c = [
            (["b_penalize_all"], "B (all)", ORANGE, False, "o"),
            (["e_online_low_ent", "e_online_low_ent_s1"], "E (2-seed)", VIOLET, False, "^"),
            (["c_random", "c_random_s1"], "C-rand (2-seed)", AQUA, True, "s"),
            (["c_penalize_bad"], "C (Δ)", AQUA, False, "D"),
            (["a_outcome", "a_outcome_s1"], "A (2-seed)", INK, False, "o"),
            (["base"], "Base", IDLE, False, "o"),
        ]
        xs_idx = np.arange(len(budgets))
        end_pts = []
        for keys, lbl, col, hol, mk in series_c:
            xs_p, ys_p = [], []
            for xi, (_, rmap) in enumerate(budgets):
                avail = [rmap[k]["acc"]["mean"] * 100.0 for k in keys if k in rmap]
                if avail:
                    xs_p.append(xi)
                    ys_p.append(float(np.mean(avail)))
            if not xs_p:
                continue
            axC.plot(xs_p, ys_p, color=col, lw=(2.4 if not hol else 1.8), alpha=(0.95 if not hol else 0.85), zorder=2)
            for xv, yv in zip(xs_p, ys_p):
                if hol:
                    axC.plot(xv, yv, mk, ms=9.0, mfc="white", mec=col, mew=2.1, zorder=3)
                else:
                    axC.plot(xv, yv, mk, ms=9.5, color=col, mec="white", mew=1.6, zorder=3)
            if xs_p[-1] == xs_idx[-1]:
                end_pts.append((ys_p[-1], lbl, col))
        end_pts.sort(reverse=True)
        placed = []
        min_gap = 2.85
        for val, lbl, col in end_pts:
            y_lbl = val
            if placed and y_lbl > placed[-1] - min_gap:
                y_lbl = placed[-1] - min_gap
            placed.append(y_lbl)
            axC.plot([xs_idx[-1] + 0.04, xs_idx[-1] + 0.20], [val, y_lbl], color=AXIS, lw=0.9, zorder=1)
            axC.text(xs_idx[-1] + 0.23, y_lbl, f"{lbl}  {_r1(val)}%",
                     ha="left", va="center", fontsize=10.8, color=INK, zorder=4)
        axC.set_xticks(xs_idx, [f"{b:,}" for b, _ in budgets])
        axC.set_xlim(-0.18, xs_idx[-1] + 1.28)
        axC.set_ylim(53, 93.5)
        axC.set_xlabel("Max generation budget (tokens)")
        axC.set_ylabel("MATH-500 accuracy (%)")
        _clean(axC, "y")
        _title(axC, "C  Budget relaxation (2,048 → 8,192)", "B leads across all 3 budgets (90.0% at 8,192)")

        # Panel D: Training penalty landing rate (Correct vs Wrong/Truncated rollouts)
        aud_rows = [
            ("b_penalize_all", "B (all)", ORANGE, False),
            ("c_penalize_bad", "C (post-hoc Δ)", AQUA, False),
            ("c_random", "C-random", AQUA, True),
            ("e_online_low_ent", "E (online ent)", VIOLET, False),
            ("e_random", "E-random", VIOLET, True),
        ]
        yd = np.arange(len(aud_rows))[::-1] + 1.3
        for y, (k, lbl, col, hol) in zip(yd, aud_rows):
            if k not in audit:
                continue
            pc = audit[k]["pen_rate_correct_rollouts"] * 100.0
            pw = audit[k]["pen_rate_wrong_rollouts"] * 100.0
            axD.plot([pw, pc], [y, y], color=col, lw=3.2, zorder=2)
            axD.plot(pw, y, "s", ms=9.5, mfc=("white" if hol else col), mec=col, mew=2.0, zorder=3)
            axD.plot(pc, y, "o", ms=10.0, mfc=("white" if hol else col), mec=col, mew=2.0, zorder=3)
            if abs(pc - pw) > 8:
                axD.annotate(f"{_r1(pw)}%", (pw, y), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", fontsize=11.0, color=INK)
                axD.annotate(f"{_r1(pc)}%", (pc, y), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=11.0, color=INK)
            else:
                axD.annotate(f"{_r1(pw)}% / {_r1(pc)}%", (max(pw, pc), y), xytext=(10, 0), textcoords="offset points", ha="left", va="center", fontsize=11.0, color=INK)
        axD.plot([], [], "s", ms=8, color=INK, label="Wrong / truncated rollouts")
        axD.plot([], [], "o", ms=8.5, color=INK, label="Correct rollouts")
        axD.legend(loc="lower left", fontsize=11.0, ncol=1, handletextpad=0.4, borderaxespad=0.1)
        axD.set_yticks(yd, [lbl for _, lbl, _, _ in aud_rows])
        axD.set_xlim(18, 134)
        axD.set_xticks([20, 40, 60, 80, 100])
        axD.set_ylim(0.1, len(aud_rows) + 1.0)
        axD.set_xlabel("Share of retractions penalized during RL (%)")
        _clean(axD, "x")
        _title(axD, "D  Where penalties landed in training", "E spared 61% of wrong/trunc retractions vs B 0%")

        fig.text(0.02, 0.98, "Math E3 · Retraction suppression boosts MATH-500, but unselective B beats selective C and E",
                 ha="left", va="top", fontsize=15.0, fontweight="bold", color=INK)
        fig.text(0.02, 0.015, "Test: MATH-500 (500 questions × 4 rollouts, step 250). Hollow markers = batch-matched random controls. "
                 "CIs are question-cluster bootstrap (2,000×) and exclude training-seed variance (E seeds differ by 1.6%p, C-random by 1.4%p).",
                 ha="left", va="bottom", fontsize=11.3, color=INK2)
        for d in out_dirs:
            d.mkdir(parents=True, exist_ok=True)
            fig.savefig(d / "03_math_e3_headline.png", bbox_inches="tight", pad_inches=0.22, facecolor="white")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Math E3 250-Step Training Curves
# ---------------------------------------------------------------------------
def make_fig4(root: Path, out_dirs: list[Path]):
    conds = [
        ("a_outcome", "A  Outcome", INK, False),
        ("b_penalize_all", "B  Penalize all", ORANGE, False),
        ("c_penalize_bad", "C  Post-hoc Δ", AQUA, False),
        ("c_random", "C-random (ctrl)", AQUA, True),
        ("e_online_low_ent", "E  Online low-ent", VIOLET, False),
        ("e_random", "E-random (ctrl)", VIOLET, True),
    ]
    data = {}
    for folder, lbl, col, is_ctrl in conds:
        lp = root / "runs/math/e3" / folder / "train_log.jsonl"
        rows = [json.loads(l) for l in open(lp) if l.strip()]
        data[folder] = {
            "lbl": lbl, "col": col, "ctrl": is_ctrl,
            "step": [r["step"] for r in rows],
            "acc": [r["acc"] * 100.0 for r in rows],
            "len": [r["len"] for r in rows],
            "ep": [r.get("episodes_uncapped_per_rollout", r["episodes_per_rollout"]) for r in rows],
            "kl": [r["kl"] for r in rows],
        }

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11.2, 8.8), layout="constrained")
        fig.get_layout_engine().set(wspace=0.07, hspace=0.10)
        gs = fig.add_gridspec(2, 2)
        panels = [
            (fig.add_subplot(gs[0, 0]), "acc", "A  Training accuracy (%)", "20-step moving average (8q × 8 per step)", (52, 80)),
            (fig.add_subplot(gs[0, 1]), "len", "B  Mean response length (tokens)", "All penalty conditions shorten traces by step 80", (1050, 1520)),
            (fig.add_subplot(gs[1, 0]), "ep", "C  Uncapped retractions per rollout", "B drops 7.0 → 1.5; C/E/random drop to ~2.8", (0.5, 7.6)),
            (fig.add_subplot(gs[1, 1]), "kl", "D  KL divergence from frozen base", "Stable throughout 250 steps (no collapse; max < 0.16)", (0.0, 0.16)),
        ]
        for ax, key, ttl, sub, ylim in panels:
            for folder, lbl, col, is_ctrl in conds:
                d = data[folder]
                y = smooth(d[key], 20)
                lw = 1.6 if is_ctrl else 2.5
                alpha = 0.55 if is_ctrl else 0.95
                ax.plot(d["step"], y, color=col, lw=lw, alpha=alpha, label=lbl, zorder=(2 if is_ctrl else 3))
                # End marker: hollow for control, solid for main
                if is_ctrl:
                    ax.plot(d["step"][-1], y[-1], "o", ms=6.5, mfc="white", mec=col, mew=1.8, zorder=4)
                else:
                    ax.plot(d["step"][-1], y[-1], "o", ms=7.0, color=col, mec="white", mew=1.4, zorder=4)
            ax.set_xlim(1, 258)
            ax.set_ylim(*ylim)
            ax.set_xlabel("GRPO step")
            _clean(ax, "y")
            _title(ax, ttl, sub)

        panels[2][0].legend(loc="lower left", fontsize=11.2, ncol=2, handlelength=1.6, columnspacing=0.9, borderaxespad=0.1)
        fig.suptitle("Math E3 · Training trajectories across 250 GRPO steps (Qwen3-4B LoRA, seed 0)",
                     x=0.0, ha="left", fontsize=15.0, fontweight="bold", color=INK)
        fig.text(0.0, -0.01, "Thick solid curves = primary conditions (A, B, C, E); thin lighter curves with hollow end-dots = batch-matched random controls.",
                 ha="left", va="top", fontsize=11.8, color=INK2)
        for d in out_dirs:
            d.mkdir(parents=True, exist_ok=True)
            fig.savefig(d / "04_math_e3_training_curves.png", bbox_inches="tight", pad_inches=0.22, facecolor="white")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Part 1 (TriviaQA) vs Part 2 (MATH-500) Integrated Reversal Synthesis
# ---------------------------------------------------------------------------
def make_fig5(root: Path, out_dirs: list[Path]):
    tqa = json.loads((root / "results/e3_diagnostics_summary.json").read_text())["all_vs_a"]["runs"]
    m2 = json.loads((root / "results/math/e3_final_summary.json").read_text())["runs"]
    m4 = json.loads((root / "results/math/e3_eval4096_summary.json").read_text())["runs"]

    tqa_a = 0.5 * (tqa["a_outcome"]["acc"]["mean"] + tqa["a_outcome_s1"]["acc"]["mean"]) * 100.0
    m2_a = 0.5 * (m2["a_outcome"]["acc"]["mean"] + m2["a_outcome_s1"]["acc"]["mean"]) * 100.0
    m4_a = 0.5 * (m4["a_outcome"]["acc"]["mean"] + m4["a_outcome_s1"]["acc"]["mean"]) * 100.0

    # Penalty dose (% of scored retractions penalized in steps 1-60)
    # TriviaQA: A=0, D/D-shuf ~ signed zero-mean (omitted or shown at x=0?), B=100, C=63, C-rand=63
    tqa_pts = [
        ("A (2-seed)", 0.0, 0.0, INK, False, (10, 4), "left"),
        ("C-random", 63.0, tqa["c_random"]["acc"]["mean"]*100 - tqa_a, AQUA, True, (-12, -2), "right"),
        ("C (post-hoc Δ)", 63.0, tqa["c_penalize_bad"]["acc"]["mean"]*100 - tqa_a, AQUA, False, (12, -2), "left"),
        ("B (penalize all)", 100.0, tqa["b_penalize_all"]["acc"]["mean"]*100 - tqa_a, ORANGE, False, (-8, 22), "right"),
    ]

    c_rand_m2 = 0.5 * (m2["c_random"]["acc"]["mean"] + m2["c_random_s1"]["acc"]["mean"]) * 100.0 if "c_random_s1" in m2 else m2["c_random"]["acc"]["mean"] * 100.0
    e_m2 = 0.5 * (m2["e_online_low_ent"]["acc"]["mean"] + m2["e_online_low_ent_s1"]["acc"]["mean"]) * 100.0
    math_pts_2048 = [
        ("A (2-seed)", 0.0, 0.0, INK, False, (10, -4), "left"),
        ("C (post-hoc Δ)", 58.8, m2["c_penalize_bad"]["acc"]["mean"]*100 - m2_a, AQUA, False, (-12, -14), "right"),
        ("E (online, 2-seed)", 60.5, e_m2 - m2_a, VIOLET, False, (12, -12), "left"),
        ("E-random", 60.2, m2["e_random"]["acc"]["mean"]*100 - m2_a, VIOLET, True, (12, 8), "left"),
        ("C-random (2-seed)", 59.0, c_rand_m2 - m2_a, AQUA, True, (-12, 14), "right"),
        ("B (penalize all)", 100.0, m2["b_penalize_all"]["acc"]["mean"]*100 - m2_a, ORANGE, False, (-12, 12), "right"),
    ]

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11.4, 5.8), layout="constrained")
        fig.get_layout_engine().set(wspace=0.08)
        gs = fig.add_gridspec(1, 2)
        axA = fig.add_subplot(gs[0, 0])
        axB = fig.add_subplot(gs[0, 1], sharey=axA)

        # Panel A: TriviaQA
        axA.axhline(0.0, color=AXIS, lw=1.4, zorder=1)
        # Trend line A -> C-random -> B
        axA.plot([0, 63, 100], [0.0, tqa["c_random"]["acc"]["mean"]*100 - tqa_a, tqa["b_penalize_all"]["acc"]["mean"]*100 - tqa_a],
                 color=GRID, lw=2.4, zorder=1)
        for lbl, x, y, col, hol, (dx, dy), ha in tqa_pts:
            if hol:
                axA.plot(x, y, "o", ms=11.5, mfc="white", mec=col, mew=2.6, zorder=3)
            else:
                axA.plot(x, y, "o", ms=12.0, color=col, mec="white", mew=2.0, zorder=3)
            axA.annotate(f"{lbl}\n{_s1(y)}%p", (x, y), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=11.5, color=INK)
        axA.set_xlim(-10, 114)
        axA.set_xticks([0, 25, 50, 75, 100])
        axA.set_ylim(-7.5, 10.5)
        axA.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _m(f"{v:+.0f}" if v != 0 else "0")))
        axA.set_xlabel("Share of retractions penalized (%)")
        axA.set_ylabel("Test accuracy vs outcome-only A (%p)")
        _clean(axA, "y")
        _title(axA, "A  Part 1: TriviaQA (factual recall)", f"A mean {_r1(tqa_a)}%; every penalty hurts, C < C-random")

        # Panel B: MATH-500 (2,048 primary + small 4,096 B/E/C-rand reference annotation)
        axB.axhline(0.0, color=AXIS, lw=1.4, zorder=1)
        axB.plot([0, 59.0, 100], [0.0, c_rand_m2 - m2_a, m2["b_penalize_all"]["acc"]["mean"]*100 - m2_a],
                 color=GRID, lw=2.4, zorder=1)
        for lbl, x, y, col, hol, (dx, dy), ha in math_pts_2048:
            if hol:
                axB.plot(x, y, "o", ms=11.5, mfc="white", mec=col, mew=2.6, zorder=3)
            else:
                axB.plot(x, y, "o", ms=12.0, color=col, mec="white", mew=2.0, zorder=3)
            axB.annotate(f"{lbl}  {_s1(y)}%p", (x, y), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=11.2, color=INK)
        # Compact callout for 4,096 and 8,192 budgets
        b4_diff = m4["b_penalize_all"]["acc"]["mean"]*100 - m4_a
        e4_mean = 0.5 * (m4["e_online_low_ent"]["acc"]["mean"] + m4["e_online_low_ent_s1"]["acc"]["mean"]) * 100.0 - m4_a
        b8_path = root / "results/math/e3_eval8192_summary.json"
        box_lines = [f"4,096 tok (A {_r1(m4_a)}%): B {_s1(b4_diff)}%p, E {_s1(e4_mean)}%p"]
        if b8_path.exists():
            m8 = json.loads(b8_path.read_text())["runs"]
            if "a_outcome_s1" in m8 and "e_online_low_ent_s1" in m8:
                m8_a = 0.5 * (m8["a_outcome"]["acc"]["mean"] + m8["a_outcome_s1"]["acc"]["mean"]) * 100.0
                e8_m = 0.5 * (m8["e_online_low_ent"]["acc"]["mean"] + m8["e_online_low_ent_s1"]["acc"]["mean"]) * 100.0 - m8_a
            else:
                m8_a = m8["a_outcome"]["acc"]["mean"] * 100.0
                e8_m = m8["e_online_low_ent"]["acc"]["mean"] * 100.0 - m8_a
            b8_diff = m8["b_penalize_all"]["acc"]["mean"] * 100.0 - m8_a
            box_lines.append(f"8,192 tok (A {_r1(m8_a)}%): B {_s1(b8_diff)}%p, E {_s1(e8_m)}%p")
        axB.text(0.98, 0.06, "\n".join(box_lines),
                 transform=axB.transAxes, ha="right", va="bottom", fontsize=10.8, color=INK2,
                 bbox=dict(boxstyle="round,pad=0.38", fc="#f7f7f7", ec=GRID, lw=1.0))
        axB.set_xlim(-10, 114)
        axB.set_xticks([0, 25, 50, 75, 100])
        axB.tick_params(labelleft=False)
        axB.set_xlabel("Share of retractions penalized (%)")
        _clean(axB, "y")
        _title(axB, "B  Part 2: MATH-500 (multi-step reasoning)", f"A mean {_r1(m2_a)}%; every penalty helps, yet B > C/E ≈ rand")

        fig.suptitle("Integrated Synthesis · Task structure flips the sign of suppression, not the failure of selectivity",
                     x=0.0, ha="left", fontsize=15.0, fontweight="bold", color=INK)
        fig.text(0.0, -0.02, "Both studies use Qwen3-4B LoRA GRPO (250 steps, λ = 0.35, KL β = 0.04). Hollow markers = batch-matched random controls. "
                 "Gray connector traces unselective dose response (0% → ~60% random → 100% B).",
                 ha="left", va="top", fontsize=11.6, color=INK2)
        for d in out_dirs:
            d.mkdir(parents=True, exist_ok=True)
            fig.savefig(d / "05_triviaqa_vs_math_synthesis.png", bbox_inches="tight", pad_inches=0.22, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--figs", default="1,2,3,4,5")
    args = ap.parse_args()
    root = Path(args.root)
    out_dirs = [root / "results/math/figures", root / "results/math/notion_package"]
    want = {int(x) for x in args.figs.split(",") if x.strip()}
    makers = {
        1: lambda: make_fig1(root, out_dirs),
        2: lambda: make_fig2(root, out_dirs),
        3: lambda: make_fig3(root, out_dirs),
        4: lambda: make_fig4(root, out_dirs),
        5: lambda: make_fig5(root, out_dirs),
    }
    for k in sorted(want):
        makers[k]()
    print("Generated math figures:", sorted(want))
