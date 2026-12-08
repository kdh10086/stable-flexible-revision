"""Generate clean publication-style figures for E1, E2 (pure OOS), E1b (with uncapped density),
E3 primary conditions (A-D), and E3 diagnostic controls (C-random, D-shuffle, C-nomarker, 2-seed)."""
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


def make_fig3(results_dir: Path, fig_dir: Path):
    e1b = json.loads((results_dir / "e1b_summary.json").read_text())
    e1b_u = json.loads((results_dir / "e1b_uncapped_summary.json").read_text())
    steps = [0, 212, 424]
    keys = ["base", "step212", "step424"]
    runs = [e1b["runs"][k] for k in keys]
    uruns = [e1b_u["runs"][k] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # Panel A: Accuracy & Format OK
    ax = axes[0]
    acc = [r["acc"]["mean"] * 100 for r in runs]
    acc_err = [[(r["acc"]["mean"] - r["acc"]["ci95"][0]) * 100 for r in runs],
               [(r["acc"]["ci95"][1] - r["acc"]["mean"]) * 100 for r in runs]]
    fmt = [r["format_ok"]["mean"] * 100 for r in runs]
    ax.errorbar(steps, acc, yerr=acc_err, marker="o", lw=2, capsize=4, color="#2b6cb0", label="Test Accuracy (%)")
    ax.plot(steps, fmt, marker="s", lw=1.8, ls="--", color="#2e8b57", label="Format OK (%)")
    for s, a, hi in zip(steps, acc, acc_err[1]):
        ax.annotate(f"{a:.1f}%", (s, a + hi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.5)
    ax.set_xticks(steps); ax.set_ylim(45, 108)
    ax.set_xlabel("Cornell GRPO step")
    ax.set_ylabel("Rate (%)")
    ax.set_title("A. Accuracy Plateaus After Step 212")
    ax.legend(fontsize=8.3, frameon=False, loc="lower right")

    # Panel B: Good / Bad / Harmful per rollout (first-12 capped)
    ax = axes[1]
    good = [r["good_per_rollout"]["mean"] for r in runs]
    bad = [r["bad_per_rollout"]["mean"] for r in runs]
    harm = [r["harmful_per_rollout"]["mean"] for r in runs]
    bad_err = [[r["bad_per_rollout"]["mean"] - r["bad_per_rollout"]["ci95"][0] for r in runs],
               [r["bad_per_rollout"]["ci95"][1] - r["bad_per_rollout"]["mean"] for r in runs]]
    ax.errorbar(steps, bad, yerr=bad_err, marker="o", lw=2.2, capsize=4, color="#d64545", label="Bad (Δ≤0.25, cap 12)")
    ax.plot(steps, harm, marker="^", lw=1.8, ls=":", color="#8b0000", label="Harmful (Δ<-0.25)")
    ax.plot(steps, good, marker="s", lw=2.0, color="#2e8b57", label="Good (Δ>0.25, cap 12)")
    for s, b, hi in zip(steps, bad, bad_err[1]):
        ax.annotate(f"{b:.2f}", (s, b + hi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.5, color="#b02020")
    ax.set_xticks(steps); ax.set_ylim(1.5, 6.4)
    ax.set_xlabel("Cornell GRPO step")
    ax.set_ylabel("First-12 capped episodes / rollout")
    ax.set_title("B. Capped Good/Bad Breakdown (First 12)")
    ax.legend(fontsize=7.8, frameon=False, loc="upper left")

    # Panel C: Length drops while UNCAPPED retraction density doubles (1.86 -> 1.55 -> 3.65)
    ax = axes[2]
    toks = [r["mean_tokens"]["mean"] for r in runs]
    dens_u = [u["uncapped_density_per_100tok"] for u in uruns]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(steps, toks, marker="o", lw=2, color="#4a5568", label="Mean length (tokens)")
    l2 = ax2.plot(steps, dens_u, marker="D", lw=2.2, color="#c53030", label="Uncapped retractions / 100 tok")
    for s, d in zip(steps, dens_u):
        ax2.annotate(f"{d:.2f}", (s, d), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#c53030")
    ax.set_xticks(steps); ax.set_ylim(240, 580); ax2.set_ylim(1.0, 4.35)
    ax.set_xlabel("Cornell GRPO step")
    ax.set_ylabel("Mean response length (tokens)", color="#4a5568")
    ax2.set_ylabel("Uncapped retractions / 100 tokens", color="#c53030")
    ax.set_title("C. Uncapped Density: 1.86 → 1.55 → 3.65 (~2.0×)")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.8, frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_e1b_cornell.png", bbox_inches="tight")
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
    e3_eval_path = results_dir / "e3_eval_summary.json"
    conds = [
        ("a_outcome", "A: Outcome only", "#2b6cb0"),
        ("b_penalize_all", "B: Penalize all", "#d64545"),
        ("c_penalize_bad", "C: Penalize bad", "#2e8b57"),
        ("d_cpmi_offset", "D: Signed Δ offset", "#805ad5"),
    ]
    curves = {}
    for folder, label, color in conds:
        p = runs_dir / "e3" / folder / "train_log.jsonl"
        if not p.exists():
            continue
        logs = [json.loads(l) for l in open(p)]
        rdir = runs_dir / "e3" / folder / "rollouts"
        steps, acc, good, bad, toks = [], [], [], [], []
        for entry in logs:
            st = entry["step"]
            rf = rdir / f"step{st:04d}.jsonl"
            steps.append(st); acc.append(entry["acc"] * 100); toks.append(entry["len"])
            if rf.exists():
                recs = [json.loads(l) for l in open(rf)]
                g = sum(e["delta"] > tau for r in recs for e in r["episodes"]) / max(1, len(recs))
                b = sum(e["delta"] <= tau for r in recs for e in r["episodes"]) / max(1, len(recs))
                good.append(g); bad.append(b)
            else:
                good.append(entry["good_per_rollout"]); bad.append(entry["bad_per_rollout"])
        curves[folder] = (label, color, steps, acc, good, bad, toks)

    if not curves:
        return

    has_eval = e3_eval_path.exists()
    fig, axes = plt.subplots(2 if has_eval else 1, 3, figsize=(13.6, 7.3 if has_eval else 3.7))
    top = axes[0] if has_eval else axes

    for folder, (label, color, st, acc, g, b, toks) in curves.items():
        top[0].plot(st, smooth(acc, 20), lw=2, color=color, label=label)
        top[1].plot(st, smooth(b, 20), lw=2, color=color, label=label)
        top[2].plot(st, smooth(g, 20), lw=2, color=color, label=label)
    top[0].set_title("A. Train Rollout Accuracy (20-step MA)"); top[0].set_ylabel("Accuracy (%)"); top[0].set_xlabel("GRPO step")
    top[1].set_title(f"B. Bad Retractions / Rollout (Δ ≤ {tau})"); top[1].set_ylabel("Bad / rollout"); top[1].set_xlabel("GRPO step")
    top[2].set_title(f"C. Good Retractions / Rollout (Δ > {tau})"); top[2].set_ylabel("Good / rollout"); top[2].set_xlabel("GRPO step")
    top[0].legend(fontsize=8.3, frameon=False)

    if has_eval:
        ev = json.loads(e3_eval_path.read_text())["runs"]
        bot = axes[1]
        order = [
            ("base", "Base", "#718096"),
            ("a_outcome", "A\nOutcome", "#2b6cb0"),
            ("b_penalize_all", "B\nPen. All", "#d64545"),
            ("c_penalize_bad", "C\nPen. Bad", "#2e8b57"),
            ("d_cpmi_offset", "D\nSigned Δ", "#805ad5"),
        ]
        order = [o for o in order if o[0] in ev]
        xs = np.arange(len(order))
        a_acc = ev["a_outcome"]["acc"]["mean"] * 100.0
        for ax, metric, ylabel, title, scale, fmt in [
            (bot[0], "acc", "Test accuracy (%)", "D. Test Accuracy (Step 250, 1,000q × 4)", 100.0, "{:.1f}%"),
            (bot[1], "bad_per_rollout", "Bad / rollout", f"E. Test Bad Retractions (Δ ≤ {tau})", 1.0, "{:.2f}"),
            (bot[2], "good_per_rollout", "Good / rollout", f"F. Test Good Retractions (Δ > {tau})", 1.0, "{:.2f}"),
        ]:
            ms = [ev[k][metric]["mean"] * scale for k, _, _ in order]
            lo = [(ev[k][metric]["mean"] - ev[k][metric]["ci95"][0]) * scale for k, _, _ in order]
            hi = [(ev[k][metric]["ci95"][1] - ev[k][metric]["mean"]) * scale for k, _, _ in order]
            ymax = max(m + h for m, h in zip(ms, hi))
            ax.bar(xs, ms, yerr=[lo, hi], capsize=4, color=[c for _, _, c in order], width=0.56, alpha=0.9)
            if metric == "acc":
                ax.axhline(a_acc, color="#2b6cb0", ls="--", lw=1.1, alpha=0.75)
            for xi, m, hi_i in zip(xs, ms, hi):
                ax.text(xi, m + hi_i + ymax * 0.025, fmt.format(m), ha="center", va="bottom", fontsize=8.5)
            ax.set_ylim(0, ymax * 1.18)
            ax.set_ylabel(ylabel)
            ax.set_xticks(xs); ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=9)
            ax.set_title(title)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_e3_results.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5(results_dir: Path, fig_dir: Path):
    diag_path = results_dir / "e3_diagnostics_summary.json"
    if not diag_path.exists():
        return
    diag = json.loads(diag_path.read_text())
    runs = diag["all_vs_a"]["runs"]
    kl_info = diag["training_kl_and_offset"]

    order = [
        ("a_outcome", "A (s0)", "#2b6cb0"),
        ("a_outcome_s1", "A (s1)", "#63b3ed"),
        ("d_shuffle", "D-shuf", "#b794f4"),
        ("d_cpmi_offset", "D (s0)", "#805ad5"),
        ("d_cpmi_offset_s1", "D (s1)", "#6b46c1"),
        ("c_random", "C-rand", "#68d391"),
        ("b_penalize_all", "B: All", "#d64545"),
        ("c_penalize_bad", "C: Bad", "#2e8b57"),
        ("c_nomarker", "C-nomk", "#dd6b20"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    # Panel A: Test Accuracy across all 9 RL runs
    ax = axes[0]
    xs = np.arange(len(order))
    accs = [runs[k]["acc"]["mean"] * 100 for k, _, _ in order]
    lo = [(runs[k]["acc"]["mean"] - runs[k]["acc"]["ci95"][0]) * 100 for k, _, _ in order]
    hi = [(runs[k]["acc"]["ci95"][1] - runs[k]["acc"]["mean"]) * 100 for k, _, _ in order]
    a_mean = 0.5 * (runs["a_outcome"]["acc"]["mean"] + runs["a_outcome_s1"]["acc"]["mean"]) * 100
    ax.axhline(a_mean, color="#2b6cb0", ls="--", lw=1.1, alpha=0.75, label=f"A 2-seed mean ({a_mean:.1f}%)")
    ax.bar(xs, accs, yerr=[lo, hi], capsize=3, color=[c for _, _, c in order], width=0.64, alpha=0.92)
    for xi, m, h in zip(xs, accs, hi):
        ax.text(xi, m + h + 0.6, f"{m:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_ylim(38, 64)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in order], fontsize=8.0, rotation=28, ha="right")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("A. No Shaping Beats Outcome-Only A (1,000q × 4)")
    ax.legend(fontsize=8.0, frameon=False, loc="upper right")

    # Panel B: Good share (%) invariance
    ax = axes[1]
    shares = [runs[k]["good_share_of_episodes"] * 100 for k, _, _ in order]
    base_share = runs["base"]["good_share_of_episodes"] * 100
    ax.axhline(base_share, color="#718096", ls=":", lw=1.2, label=f"Base ({base_share:.1f}%)")
    ax.bar(xs, shares, color=[c for _, _, c in order], width=0.64, alpha=0.92)
    for xi, s in zip(xs, shares):
        ax.text(xi, s + 0.7, f"{s:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, 54)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in order], fontsize=8.0, rotation=28, ha="right")
    ax.set_ylabel("Good retraction share (%)")
    ax.set_title("B. Good Share Stays ~40% Across All Controls")
    ax.legend(fontsize=8.0, frameon=False, loc="upper right")

    # Panel C: Policy KL drift vs Test Accuracy
    ax = axes[2]
    kls = [kl_info[k]["last20_kl"] for k, _, _ in order]
    for (k, lbl, col), xk, ya in zip(order, kls, accs):
        ax.scatter(xk, ya, color=col, s=68, zorder=3, edgecolors="#222", linewidths=0.6)
    # Manual non-overlapping label offsets (in points)
    offsets = {
        "a_outcome": (6, 4),
        "a_outcome_s1": (-4, -13),
        "d_shuffle": (6, 4),
        "d_cpmi_offset_s1": (-6, -13),
        "d_cpmi_offset": (6, -3),
        "b_penalize_all": (-26, -13),
        "c_penalize_bad": (6, -5),
        "c_random": (6, 4),
        "c_nomarker": (-46, 7),
    }
    for (k, lbl, col), xk, ya in zip(order, kls, accs):
        dx, dy = offsets.get(k, (5, 4))
        ax.annotate(lbl, (xk, ya), textcoords="offset points", xytext=(dx, dy), fontsize=8.0)
    # Trendline
    z = np.polyfit(kls, accs, 1)
    xr = np.linspace(min(kls) - 0.05, max(kls) + 0.05, 50)
    ax.plot(xr, np.polyval(z, xr), ls="--", lw=1.1, color="#555", alpha=0.6)
    r = float(np.corrcoef(kls, accs)[0, 1])
    ax.set_xlim(0.32, 2.15); ax.set_ylim(43.5, 58.5)
    ax.set_xlabel("Final 20-step mean KL from frozen base")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(f"C. KL Drift Co-Occurs With Acc Drop (r = {r:.2f})")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_e3_diagnostics.png", bbox_inches="tight")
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
