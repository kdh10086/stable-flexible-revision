"""Generate clean publication-style figures for E1, E2, E1b, and E3."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def make_fig1(results_dir: Path, runs_dir: Path, fig_dir: Path):
    e1 = json.loads((results_dir / "e1_summary.json").read_text())
    j_static = json.loads((results_dir / "e1_static_cpmi_judge_summary.json").read_text())
    j_ec = json.loads((results_dir / "e1_judge_tau1_summary.json").read_text())

    deltas = []
    for p in sorted((runs_dir / "e1").glob("ec_labeled_shard*.jsonl")):
        for l in open(p):
            q = json.loads(l)
            for r in q["rollouts"]:
                for e in r["episodes"]:
                    deltas.append(e["delta"])
    deltas = np.clip(np.asarray(deltas, float), -10, 10)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # Panel A: Distribution of Exact-Complement CPMI delta
    ax = axes[0]
    bins = np.linspace(-8, 8, 65)
    ax.hist(deltas[deltas < -0.25], bins=bins, color="#d64545", alpha=0.82, label=f"Harmful (Δ<-0.25, {e1['kind_counts']['harmful']:,})")
    ax.hist(deltas[np.abs(deltas) <= 0.25], bins=bins, color="#9aa0a6", alpha=0.85, label=f"Idle (|Δ|≤0.25, {e1['kind_counts']['idle']:,})")
    ax.hist(deltas[deltas > 0.25], bins=bins, color="#2e8b57", alpha=0.82, label=f"Good (Δ>0.25, {e1['kind_counts']['good']:,})")
    ax.axvline(0.25, color="#222", ls="--", lw=1.0)
    ax.axvline(-0.25, color="#222", ls="--", lw=1.0)
    ax.set_xlabel("Exact-Complement CPMI Δ (log-odds gain)")
    ax.set_ylabel("Retraction episodes")
    ax.set_title("A. E1 Distribution (51,608 episodes)")
    ax.legend(fontsize=7.8, frameon=False, loc="upper left")

    # Panel B: Accuracy by bad retraction count
    ax = axes[1]
    ks = ["0", "1", "2", "3"]
    labels = ["0", "1", "2", "3+"]
    accs = [e1["acc_by_bad_count"][k]["acc"] * 100 for k in ks]
    ns = [e1["acc_by_bad_count"][k]["n"] for k in ks]
    colors = ["#2e8b57", "#6aa84f", "#e69138", "#d64545"]
    bars = ax.bar(labels, accs, color=colors, width=0.58)
    for b, a, n in zip(bars, accs, ns):
        ax.text(b.get_x() + b.get_width() / 2, a + 1.8, f"{a:.1f}%\n(n={n})", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Bad retractions per rollout (Δ ≤ 0.25)")
    ax.set_ylabel("Rollout accuracy (%)")
    ax.set_title("B. Accuracy vs. Bad Retractions (n=8,000)")

    # Panel C: Static CPMI vs Exact-Complement CPMI (Gemma-4 blind judge)
    ax = axes[2]
    cats = ["Good", "Idle", "Harmful"]
    x = np.arange(len(cats))
    w = 0.34
    s_good_rate = [j_static["by_cpmi_kind_judge_good_rate"][k.lower()] * 100 for k in cats]
    ec_good_rate = [j_ec["by_cpmi_kind_judge_good_rate"][k.lower()] * 100 for k in cats]
    ax.bar(x - w / 2, s_good_rate, width=w, color="#b8b8b8", edgecolor="#555", label=f"Static CPMI (bin {j_static['binary_agreement']*100:.0f}%)")
    ax.bar(x + w / 2, ec_good_rate, width=w, color="#2b6cb0", label=f"Exact-Comp. CPMI (bin {j_ec['binary_agreement']*100:.0f}%)")
    for xi, v1, v2 in zip(x, s_good_rate, ec_good_rate):
        ax.text(xi - w / 2, v1 + 1.5, f"{v1:.0f}%", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, v2 + 1.5, f"{v2:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylim(0, 74)
    ax.set_xlabel("Scorer-assigned class")
    ax.set_ylabel("Gemma-4 blind judge 'GOOD' rate (%)")
    ax.set_title("C. Cross-Family Judge Validation (n=100)")
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_e1_overview.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2(results_dir: Path, fig_dir: Path):
    e2 = json.loads((results_dir / "e2_summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))

    # Panel A: mc_delta by category
    ax = axes[0]
    cats = [("Good\n(Δ>0.25)", e2["good"]["mc_delta"], "#2e8b57"),
            ("Idle\n(|Δ|≤0.25)", e2["idle"]["mc_delta"], "#9aa0a6"),
            ("Harmful\n(Δ<-0.25)", e2["harmful"]["mc_delta"], "#d64545"),
            ("All Bad\n(Δ≤0.25)", e2["bad"]["mc_delta"], "#a61c1c")]
    xs = np.arange(len(cats))
    means = [c[1]["mean"] * 100 for c in cats]
    lo = [(c[1]["mean"] - c[1]["ci95"][0]) * 100 for c in cats]
    hi = [(c[1]["ci95"][1] - c[1]["mean"]) * 100 for c in cats]
    ax.axhline(0, color="#333", lw=0.9)
    bars = ax.bar(xs, means, yerr=[lo, hi], capsize=4, color=[c[2] for c in cats], width=0.56, alpha=0.88)
    for x, m, (_, d, _) in zip(xs, means, cats):
        offset = 0.25 if m >= 0 else -0.35
        va = "bottom" if m >= 0 else "top"
        ax.text(x, m + (hi[x] if m >= 0 else -lo[x]) + offset, f"{m:+.2f}%p\n(n={d['n_ep']})", ha="center", va=va, fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([c[0] for c in cats])
    ax.set_ylim(-4.6, 3.6)
    ax.set_ylabel("Continuation accuracy change: after − before (%p)")
    diff = e2["good_minus_bad_mc_delta"]
    ax.set_title(f"A. E2 Causal Ablation (good−bad={diff['diff']*100:+.2f}%p, p={diff['p_le_0']:.3f})")

    # Panel B: Length change when keeping retraction
    ax = axes[1]
    lcats = [("Good\n(Δ>0.25)", e2["good"]["len_delta"], "#2e8b57"),
             ("All Bad\n(Δ≤0.25)", e2["bad"]["len_delta"], "#a61c1c")]
    xs2 = np.arange(len(lcats))
    lmeans = [c[1]["mean"] for c in lcats]
    llo = [c[1]["mean"] - c[1]["ci95"][0] for c in lcats]
    lhi = [c[1]["ci95"][1] - c[1]["mean"] for c in lcats]
    ax.axhline(0, color="#333", lw=0.9)
    ax.bar(xs2, lmeans, yerr=[llo, lhi], capsize=4, color=[c[2] for c in lcats], width=0.45, alpha=0.88)
    for x, m, lo_i, hi_i in zip(xs2, lmeans, llo, lhi):
        y = m + hi_i + 1.2 if m >= 0 else m - lo_i - 1.5
        ax.text(x, y, f"{m:+.1f} tok", ha="center", va="bottom" if m >= 0 else "top", fontsize=9)
    ax.set_xticks(xs2); ax.set_xticklabels([c[0] for c in lcats])
    ax.set_ylim(-25, 29)
    ax.set_ylabel("Total length change: keeping vs. removing (tokens)")
    ax.set_title("B. Downstream Length Impact (n=598 × 8)")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_e2_ablation.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3(results_dir: Path, fig_dir: Path):
    e1b = json.loads((results_dir / "e1b_summary.json").read_text())
    steps = [0, 212, 424]
    keys = ["base", "step212", "step424"]
    runs = [e1b["runs"][k] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))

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
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")

    # Panel B: Good / Idle / Harmful per rollout
    ax = axes[1]
    good = [r["good_per_rollout"]["mean"] for r in runs]
    bad = [r["bad_per_rollout"]["mean"] for r in runs]
    harm = [r["harmful_per_rollout"]["mean"] for r in runs]
    bad_err = [[r["bad_per_rollout"]["mean"] - r["bad_per_rollout"]["ci95"][0] for r in runs],
               [r["bad_per_rollout"]["ci95"][1] - r["bad_per_rollout"]["mean"] for r in runs]]
    ax.errorbar(steps, bad, yerr=bad_err, marker="o", lw=2.2, capsize=4, color="#d64545", label="Bad retractions (Δ≤0.25)")
    ax.plot(steps, harm, marker="^", lw=1.8, ls=":", color="#8b0000", label="Harmful (Δ<-0.25)")
    ax.plot(steps, good, marker="s", lw=2.0, color="#2e8b57", label="Good retractions (Δ>0.25)")
    for s, b, hi in zip(steps, bad, bad_err[1]):
        ax.annotate(f"{b:.2f}", (s, b + hi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.5, color="#b02020")
    ax.set_xticks(steps); ax.set_ylim(1.5, 6.4)
    ax.set_xlabel("Cornell GRPO step")
    ax.set_ylabel("Episodes per rollout")
    ax.set_title("B. Bad Retractions Surge Under Outcome RL")
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    # Panel C: Length drops while retraction density MORE THAN DOUBLES
    ax = axes[2]
    toks = [r["mean_tokens"]["mean"] for r in runs]
    dens = [r["episodes_per_rollout"]["mean"] / r["mean_tokens"]["mean"] * 100 for r in runs]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(steps, toks, marker="o", lw=2, color="#4a5568", label="Mean length (tokens)")
    l2 = ax2.plot(steps, dens, marker="D", lw=2.2, color="#c53030", label="Retractions / 100 tokens")
    for s, d in zip(steps, dens):
        ax2.annotate(f"{d:.2f}", (s, d), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#c53030")
    ax.set_xticks(steps); ax.set_ylim(240, 580); ax2.set_ylim(0.8, 3.2)
    ax.set_xlabel("Cornell GRPO step")
    ax.set_ylabel("Mean response length (tokens)", color="#4a5568")
    ax2.set_ylabel("Retractions per 100 tokens", color="#c53030")
    ax.set_title("C. Shorter Traces, 2.2× Higher Retraction Density")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, frameon=False, loc="lower left")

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
        ("d_cpmi_offset", "D: Signed CPMI offset", "#805ad5"),
    ]
    # Recompute good/bad at unified tau from rollouts or train_log
    curves = {}
    for folder, label, color in conds:
        p = runs_dir / "e3" / folder / "train_log.jsonl"
        if not p.exists():
            continue
        logs = [json.loads(l) for l in open(p)]
        # Recompute good/bad per rollout at unified tau from step rollouts so A/B/C are on identical tau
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
    fig, axes = plt.subplots(2 if has_eval else 1, 3, figsize=(13.5, 7.2 if has_eval else 3.7))
    top = axes[0] if has_eval else axes

    for folder, (label, color, st, acc, g, b, toks) in curves.items():
        top[0].plot(st, smooth(acc, 20), lw=2, color=color, label=label)
        top[1].plot(st, smooth(b, 20), lw=2, color=color, label=label)
        top[2].plot(st, smooth(g, 20), lw=2, color=color, label=label)
    top[0].set_title("A. Train Rollout Accuracy (20-step MA)"); top[0].set_ylabel("Accuracy (%)"); top[0].set_xlabel("GRPO step")
    top[1].set_title(f"B. Bad Retractions / Rollout (Δ ≤ {tau})"); top[1].set_ylabel("Bad / rollout"); top[1].set_xlabel("GRPO step")
    top[2].set_title(f"C. Good Retractions / Rollout (Δ > {tau})"); top[2].set_ylabel("Good / rollout"); top[2].set_xlabel("GRPO step")
    top[0].legend(fontsize=8.5, frameon=False)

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
        for ax, metric, ylabel, title, scale, fmt in [
            (bot[0], "acc", "Test accuracy (%)", "D. Test Accuracy (1,000q × 4)", 100.0, "{:.1f}%"),
            (bot[1], "bad_per_rollout", "Bad / rollout", f"E. Test Bad Retractions (Δ ≤ {tau})", 1.0, "{:.2f}"),
            (bot[2], "good_per_rollout", "Good / rollout", f"F. Test Good Retractions (Δ > {tau})", 1.0, "{:.2f}"),
        ]:
            ms = [ev[k][metric]["mean"] * scale for k, _, _ in order]
            lo = [(ev[k][metric]["mean"] - ev[k][metric]["ci95"][0]) * scale for k, _, _ in order]
            hi = [(ev[k][metric]["ci95"][1] - ev[k][metric]["mean"]) * scale for k, _, _ in order]
            ymax = max(m + h for m, h in zip(ms, hi))
            ax.bar(xs, ms, yerr=[lo, hi], capsize=4, color=[c for _, _, c in order], width=0.56, alpha=0.9)
            for xi, m, hi_i in zip(xs, ms, hi):
                ax.text(xi, m + hi_i + ymax * 0.025, fmt.format(m), ha="center", va="bottom", fontsize=8.5)
            ax.set_ylim(0, ymax * 1.18)
            ax.set_ylabel(ylabel)
            ax.set_xticks(xs); ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=9)
            ax.set_title(title)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_e3_results.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--fig_dir", default="results/figures")
    ap.add_argument("--tau", type=float, default=0.25)
    args = ap.parse_args()
    rdir, runs_dir, fdir = Path(args.results), Path(args.runs), Path(args.fig_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    make_fig1(rdir, runs_dir, fdir)
    make_fig2(rdir, fdir)
    make_fig3(rdir, fdir)
    make_fig4(rdir, runs_dir, fdir, tau=args.tau)
    print("generated figures in", fdir)
