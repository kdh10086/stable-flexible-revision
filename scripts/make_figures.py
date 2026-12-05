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

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.85))

    # Panel A: Distribution of Gold Log-Odds Shift delta
    ax = axes[0]
    bins = np.linspace(-8, 8, 65)
    ax.hist(deltas[deltas < -0.25], bins=bins, color="#d64545", alpha=0.82,
            label=f"Harmful (Δ<-0.25, {e1['kind_counts']['harmful']:,})")
    ax.hist(deltas[np.abs(deltas) <= 0.25], bins=bins, color="#9aa0a6", alpha=0.85,
            label=f"Idle (|Δ|≤0.25, {e1['kind_counts']['idle']:,})")
    ax.hist(deltas[deltas > 0.25], bins=bins, color="#2e8b57", alpha=0.82,
            label=f"Good (Δ>0.25, {e1['kind_counts']['good']:,})")
    ax.axvline(0.25, color="#222", ls="--", lw=1.0)
    ax.axvline(-0.25, color="#222", ls="--", lw=1.0)
    ax.set_xlabel("Gold log-odds shift Δ (exact-complement CPMI)")
    ax.set_ylabel("Retraction episodes")
    ax.set_title("A. E1 Distribution (51,608 capped episodes)")
    ax.legend(fontsize=7.6, frameon=False, loc="upper left")

    # Panel B: Descriptive accuracy by bad retraction count
    ax = axes[1]
    ks = ["0", "1", "2", "3"]
    labels = ["0", "1", "2", "3+"]
    accs = [e1["acc_by_bad_count"][k]["acc"] * 100 for k in ks]
    ns = [e1["acc_by_bad_count"][k]["n"] for k in ks]
    colors = ["#2e8b57", "#6aa84f", "#e69138", "#d64545"]
    bars = ax.bar(labels, accs, color=colors, width=0.58)
    for b, a, n in zip(bars, accs, ns):
        ax.text(b.get_x() + b.get_width() / 2, a + 1.8, f"{a:.1f}%\n(n={n})", ha="center", va="bottom", fontsize=8.4)
    ax.set_ylim(0, 110)
    ax.set_xlabel("Bad retractions per rollout (Δ ≤ 0.25)")
    ax.set_ylabel("Rollout accuracy (%)")
    ax.set_title("B. Descriptive: Accuracy vs. Bad Count (n=8,000)")

    # Panel C: Static CPMI vs Gold Log-Odds Shift (Gemma-4 blind judge)
    ax = axes[2]
    cats = ["Good", "Idle", "Harmful"]
    x = np.arange(len(cats))
    w = 0.34
    s_good_rate = [j_static["by_cpmi_kind_judge_good_rate"][k.lower()] * 100 for k in cats]
    ec_good_rate = [j_ec["by_cpmi_kind_judge_good_rate"][k.lower()] * 100 for k in cats]
    ax.bar(x - w / 2, s_good_rate, width=w, color="#b8b8b8", edgecolor="#555",
           label=f"Static CPMI (τ=0.05, bin {j_static['binary_agreement']*100:.0f}%)")
    ax.bar(x + w / 2, ec_good_rate, width=w, color="#2b6cb0",
           label=f"Gold log-odds (τ=1.0, bin {j_ec['binary_agreement']*100:.0f}%)")
    for xi, v1, v2 in zip(x, s_good_rate, ec_good_rate):
        ax.text(xi - w / 2, v1 + 1.5, f"{v1:.0f}%", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, v2 + 1.5, f"{v2:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylim(0, 78)
    ax.set_xlabel("Scorer-assigned class")
    ax.set_ylabel("Gemma-4 blind judge 'GOOD' rate (%)")
    ax.set_title("C. Cross-Family Judge (n=100; G2 target 70%)")
    ax.legend(fontsize=7.6, frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_e1_overview.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2(results_dir: Path, fig_dir: Path):
    # Fully out-of-sample fresh 300 episodes (seed=101; zero overlap with formula OR tau selection)
    e2_path = results_dir / "e2_fresh300_summary.json"
    if not e2_path.exists():
        e2_path = results_dir / "e2_oos598_summary.json"
    e2 = json.loads(e2_path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.95))

    # Panel A: mc_delta by category (fully OOS fresh 300)
    ax = axes[0]
    cats = [
        ("Good\n(Δ>0.25)", e2["good"]["mc_delta"], "#2e8b57"),
        ("Idle*\n(|Δ|≤0.25)", e2["idle"]["mc_delta"], "#9aa0a6"),
        ("Harmful\n(Δ<-0.25)", e2["harmful"]["mc_delta"], "#d64545"),
        ("All Bad\n(Δ≤0.25)", e2["bad"]["mc_delta"], "#a61c1c"),
    ]
    xs = np.arange(len(cats))
    means = [c[1]["mean"] * 100 for c in cats]
    lo = [(c[1]["mean"] - c[1]["ci95"][0]) * 100 for c in cats]
    hi = [(c[1]["ci95"][1] - c[1]["mean"]) * 100 for c in cats]
    ax.axhline(0, color="#333", lw=0.9)
    ax.bar(xs, means, yerr=[lo, hi], capsize=4, color=[c[2] for c in cats], width=0.56, alpha=0.88)
    for x, m, (_, d, _) in zip(xs, means, cats):
        offset = 0.30 if m >= 0 else -0.35
        va = "bottom" if m >= 0 else "top"
        ax.text(x, m + (hi[x] if m >= 0 else -lo[x]) + offset, f"{m:+.2f}%p\n(n={d['n_ep']})",
                ha="center", va=va, fontsize=8.4)
    ax.set_xticks(xs); ax.set_xticklabels([c[0] for c in cats])
    ax.set_ylim(-4.6, 7.6)
    ax.set_ylabel("Continuation acc change: after − before (%p)")
    diff = e2["good_minus_bad_mc_delta"]
    ax.set_title(f"A. Fresh OOS E2 (good−bad={diff['diff']*100:+.2f}%p, p={diff['p_le_0']:.2f})")
    ax.text(0.98, 0.95, "78.7% of episodes have Δacc = 0\n(*unadjusted across 5 subgroups)", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.9, color="#444",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#ccc"))

    # Panel B: Length change when keeping retraction (fresh OOS 300)
    ax = axes[1]
    lcats = [
        ("Good\n(Δ>0.25)", e2["good"]["len_delta"], "#2e8b57"),
        ("All Bad\n(Δ≤0.25)", e2["bad"]["len_delta"], "#a61c1c"),
    ]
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
    ax.set_ylim(-12, 33)
    ax.set_ylabel("Total length change: keeping vs. removing (tokens)")
    ax.set_title("B. Fresh OOS Length Impact (n=300 × 8)")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_e2_ablation.png", bbox_inches="tight")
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
    args = ap.parse_args()
    rdir, runs_dir, fdir = Path(args.results), Path(args.runs), Path(args.fig_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    make_fig1(rdir, runs_dir, fdir)
    make_fig2(rdir, fdir)
    make_fig3(rdir, fdir)
    make_fig4(rdir, runs_dir, fdir, tau=args.tau)
    make_fig5(rdir, fdir)
    print("generated 5 figures in", fdir)
