"""E2 ablation summary with question-level cluster bootstrap 95% confidence intervals."""
import argparse
import json
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

rows = [json.loads(l) for l in open(args.input)]


def cluster_boot_mean(subset, key, n_boot=2000, seed=0):
    by_q = defaultdict(list)
    for r in subset:
        by_q[r["qid"]].append(r[key])
    qids = list(by_q.keys())
    if not qids:
        return {"mean": None, "ci95": [None, None], "n_ep": 0, "n_q": 0}
    vals = [by_q[q] for q in qids]
    point = float(np.mean([r[key] for r in subset]))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(qids), size=len(qids))
        sample = [v for i in idx for v in vals[i]]
        boots.append(float(np.mean(sample)))
    return {
        "mean": point,
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "n_ep": len(subset),
        "n_q": len(qids),
    }


def cluster_boot_diff(good_rows, bad_rows, key, n_boot=2000, seed=0):
    by_q_g = defaultdict(list)
    by_q_b = defaultdict(list)
    for r in good_rows:
        by_q_g[r["qid"]].append(r[key])
    for r in bad_rows:
        by_q_b[r["qid"]].append(r[key])
    qids = sorted(set(by_q_g) | set(by_q_b))
    point = float(np.mean([r[key] for r in good_rows]) - np.mean([r[key] for r in bad_rows]))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(qids), size=len(qids))
        gs = [v for i in idx for v in by_q_g.get(qids[i], [])]
        bs = [v for i in idx for v in by_q_b.get(qids[i], [])]
        if gs and bs:
            boots.append(float(np.mean(gs) - np.mean(bs)))
    return {
        "diff": point,
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "p_le_0": float(np.mean(np.array(boots) <= 0.0)),
    }


def rankdata(a):
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(a), dtype=float)
    # average ties
    vals = a[order]
    i = 0
    while i < len(vals):
        j = i + 1
        while j < len(vals) and vals[j] == vals[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


good = [r for r in rows if r["delta"] > args.tau]
bad = [r for r in rows if r["delta"] <= args.tau]
idle = [r for r in rows if abs(r["delta"]) <= args.tau]
harmful = [r for r in rows if r["delta"] < -args.tau]

deltas = np.array([r["delta"] for r in rows], dtype=float)
mcs = np.array([r["mc_delta"] for r in rows], dtype=float)
nz = mcs != 0.0

summary = {
    "n_episodes": len(rows),
    "tau": args.tau,
    "good": {
        "mc_delta": cluster_boot_mean(good, "mc_delta", args.n_boot, args.seed),
        "acc_before": cluster_boot_mean(good, "acc_before", args.n_boot, args.seed),
        "acc_after": cluster_boot_mean(good, "acc_after", args.n_boot, args.seed),
        "len_delta": cluster_boot_mean(good, "len_delta", args.n_boot, args.seed) if "len_delta" in rows[0] else None,
        "frac_mc_pos": float(np.mean([r["mc_delta"] > 0 for r in good])) if good else None,
        "frac_mc_neg": float(np.mean([r["mc_delta"] < 0 for r in good])) if good else None,
    },
    "bad": {
        "mc_delta": cluster_boot_mean(bad, "mc_delta", args.n_boot, args.seed),
        "acc_before": cluster_boot_mean(bad, "acc_before", args.n_boot, args.seed),
        "acc_after": cluster_boot_mean(bad, "acc_after", args.n_boot, args.seed),
        "len_delta": cluster_boot_mean(bad, "len_delta", args.n_boot, args.seed) if "len_delta" in rows[0] else None,
        "frac_mc_pos": float(np.mean([r["mc_delta"] > 0 for r in bad])) if bad else None,
        "frac_mc_neg": float(np.mean([r["mc_delta"] < 0 for r in bad])) if bad else None,
    },
    "idle": {
        "mc_delta": cluster_boot_mean(idle, "mc_delta", args.n_boot, args.seed),
        "n_ep": len(idle),
    },
    "harmful": {
        "mc_delta": cluster_boot_mean(harmful, "mc_delta", args.n_boot, args.seed),
        "n_ep": len(harmful),
    },
    "good_minus_bad_mc_delta": cluster_boot_diff(good, bad, "mc_delta", args.n_boot, args.seed),
    "correlation": {
        "pearson_all": float(np.corrcoef(deltas, mcs)[0, 1]),
        "spearman_all": float(np.corrcoef(rankdata(deltas), rankdata(mcs))[0, 1]),
        "n_nonzero_mc": int(nz.sum()),
        "pearson_nonzero": float(np.corrcoef(deltas[nz], mcs[nz])[0, 1]) if nz.sum() > 2 else None,
        "spearman_nonzero": float(np.corrcoef(rankdata(deltas[nz]), rankdata(mcs[nz]))[0, 1]) if nz.sum() > 2 else None,
        "sign_agree_nonzero": float(np.mean((deltas[nz] > args.tau) == (mcs[nz] > 0))) if nz.sum() else None,
    },
}

json.dump(summary, open(args.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary, indent=1, ensure_ascii=False))
