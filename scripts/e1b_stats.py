"""Compare labeled rollout sets (e.g. E1b Cornell steps or E3 RL conditions)
with question-level cluster bootstrap 95% confidence intervals."""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="name=path1[,path2...] entries")
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()


def load_run(paths):
    qs = []
    for p in paths:
        with open(p) as f:
            for l in f:
                qs.append(json.loads(l))
    return qs


def q_metrics(qs, tau):
    rows = []
    for q in qs:
        rs = q["rollouts"]
        n = len(rs)
        acc = float(np.mean([r["correct"] for r in rs]))
        fmt = float(np.mean([r["format_ok"] for r in rs]))
        rew = float(np.mean([r["reward"] for r in rs]))
        trunc = float(np.mean([r["finish"] == "length" for r in rs]))
        toks = float(np.mean([r["n_tokens"] for r in rs]))
        has_ep = float(np.mean([len(r["episodes"]) > 0 for r in rs]))
        n_ep = float(np.mean([len(r["episodes"]) for r in rs]))
        n_good = float(np.mean([sum(e["delta"] > tau for e in r["episodes"]) for r in rs]))
        n_bad = float(np.mean([sum(e["delta"] <= tau for e in r["episodes"]) for r in rs]))
        n_idle = float(np.mean([sum(abs(e["delta"]) <= tau for e in r["episodes"]) for r in rs]))
        n_harm = float(np.mean([sum(e["delta"] < -tau for e in r["episodes"]) for r in rs]))
        rows.append({
            "qid": q["qid"], "acc": acc, "format_ok": fmt, "reward": rew, "truncated": trunc,
            "mean_tokens": toks, "with_retraction": has_ep, "episodes_per_rollout": n_ep,
            "good_per_rollout": n_good, "bad_per_rollout": n_bad,
            "idle_per_rollout": n_idle, "harmful_per_rollout": n_harm,
        })
    return rows


def summarize(rows, n_boot=2000, seed=0):
    keys = [k for k in rows[0] if k != "qid"]
    rng = np.random.default_rng(seed)
    n = len(rows)
    idx_mat = rng.integers(0, n, size=(n_boot, n))
    out = {"n_questions": n}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        boots = vals[idx_mat].mean(axis=1)
        out[k] = {
            "mean": float(vals.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        }
    tot_ep = out["episodes_per_rollout"]["mean"]
    out["bad_share_of_episodes"] = out["bad_per_rollout"]["mean"] / max(1e-9, tot_ep)
    out["good_share_of_episodes"] = out["good_per_rollout"]["mean"] / max(1e-9, tot_ep)
    return out


def paired_diff(rows_a, rows_b, n_boot=2000, seed=0):
    map_a = {r["qid"]: r for r in rows_a}
    map_b = {r["qid"]: r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    keys = ["acc", "reward", "mean_tokens", "episodes_per_rollout", "good_per_rollout", "bad_per_rollout", "harmful_per_rollout"]
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, len(common), size=(n_boot, len(common)))
    out = {"n_common_questions": len(common)}
    for k in keys:
        diffs = np.array([map_b[q][k] - map_a[q][k] for q in common], dtype=float)
        boots = diffs[idx_mat].mean(axis=1)
        out[k] = {
            "diff": float(diffs.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        }
    return out


parsed = []
for item in args.runs:
    name, paths_s = item.split("=", 1)
    qs = load_run(paths_s.split(","))
    parsed.append((name, q_metrics(qs, args.tau)))

res = {"tau": args.tau, "runs": {}, "paired_vs_first": {}}
base_name, base_rows = parsed[0]
for name, rows in parsed:
    res["runs"][name] = summarize(rows, args.n_boot, args.seed)
    if name != base_name:
        res["paired_vs_first"][f"{name}_minus_{base_name}"] = paired_diff(base_rows, rows, args.n_boot, args.seed)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False))
