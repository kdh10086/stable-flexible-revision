"""Evaluate Math E3 runs on MATH-500 (500q x 4 rollouts) with question-level cluster
bootstrap 95% CIs (2,000x), uncapped retraction counts & density per 100 tokens,
good-retraction share, targeted paired condition comparisons, and training KL/offset logs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from sfr.retraction import find_episodes


def load_run(paths):
    qs = []
    for p in paths:
        with open(p) as f:
            for l in f:
                qs.append(json.loads(l))
    return qs


def q_metrics(qs, tau, raw_map=None):
    rows = []
    for q in qs:
        rs = q["rollouts"]
        raw_rs = raw_map[q["qid"]]["rollouts"] if raw_map and q["qid"] in raw_map else None
        acc = float(np.mean([r["correct"] for r in rs]))
        fmt = float(np.mean([r["format_ok"] for r in rs]))
        rew = float(np.mean([r["reward"] for r in rs]))
        trunc = float(np.mean([r["finish"] == "length" for r in rs]))
        toks = float(np.mean([r["n_tokens"] for r in rs]))
        has_ep = float(np.mean([len(r["episodes"]) > 0 for r in rs]))
        n_ep = float(np.mean([len(r["episodes"]) for r in rs]))
        if "n_episodes_uncapped" in rs[0]:
            uncap_list = [r["n_episodes_uncapped"] for r in rs]
        elif raw_rs is not None:
            uncap_list = []
            for rr in raw_rs:
                te = rr["text"].find("</think>")
                uncap_list.append(len(find_episodes(rr["text"] if te < 0 else rr["text"][:te])))
        else:
            uncap_list = [len(r["episodes"]) for r in rs]
        n_uncap = float(np.mean(uncap_list))
        exceed12 = float(np.mean([u > 12 for u in uncap_list]))
        dens_uncap = float(100.0 * sum(uncap_list) / max(1.0, sum(r["n_tokens"] for r in rs)))
        n_good = float(np.mean([sum(e["delta"] > tau for e in r["episodes"]) for r in rs]))
        n_bad = float(np.mean([sum(e["delta"] <= tau for e in r["episodes"]) for r in rs]))
        n_idle = float(np.mean([sum(abs(e["delta"]) <= tau for e in r["episodes"]) for r in rs]))
        n_harm = float(np.mean([sum(e["delta"] < -tau for e in r["episodes"]) for r in rs]))
        # Optional online redundant_recheck count if scored
        if any("redundant_recheck" in e for r in rs for e in r["episodes"]):
            n_red = float(np.mean([sum(bool(e.get("redundant_recheck")) for e in r["episodes"]) for r in rs]))
        else:
            n_red = 0.0
        # Optional online pre_first_entropy high/low breakdown (online_thresh=0.165)
        has_ent = any("pre_first_entropy" in e and e["pre_first_entropy"] is not None for r in rs for e in r["episodes"])
        if has_ent:
            n_high_ent = float(np.mean([sum((e.get("pre_first_entropy") or 0.0) > 0.165 for e in r["episodes"]) for r in rs]))
            n_low_ent = float(np.mean([sum((e.get("pre_first_entropy") or 0.0) <= 0.165 for e in r["episodes"]) for r in rs]))
            tot_high_ent = float(sum(sum((e.get("pre_first_entropy") or 0.0) > 0.165 for e in r["episodes"]) for r in rs))
        else:
            n_high_ent, n_low_ent, tot_high_ent = 0.0, 0.0, 0.0
        rows.append({
            "qid": q["qid"], "level": q.get("level", 0),
            "acc": acc, "format_ok": fmt, "reward": rew, "truncated": trunc,
            "mean_tokens": toks, "with_retraction": has_ep,
            "episodes_per_rollout": n_ep,
            "episodes_uncapped": n_uncap, "exceed_cap12": exceed12,
            "density_uncapped_100tok": dens_uncap,
            "good_per_rollout": n_good, "bad_per_rollout": n_bad,
            "idle_per_rollout": n_idle, "harmful_per_rollout": n_harm,
            "high_ent_per_rollout": n_high_ent, "low_ent_per_rollout": n_low_ent,
            "redundant_per_rollout": n_red,
            "total_uncap": float(sum(uncap_list)),
            "total_toks": float(sum(r["n_tokens"] for r in rs)),
            "total_good": float(sum(sum(e["delta"] > tau for e in r["episodes"]) for r in rs)),
            "total_high_ent": tot_high_ent,
            "total_ep": float(sum(len(r["episodes"]) for r in rs)),
        })
    return rows


def summarize(rows, n_boot=2000, seed=0):
    skip = {"qid", "level", "total_uncap", "total_toks", "total_good", "total_high_ent", "total_ep"}
    keys = [k for k in rows[0] if k not in skip]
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
    # Ratio-of-sums density & good share with bootstrap CI
    t_uncap = np.array([r["total_uncap"] for r in rows], dtype=float)
    t_toks = np.array([r["total_toks"] for r in rows], dtype=float)
    d_boots = 100.0 * t_uncap[idx_mat].sum(axis=1) / np.maximum(1.0, t_toks[idx_mat].sum(axis=1))
    out["uncapped_density_ratio"] = {
        "mean": float(100.0 * t_uncap.sum() / max(1.0, t_toks.sum())),
        "ci95": [float(np.percentile(d_boots, 2.5)), float(np.percentile(d_boots, 97.5))],
    }
    t_good = np.array([r["total_good"] for r in rows], dtype=float)
    t_he = np.array([r["total_high_ent"] for r in rows], dtype=float)
    t_ep = np.array([r["total_ep"] for r in rows], dtype=float)
    gs_boots = t_good[idx_mat].sum(axis=1) / np.maximum(1.0, t_ep[idx_mat].sum(axis=1))
    he_boots = t_he[idx_mat].sum(axis=1) / np.maximum(1.0, t_ep[idx_mat].sum(axis=1))
    out["good_share_of_episodes"] = float(t_good.sum() / max(1.0, t_ep.sum()))
    out["good_share_ci95"] = [float(np.percentile(gs_boots, 2.5)), float(np.percentile(gs_boots, 97.5))]
    out["bad_share_of_episodes"] = 1.0 - out["good_share_of_episodes"]
    out["high_ent_share_of_episodes"] = float(t_he.sum() / max(1.0, t_ep.sum()))
    out["high_ent_share_ci95"] = [float(np.percentile(he_boots, 2.5)), float(np.percentile(he_boots, 97.5))]
    # Per-level accuracy breakdown
    lvls = sorted({r["level"] for r in rows if r["level"]})
    out["acc_by_level"] = {
        str(l): round(float(np.mean([r["acc"] for r in rows if r["level"] == l])), 4)
        for l in lvls
    }
    return out


def paired_diff(rows_a, rows_b, n_boot=2000, seed=0):
    map_a = {r["qid"]: r for r in rows_a}
    map_b = {r["qid"]: r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    keys = ["acc", "format_ok", "truncated", "reward", "mean_tokens",
            "episodes_per_rollout", "episodes_uncapped",
            "good_per_rollout", "bad_per_rollout", "harmful_per_rollout", "redundant_per_rollout"]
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
    # Ratio-of-sums paired differences for good_share and high_ent_share
    for label, num_k in (("good_share", "total_good"), ("high_ent_share", "total_high_ent")):
        na = np.array([map_a[q][num_k] for q in common], dtype=float)
        da = np.array([map_a[q]["total_ep"] for q in common], dtype=float)
        nb = np.array([map_b[q][num_k] for q in common], dtype=float)
        db = np.array([map_b[q]["total_ep"] for q in common], dtype=float)
        diff_pt = float(nb.sum() / max(1.0, db.sum()) - na.sum() / max(1.0, da.sum()))
        diff_boots = (
            nb[idx_mat].sum(axis=1) / np.maximum(1.0, db[idx_mat].sum(axis=1))
            - na[idx_mat].sum(axis=1) / np.maximum(1.0, da[idx_mat].sum(axis=1))
        )
        out[label] = {
            "diff": diff_pt,
            "ci95": [float(np.percentile(diff_boots, 2.5)), float(np.percentile(diff_boots, 97.5))],
        }
    return out


def parse_train_log(log_path: str):
    p = Path(log_path)
    if not p.exists():
        return None
    rows = [json.loads(l) for l in open(p) if l.strip()]
    if not rows:
        return None
    last20 = rows[-20:]
    return {
        "n_steps": len(rows),
        "last20_kl": round(float(np.mean([r["kl"] for r in last20])), 4),
        "max_kl": round(float(max(r["kl"] for r in rows)), 4),
        "last20_acc": round(float(np.mean([r["acc"] for r in last20])), 4),
        "last20_len": round(float(np.mean([r["len"] for r in last20])), 1),
        "last20_penalized_per_rollout": round(float(np.mean([r.get("penalized_per_rollout", 0.0) for r in last20])), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=labeled_path entries")
    ap.add_argument("--pairs", nargs="*", default=[], help="B_minus_A pairs formatted as nameB:nameA")
    ap.add_argument("--train_logs", nargs="*", default=[], help="name=train_log.jsonl entries")
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    parsed = {}
    order = []
    for item in args.runs:
        name, paths_s = item.split("=", 1)
        qs = load_run(paths_s.split(","))
        parsed[name] = q_metrics(qs, args.tau)
        order.append(name)

    res = {"tau": args.tau, "runs": {}, "paired_vs_first": {}, "targeted_pairs": {}, "train_logs": {}}
    base_name = order[0]
    for name in order:
        res["runs"][name] = summarize(parsed[name], args.n_boot, args.seed)
        if name != base_name:
            res["paired_vs_first"][f"{name}_minus_{base_name}"] = paired_diff(
                parsed[base_name], parsed[name], args.n_boot, args.seed
            )
    for pair in args.pairs:
        b_name, a_name = pair.split(":", 1)
        if a_name in parsed and b_name in parsed:
            res["targeted_pairs"][f"{b_name}_minus_{a_name}"] = paired_diff(
                parsed[a_name], parsed[b_name], args.n_boot, args.seed
            )
    for tl in args.train_logs:
        name, lp = tl.split("=", 1)
        res["train_logs"][name] = parse_train_log(lp)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
