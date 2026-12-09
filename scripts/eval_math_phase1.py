"""Comprehensive Phase 1 Math analysis:
  1) Pilot breakdown by MATH level (acc, format_ok, truncated, mean_tokens, episodes/rollout)
  2) Math E1 summary (capped 12 + uncapped episodes & density, online signal distributions,
     exact_complement vs static_cpmi comparison)
  3) Math E2 fresh OOS continuation ablation summary: question-level cluster bootstrap (2,000x)
     for post-hoc delta AND every online signal candidate on the exact same fresh OOS 300 episodes.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sfr.advantage import is_online_bad
from sfr.retraction import find_episodes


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
    if not good_rows or not bad_rows:
        return {"diff": None, "ci95": [None, None], "p_le_0": None, "n_good": len(good_rows), "n_bad": len(bad_rows)}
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
        "n_good": len(good_rows),
        "n_bad": len(bad_rows),
    }


def rankdata(a):
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(a), dtype=float)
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


def analyze_pilot(path: str):
    qs = [json.loads(l) for l in open(path)]
    by_lvl = defaultdict(list)
    for q in qs:
        lvl = q.get("level", 0)
        for r in q["rollouts"]:
            te = r["text"].find("</think>")
            eps = find_episodes(r["text"] if te < 0 else r["text"][:te])
            by_lvl[lvl].append({
                "correct": r["correct"], "format_ok": r["format_ok"],
                "truncated": r["finish"] == "length", "n_tokens": r["n_tokens"],
                "n_ep": len(eps), "has_ep": len(eps) > 0,
            })

    def agg(rs):
        if not rs:
            return None
        ntok = float(np.mean([x["n_tokens"] for x in rs]))
        nep = float(np.mean([x["n_ep"] for x in rs]))
        return {
            "n_rollouts": len(rs),
            "acc": round(float(np.mean([x["correct"] for x in rs])), 4),
            "format_ok": round(float(np.mean([x["format_ok"] for x in rs])), 4),
            "truncated": round(float(np.mean([x["truncated"] for x in rs])), 4),
            "mean_tokens": round(ntok, 1),
            "with_retraction": round(float(np.mean([x["has_ep"] for x in rs])), 4),
            "ep_uncapped_per_rollout": round(nep, 2),
            "ep_density_per_100tok": round(100.0 * nep / max(1.0, ntok), 2),
        }

    all_r = [x for rs in by_lvl.values() for x in rs]
    res = {"overall": agg(all_r), "by_level": {str(k): agg(v) for k, v in sorted(by_lvl.items())}}
    for name, lvls in [("L2-L5", {2, 3, 4, 5}), ("L3-L5", {3, 4, 5}), ("L2-L4", {2, 3, 4}), ("L1-L4", {1, 2, 3, 4})]:
        sub = [x for k, rs in by_lvl.items() if k in lvls for x in rs]
        res[f"subset_{name}"] = agg(sub)
    return res


def analyze_e1(labeled_paths, tau=0.25):
    qs = [json.loads(l) for f in labeled_paths for l in open(f)]
    rolls = [(q, r) for q in qs for r in q["rollouts"]]
    eps = [(q, r, e) for q, r in rolls for e in r["episodes"]]
    d = np.array([e["delta"] for _, _, e in eps], dtype=float)
    uncap = np.array([r.get("n_episodes_uncapped", len(r["episodes"])) for _, r in rolls], dtype=float)
    toks = np.array([r["n_tokens"] for _, r in rolls], dtype=float)
    out = {
        "n_questions": len(qs),
        "n_rollouts": len(rolls),
        "tau": tau,
        "accuracy": round(float(np.mean([r["correct"] for _, r in rolls])), 4),
        "format_ok": round(float(np.mean([r["format_ok"] for _, r in rolls])), 4),
        "truncated": round(float(np.mean([r["finish"] == "length" for _, r in rolls])), 4),
        "mean_tokens": round(float(toks.mean()), 1),
        "rollouts_with_retraction": round(float(np.mean([len(r["episodes"]) > 0 for _, r in rolls])), 4),
        "episodes_capped_per_rollout": round(float(np.mean([len(r["episodes"]) for _, r in rolls])), 2),
        "episodes_uncapped_per_rollout": round(float(uncap.mean()), 2),
        "frac_exceed_cap12": round(float(np.mean(uncap > 12)), 4),
        "uncapped_density_per_100tok": round(float(100.0 * uncap.sum() / max(1.0, toks.sum())), 2),
        "n_scored_episodes": len(eps),
        "delta_quantiles": {str(p): round(float(np.percentile(d, p)), 4) for p in (5, 10, 25, 50, 75, 90, 95)} if len(d) else {},
        "kind_counts": {
            "good": int((d > tau).sum()),
            "idle": int((np.abs(d) <= tau).sum()),
            "harmful": int((d < -tau).sum()),
        },
        "good_share": round(float((d > tau).mean()), 4) if len(d) else 0.0,
    }
    # Online signal summaries
    on_summary = {}
    if eps and "redundant_recheck" in eps[0][2]:
        reds = [bool(e["redundant_recheck"]) for _, _, e in eps]
        on_summary["redundant_recheck_rate"] = round(float(np.mean(reds)), 4)
        on_summary["redundant_good_delta_rate"] = round(float(np.mean([e["delta"] > tau for _, _, e in eps if e["redundant_recheck"]])), 4)
        on_summary["non_redundant_good_delta_rate"] = round(float(np.mean([e["delta"] > tau for _, _, e in eps if not e["redundant_recheck"]])), 4)
        for k in ("onset_entropy", "ep_mean_entropy", "pre_first_entropy", "pre_seq_entropy",
                  "self_cert_first_delta", "self_cert_seq_delta", "pre_first_maxp", "pre_seq_conf", "seq_conf_delta"):
            vals = np.array([float(e[k]) for _, _, e in eps if e.get(k) is not None])
            if len(vals):
                on_summary[k] = {
                    "mean": round(float(vals.mean()), 4),
                    "p25": round(float(np.percentile(vals, 25)), 4),
                    "p50": round(float(np.percentile(vals, 50)), 4),
                    "p75": round(float(np.percentile(vals, 75)), 4),
                }
    out["online_signals"] = on_summary
    return out


def analyze_e2(e2_path: str, tau=0.25, judge_summary_path: str = None, n_boot=2000, seed=0):
    rows = [json.loads(l) for l in open(e2_path)]
    good = [r for r in rows if r["delta"] > tau]
    bad = [r for r in rows if r["delta"] <= tau]
    idle = [r for r in rows if abs(r["delta"]) <= tau]
    harm = [r for r in rows if r["delta"] < -tau]

    deltas = np.array([r["delta"] for r in rows], dtype=float)
    mcs = np.array([r["mc_delta"] for r in rows], dtype=float)
    nz = mcs != 0.0

    res = {
        "n_episodes": len(rows),
        "n_questions": len({r["qid"] for r in rows}),
        "tau": tau,
        "unchanged_frac": round(float(np.mean(mcs == 0.0)), 4),
        "posthoc_delta": {
            "good": {
                "mc_delta": cluster_boot_mean(good, "mc_delta", n_boot, seed),
                "mc_delta_cap": cluster_boot_mean(good, "mc_delta_cap", n_boot, seed) if "mc_delta_cap" in rows[0] else None,
                "len_delta": cluster_boot_mean(good, "len_delta", n_boot, seed),
            },
            "bad": {
                "mc_delta": cluster_boot_mean(bad, "mc_delta", n_boot, seed),
                "mc_delta_cap": cluster_boot_mean(bad, "mc_delta_cap", n_boot, seed) if "mc_delta_cap" in rows[0] else None,
                "len_delta": cluster_boot_mean(bad, "len_delta", n_boot, seed),
            },
            "idle": {"mc_delta": cluster_boot_mean(idle, "mc_delta", n_boot, seed)},
            "harmful": {"mc_delta": cluster_boot_mean(harm, "mc_delta", n_boot, seed)},
            "good_minus_bad_mc_delta": cluster_boot_diff(good, bad, "mc_delta", n_boot, seed),
            "good_minus_bad_mc_delta_cap": cluster_boot_diff(good, bad, "mc_delta_cap", n_boot, seed) if "mc_delta_cap" in rows[0] else None,
            "good_minus_bad_len_delta": cluster_boot_diff(good, bad, "len_delta", n_boot, seed),
            "pearson_all": round(float(np.corrcoef(deltas, mcs)[0, 1]), 4) if len(rows) > 2 else None,
            "spearman_all": round(float(np.corrcoef(rankdata(deltas), rankdata(mcs))[0, 1]), 4) if len(rows) > 2 else None,
            "n_nonzero_mc": int(nz.sum()),
            "sign_agree_nonzero": round(float(np.mean((deltas[nz] > tau) == (mcs[nz] > 0))), 4) if nz.sum() else None,
        },
    }

    # Evaluate online rules on the EXACT SAME fresh OOS E2 episodes!
    # Thresholds come from judge_summary (separate 100 judge questions) or natural 0/median values — NEVER tuned on E2!
    js = json.load(open(judge_summary_path)) if judge_summary_path and Path(judge_summary_path).exists() else None
    rule_specs = [
        ("redundant_recheck", 0.0),
        ("low_self_cert_seq_delta", 0.0),
        ("low_self_cert_first_delta", 0.0),
        ("low_seq_conf_delta", 0.0),
        ("low_maxp_first_delta", 0.0),
        ("redundant_or_low_cert_seq", 0.0),
    ]
    # Add judge-selected thresholds for entropy/conf signals (strictly out-of-sample wrt E2!)
    if js and "signal_aurocs" in js:
        map_j = [
            ("low_pre_seq_entropy", "pre_seq_entropy", +1),
            ("low_pre_first_entropy", "pre_first_entropy", +1),
            ("low_onset_entropy", "onset_entropy", +1),
            ("high_pre_seq_conf", "neg_pre_seq_conf", -1),
        ]
        for rule_name, j_key, sign in map_j:
            thr_s = js["signal_aurocs"].get(j_key, {}).get("best_insample_signed_thr")
            if thr_s is not None:
                raw_thr = float(thr_s) * sign
                rule_specs.append((rule_name, round(raw_thr, 4)))
        # Also add redundant_and_low_pre_seq_ent / redundant_and_high_pre_conf
        thr_ent = js["signal_aurocs"].get("pre_seq_entropy", {}).get("best_insample_signed_thr")
        if thr_ent is not None:
            rule_specs.append(("redundant_and_low_pre_seq_ent", round(float(thr_ent), 4)))

    online_e2 = {}
    for rule, thr in rule_specs:
        if "redundant_recheck" not in rows[0]:
            continue
        g_rows = [r for r in rows if not is_online_bad(r, rule, thr)]
        b_rows = [r for r in rows if is_online_bad(r, rule, thr)]
        online_e2[f"{rule}@{thr}"] = {
            "rule": rule, "thresh": thr,
            "frac_flagged_bad": round(len(b_rows) / max(1, len(rows)), 4),
            "good_mc": cluster_boot_mean(g_rows, "mc_delta", n_boot, seed),
            "bad_mc": cluster_boot_mean(b_rows, "mc_delta", n_boot, seed),
            "good_minus_bad_mc": cluster_boot_diff(g_rows, b_rows, "mc_delta", n_boot, seed),
            "good_mc_cap": cluster_boot_mean(g_rows, "mc_delta_cap", n_boot, seed) if "mc_delta_cap" in rows[0] else None,
            "bad_mc_cap": cluster_boot_mean(b_rows, "mc_delta_cap", n_boot, seed) if "mc_delta_cap" in rows[0] else None,
            "good_minus_bad_mc_cap": cluster_boot_diff(g_rows, b_rows, "mc_delta_cap", n_boot, seed) if "mc_delta_cap" in rows[0] else None,
            "good_len": cluster_boot_mean(g_rows, "len_delta", n_boot, seed),
            "bad_len": cluster_boot_mean(b_rows, "len_delta", n_boot, seed),
            "good_minus_bad_len": cluster_boot_diff(g_rows, b_rows, "len_delta", n_boot, seed),
        }
    # Also continuous correlations of online signals with mc_delta on fresh OOS E2
    online_corrs = {}
    for k, sign in [
        ("redundant_recheck", -1), ("onset_entropy", +1), ("ep_mean_entropy", +1),
        ("pre_first_entropy", +1), ("pre_seq_entropy", +1),
        ("self_cert_first_delta", +1), ("self_cert_seq_delta", +1),
        ("pre_seq_conf", -1), ("seq_conf_delta", +1),
    ]:
        if k not in rows[0]:
            continue
        vals = np.array([sign * (float(r[k]) if not isinstance(r[k], bool) else float(int(r[k]))) for r in rows], dtype=float)
        if np.std(vals) > 0:
            online_corrs[k] = {
                "sign": sign,
                "pearson_mc": round(float(np.corrcoef(vals, mcs)[0, 1]), 4),
                "spearman_mc": round(float(np.corrcoef(rankdata(vals), rankdata(mcs))[0, 1]), 4),
            }
    res["online_e2_rules"] = online_e2
    res["online_mc_correlations"] = online_corrs
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default=None)
    ap.add_argument("--e1", nargs="*", default=[])
    ap.add_argument("--e2", default=None)
    ap.add_argument("--judge_summary", default=None)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = {}
    if args.pilot:
        out["pilot"] = analyze_pilot(args.pilot)
    if args.e1:
        out["e1"] = analyze_e1(args.e1, tau=args.tau)
    if args.e2:
        out["e2"] = analyze_e2(args.e2, tau=args.tau, judge_summary_path=args.judge_summary)
    if args.judge_summary and Path(args.judge_summary).exists():
        out["judge"] = json.load(open(args.judge_summary))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
