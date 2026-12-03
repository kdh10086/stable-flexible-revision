"""E1 summary: how often retractions occur, how their contribution is distributed, and
how good / idle / harmful retractions relate to correctness and length."""
import argparse
import json
import random
from collections import Counter

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--labeled", nargs="+", required=True)
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--out", required=True)
ap.add_argument("--examples", default=None)
args = ap.parse_args()

qs = [json.loads(l) for f in args.labeled for l in open(f)]
rolls = [(q, r) for q in qs for r in q["rollouts"]]
eps = [(q, r, e) for q, r in rolls for e in r["episodes"]]
tau = args.tau


def kind(d):
    return "good" if d > tau else ("harmful" if d < -tau else "idle")


def boot(xs, n=2000, seed=0):
    xs = np.asarray(xs, float)
    if len(xs) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    m = [rng.choice(xs, len(xs)).mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


S = {"n_questions": len(qs), "n_rollouts": len(rolls), "tau": tau}
S["accuracy"] = float(np.mean([r["correct"] for _, r in rolls]))
S["format_ok"] = float(np.mean([r["format_ok"] for _, r in rolls]))
S["truncated"] = float(np.mean([r["finish"] == "length" for _, r in rolls]))
S["mean_tokens"] = float(np.mean([r["n_tokens"] for _, r in rolls]))
S["questions_no_negative"] = sum(1 for q in qs if q["n_negs"] == 0)
has = [len(r["episodes"]) > 0 for _, r in rolls]
S["rollouts_with_retraction"] = float(np.mean(has))
for lab, sel in [("correct", True), ("incorrect", False)]:
    rr = [r for _, r in rolls if r["correct"] == sel]
    S[f"{lab}_n"] = len(rr)
    S[f"{lab}_with_retraction"] = float(np.mean([len(r["episodes"]) > 0 for r in rr])) if rr else None
    S[f"{lab}_episodes_per_rollout"] = float(np.mean([len(r["episodes"]) for r in rr])) if rr else None
    S[f"{lab}_bad_per_rollout"] = float(np.mean([sum(e["delta"] <= tau for e in r["episodes"]) for r in rr])) if rr else None
    S[f"{lab}_good_per_rollout"] = float(np.mean([sum(e["delta"] > tau for e in r["episodes"]) for r in rr])) if rr else None
S["n_episodes"] = len(eps)
d = np.array([e["delta"] for _, _, e in eps])
S["delta_quantiles"] = {str(p): float(np.percentile(d, p)) for p in (5, 10, 25, 50, 75, 90, 95)} if len(d) else {}
S["kind_counts"] = dict(Counter(kind(e["delta"]) for _, _, e in eps))
S["kind_by_tau"] = {str(t): {"good": int((d > t).sum()), "idle": int((np.abs(d) <= t).sum()), "harmful": int((d < -t).sum())}
                    for t in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)}
by_marker = {}
for _, _, e in eps:
    by_marker.setdefault(e["marker"], []).append(e["delta"])
S["by_marker"] = {m: {"n": len(v), "mean_delta": float(np.mean(v)), "good_frac": float(np.mean(np.array(v) > tau))}
                  for m, v in sorted(by_marker.items(), key=lambda x: -len(x[1]))}
# correctness vs number of bad episodes (per rollout)
bad_counts = Counter()
for _, r in rolls:
    nb = min(sum(e["delta"] <= tau for e in r["episodes"]), 3)
    bad_counts[(nb, r["correct"])] += 1
S["acc_by_bad_count"] = {str(k): {"n": bad_counts[(k, True)] + bad_counts[(k, False)],
                                  "acc": bad_counts[(k, True)] / max(1, bad_counts[(k, True)] + bad_counts[(k, False)])}
                         for k in range(4)}
S["acc_ci_by_has_bad"] = {
    "no_bad": boot([r["correct"] for _, r in rolls if not any(e["delta"] <= tau for e in r["episodes"])]),
    "has_bad": boot([r["correct"] for _, r in rolls if any(e["delta"] <= tau for e in r["episodes"])]),
}
json.dump(S, open(args.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(S, indent=1, ensure_ascii=False))

if args.examples:
    rng = random.Random(0)
    srt = sorted(eps, key=lambda x: x[2]["delta"])
    pick = {"lowest": srt[:15], "highest": srt[-15:][::-1],
            "near_zero": rng.sample([x for x in eps if abs(x[2]["delta"]) <= tau], min(15, sum(abs(d) <= tau)))}
    with open(args.examples, "w") as f:
        for name, lst in pick.items():
            f.write(f"\n## {name}\n")
            for q, r, e in lst:
                f.write(f"\n- delta={e['delta']:+.3f} (gold {e['gold_term']:+.3f}, neg {e['neg_term']:+.3f}) "
                        f"correct={r['correct']} | Q: {q['question']} | gold: {q['value']} | negs: {q['negatives']}\n"
                        f"  > {e['text'].strip()}\n")
