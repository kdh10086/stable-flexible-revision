"""Detect retraction episodes in rollouts and score each with the CPMI contribution.

Input: rollouts JSONL from scripts/generate.py. Negatives: model-sampled wrong answers
(scripts/sample_negatives.py) plus wrong final answers of the other rollouts of the
same question, deduplicated and capped at --max_negs. If a question has no negative,
the contribution falls back to the gold term only (recorded as n_negs = 0)."""
import argparse
import json
import time

from sfr.cpmi import CPMIScorer
from sfr.reward import is_correct, normalize
from sfr.retraction import find_episodes

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--rollouts", required=True)
ap.add_argument("--negatives", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--num_shards", type=int, default=1)
ap.add_argument("--max_negs", type=int, default=4)
ap.add_argument("--max_episodes", type=int, default=12, help="per rollout cap (cost guard)")
ap.add_argument("--mode", choices=("exact_complement", "static_cpmi"), default="exact_complement")
args = ap.parse_args()

neg_pool = {}
if args.negatives:
    for l in open(args.negatives):
        r = json.loads(l)
        neg_pool[r["qid"]] = r["negatives"]

scorer = CPMIScorer(args.model, mode=args.mode)
t0 = time.time()
n_ep = 0
with open(args.rollouts) as fin, open(args.out, "w") as fout:
    for qi, line in enumerate(fin):
        if qi % args.num_shards != args.shard:
            continue
        q = json.loads(line)
        negs, seen = [], set()
        group_wrong = [r["answer"] for r in q["rollouts"] if r["format_ok"] and not r["correct"] and r["answer"]]
        for a in neg_pool.get(q["qid"], []) + group_wrong:
            k = normalize(a)
            if k and k not in seen and not is_correct(a, q["aliases"]):
                seen.add(k); negs.append(a)
        negs = negs[: args.max_negs]
        out_rolls = []
        for r in q["rollouts"]:
            text = r["text"]
            think_end = text.find("</think>")
            region = text if think_end < 0 else text[:think_end]
            eps = find_episodes(region)[: args.max_episodes]
            scores = scorer.score_rollout(q["prompt"], text, [(e.start, e.end) for e in eps],
                                          q["value"], negs, aliases=q.get("aliases"))
            n_ep += len(eps)
            out_rolls.append({
                "correct": r["correct"], "format_ok": r["format_ok"], "reward": r["reward"],
                "answer": r["answer"], "n_tokens": r["n_tokens"], "finish": r["finish"],
                "episodes": [{"start": e.start, "end": e.end, "marker": e.marker, "text": e.text,
                              "delta": s.delta, "gold_term": s.gold_term, "neg_term": s.neg_term}
                             for e, s in zip(eps, scores)],
            })
        fout.write(json.dumps({"qid": q["qid"], "question": q["question"], "value": q["value"],
                               "negatives": negs, "n_negs": len(negs), "rollouts": out_rolls},
                              ensure_ascii=False) + "\n")
        fout.flush()
        if (qi // args.num_shards) % 25 == 0:
            print(f"q{qi} episodes={n_ep} {time.time() - t0:.0f}s", flush=True)
print(f"done episodes={n_ep} {time.time() - t0:.0f}s", flush=True)
