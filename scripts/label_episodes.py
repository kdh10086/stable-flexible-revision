"""Detect retraction episodes in rollouts and score each with CPMI / gold log-odds shift
and optional generation-time observable (online) signals.

Input: rollouts JSONL from scripts/generate.py. Supports both `--task triviaqa` (default)
and `--task math`. Records both capped scored episodes (<= --max_episodes) and
`n_episodes_uncapped` per rollout."""
import argparse
import json
import time
from pathlib import Path

from sfr.cpmi import CPMIScorer
from sfr.math_task import math_is_correct, normalize_math_str
from sfr.retraction import find_episodes
from sfr.reward import is_correct, normalize

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--rollouts", required=True)
ap.add_argument("--negatives", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--task", choices=("triviaqa", "math"), default="triviaqa")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--num_shards", type=int, default=1)
ap.add_argument("--max_negs", type=int, default=4)
ap.add_argument("--max_episodes", type=int, default=12, help="per rollout cap (cost guard)")
ap.add_argument("--mode", choices=("exact_complement", "static_cpmi"), default="exact_complement")
ap.add_argument("--compute_online", action="store_true",
                help="also compute gold-free online signals in the same KV-cache pass")
ap.add_argument("--online_first_only", action="store_true",
                help="fast mode for --compute_online: compute first-token entropy/maxp only (skip greedy decode)")
ap.add_argument("--also_static_cpmi", action="store_true",
                help="also compute static_cpmi_delta in the same KV-cache pass")
ap.add_argument("--skip_gold", action="store_true", help="skip gold delta scoring (online-only)")
ap.add_argument("--max_ans_tokens", type=int, default=20)
ap.add_argument("--debug", action="store_true", help="print per-episode debug dump for first 3 questions")
args = ap.parse_args()

neg_pool = {}
if args.negatives:
    for l in open(args.negatives):
        r = json.loads(l)
        neg_pool[r["qid"]] = r["negatives"]

scorer = CPMIScorer(args.model, mode=args.mode, task=args.task, max_ans_tokens=args.max_ans_tokens)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()
n_ep = 0
seen_q = 0
with open(args.rollouts) as fin, open(args.out, "w") as fout:
    for qi, line in enumerate(fin):
        if qi % args.num_shards != args.shard:
            continue
        q = json.loads(line)
        negs, seen = [], set()
        group_wrong = [r["answer"] for r in q["rollouts"] if r["format_ok"] and not r["correct"] and r["answer"]]
        for a in neg_pool.get(q["qid"], []) + group_wrong:
            if args.task == "math":
                k = normalize_math_str(a)
                wrong_ok = bool(k) and k not in seen and not math_is_correct(a, q["value"])
            else:
                k = normalize(a)
                wrong_ok = bool(k) and k not in seen and not is_correct(a, q["aliases"])
            if wrong_ok:
                seen.add(k)
                negs.append(a)
        negs = negs[: args.max_negs]
        out_rolls = []
        for ri, r in enumerate(q["rollouts"]):
            text = r["text"]
            think_end = text.find("</think>")
            region = text if think_end < 0 else text[:think_end]
            all_eps = find_episodes(region)
            eps = all_eps[: args.max_episodes]
            scores = scorer.score_rollout(
                q["prompt"], text, [(e.start, e.end) for e in eps],
                q["value"], negs, aliases=q.get("aliases"),
                compute_online=args.compute_online,
                skip_gold=args.skip_gold,
                also_static_cpmi=args.also_static_cpmi,
                online_first_only=args.online_first_only,
            )
            n_ep += len(eps)
            ep_dicts = []
            for ei, (e, s) in enumerate(zip(eps, scores)):
                d = {"start": e.start, "end": e.end, "marker": e.marker, "text": e.text,
                     **s.to_dict(include_online=args.compute_online)}
                ep_dicts.append(d)
                if args.debug and seen_q < 3 and ri == 0 and ei < 4:
                    print(f"[DEBUG q={q['qid']} r={ri} ep={ei}] delta={s.delta:+.3f} "
                          f"onset_H={s.onset_entropy} pre_H={s.pre_seq_entropy} "
                          f"cert_d={s.self_cert_seq_delta} red={s.redundant_recheck} "
                          f"ans=({s.pre_greedy_ans!r} -> {s.post_greedy_ans!r}) "
                          f"gold={q['value']!r} text={e.text[:80]!r}", flush=True)
            out_rolls.append({
                "correct": r["correct"], "format_ok": r["format_ok"], "reward": r["reward"],
                "answer": r["answer"], "n_tokens": r["n_tokens"], "finish": r["finish"],
                "n_episodes_uncapped": len(all_eps),
                "episodes": ep_dicts,
            })
        rec = {
            "qid": q["qid"], "question": q["question"], "value": q["value"],
            "negatives": negs, "n_negs": len(negs), "rollouts": out_rolls,
        }
        if "level" in q:
            rec["level"] = q["level"]
        if "subject" in q:
            rec["subject"] = q["subject"]
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        seen_q += 1
        if seen_q % 25 == 0:
            print(f"q{qi} (seen={seen_q}) episodes={n_ep} {time.time() - t0:.0f}s", flush=True)
print(f"done seen={seen_q} episodes={n_ep} {time.time() - t0:.0f}s", flush=True)
