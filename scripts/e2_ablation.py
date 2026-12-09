"""E2: does the step score of a retraction agree with its rollout-based continuation value?

For a sampled retraction episode we continue the rollout k times from (a) the prefix that
ends right before the episode and (b) the prefix that ends right after it. The Monte Carlo
step value (as in rollout-based PRMs such as Math-Shepherd) is
    mc_delta = acc(continue after episode) - acc(continue before episode).
Going back to (a) is "removing" this retraction and letting the model continue as it
otherwise would. Supports both TriviaQA and Math, and preserves all online signal fields
attached to each labeled episode so post-hoc delta and online signals can be compared on
the exact same fresh out-of-sample episodes."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from vllm import LLM, SamplingParams

from sfr.data import load
from sfr.math_task import math_outcome_reward
from sfr.reward import outcome_reward

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--rollouts", required=True, help="generate.py output (has prompt + text)")
ap.add_argument("--labeled", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--task", choices=("triviaqa", "math"), default="triviaqa")
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--per_kind", type=int, default=150)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--max_model_len", type=int, default=4096)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gpu_mem", type=float, default=0.45)
ap.add_argument("--exclude", nargs="*", default=[], help="prior E2/judge jsonl files whose (qid, rollout, text) or qid to exclude")
ap.add_argument("--exclude_qids", nargs="*", default=[], help="jsonl files whose qids are completely excluded (strict question-disjoint OOS)")
args = ap.parse_args()

excluded = set()
for ef in args.exclude:
    for l in open(ef):
        r = json.loads(l)
        excluded.add((r["qid"], r.get("rollout"), r.get("text") or r.get("span")))

excluded_qids = set()
for ef in args.exclude_qids:
    for l in open(ef):
        r = json.loads(l)
        excluded_qids.add(r["qid"])

R = {q["qid"]: q for q in load(args.rollouts)}
cands = {"good": [], "bad": []}
for f in args.labeled:
    for l in open(f):
        q = json.loads(l)
        if q["qid"] in excluded_qids:
            continue
        for ri, r in enumerate(q["rollouts"]):
            for e in r["episodes"]:
                if (q["qid"], ri, e["text"]) in excluded:
                    continue
                cands["good" if e["delta"] > args.tau else "bad"].append((q["qid"], ri, e))
rng = random.Random(args.seed)
sel = []
for kd in ("good", "bad"):
    pool = cands[kd]
    sel += [(kd, *x) for x in rng.sample(pool, min(args.per_kind, len(pool)))]

llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
          max_model_len=args.max_model_len, enable_prefix_caching=True, seed=args.seed)
tok = llm.get_tokenizer()
sp = SamplingParams(n=args.k, temperature=0.7, top_p=1.0, top_k=-1, max_tokens=args.max_tokens, seed=args.seed)
prompts, meta = [], []
for kd, qid, ri, e in sel:
    q = R[qid]; text = q["rollouts"][ri]["text"]
    for side, cut in (("before", e["start"]), ("after", e["end"])):
        prefix = text[:cut]
        prefix_toks = len(tok.encode(prefix, add_special_tokens=False))
        prompts.append(q["prompt"] + prefix)
        meta.append((kd, qid, ri, e, side, prefix, prefix_toks))
outs = llm.generate(prompts, sp)
acc, acc_cap, mean_len, trunc_rate = {}, {}, {}, {}
for (kd, qid, ri, e, side, prefix, prefix_toks), o in zip(meta, outs):
    q = R[qid]
    if args.task == "math":
        cs = [math_outcome_reward(prefix + c.text, q["value"])["correct"] for c in o.outputs]
    else:
        al = q["aliases"]
        cs = [outcome_reward(prefix + c.text, al)["correct"] for c in o.outputs]
    tot_lens = [prefix_toks + len(c.token_ids) for c in o.outputs]
    acc[(qid, ri, e["start"], side)] = float(np.mean(cs))
    acc_cap[(qid, ri, e["start"], side)] = float(np.mean([c and (tl <= args.max_tokens) for c, tl in zip(cs, tot_lens)]))
    mean_len[(qid, ri, e["start"], side)] = float(np.mean(tot_lens))
    trunc_rate[(qid, ri, e["start"], side)] = float(np.mean([c.finish_reason == "length" for c in o.outputs]))

ONLINE_KEYS = (
    "onset_entropy", "ep_mean_entropy",
    "pre_first_entropy", "post_first_entropy", "self_cert_first_delta",
    "pre_first_maxp", "post_first_maxp", "maxp_first_delta",
    "pre_seq_entropy", "post_seq_entropy", "self_cert_seq_delta",
    "pre_seq_conf", "post_seq_conf", "seq_conf_delta",
    "pre_greedy_ans", "post_greedy_ans", "redundant_recheck",
)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
rows = []
for kd, qid, ri, e in sel:
    a0, a1 = acc[(qid, ri, e["start"], "before")], acc[(qid, ri, e["start"], "after")]
    ac0, ac1 = acc_cap[(qid, ri, e["start"], "before")], acc_cap[(qid, ri, e["start"], "after")]
    l0, l1 = mean_len[(qid, ri, e["start"], "before")], mean_len[(qid, ri, e["start"], "after")]
    t0, t1 = trunc_rate[(qid, ri, e["start"], "before")], trunc_rate[(qid, ri, e["start"], "after")]
    row = {
        "kind": kd, "qid": qid, "rollout": ri, "start": e["start"], "end": e["end"],
        "marker": e.get("marker"), "delta": e["delta"],
        "acc_before": a0, "acc_after": a1, "mc_delta": a1 - a0,
        "acc_before_cap": ac0, "acc_after_cap": ac1, "mc_delta_cap": ac1 - ac0,
        "len_before": l0, "len_after": l1, "len_delta": l1 - l0,
        "trunc_before": t0, "trunc_after": t1,
        "rollout_correct": R[qid]["rollouts"][ri]["correct"], "text": e["text"],
    }
    if "level" in R[qid]:
        row["level"] = R[qid]["level"]
    for ok in ONLINE_KEYS:
        if ok in e:
            row[ok] = e[ok]
    rows.append(row)
with open(args.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"saved {len(rows)} episodes (excluded_ep={len(excluded)}, excluded_qids={len(excluded_qids)}) -> {args.out}")
