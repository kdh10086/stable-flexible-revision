"""E2: does the CPMI contribution of a retraction agree with its rollout-based value?

For a sampled retraction episode we continue the rollout k times from (a) the prefix that
ends right before the episode and (b) the prefix that ends right after it. The Monte Carlo
step value (as in rollout-based PRMs such as Math-Shepherd) is
    mc_delta = acc(continue after episode) - acc(continue before episode).
Going back to (a) is "removing" this retraction and letting the model continue as it
otherwise would. Good retractions should have mc_delta > 0, bad ones mc_delta <= 0."""
import argparse
import json
import random

import numpy as np
from vllm import LLM, SamplingParams

from sfr.data import load
from sfr.reward import outcome_reward

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--rollouts", required=True, help="generate.py output (has prompt + text)")
ap.add_argument("--labeled", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--per_kind", type=int, default=150)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gpu_mem", type=float, default=0.45)
ap.add_argument("--exclude", nargs="*", default=[], help="prior E2 jsonl files whose (qid, rollout, text) to exclude")
args = ap.parse_args()

excluded = set()
for ef in args.exclude:
    for l in open(ef):
        r = json.loads(l)
        excluded.add((r["qid"], r["rollout"], r["text"]))

R = {q["qid"]: q for q in load(args.rollouts)}
cands = {"good": [], "bad": []}
for f in args.labeled:
    for l in open(f):
        q = json.loads(l)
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

llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem, max_model_len=4096,
          enable_prefix_caching=True, seed=args.seed)
tok = llm.get_tokenizer()
sp = SamplingParams(n=args.k, temperature=0.7, top_p=1.0, top_k=-1, max_tokens=args.max_tokens, seed=args.seed)
prompts, meta = [], []
for kd, qid, ri, e in sel:
    q = R[qid]; text = q["rollouts"][ri]["text"]
    for side, cut in (("before", e["start"]), ("after", e["end"])):
        prefix = text[:cut]
        prefix_toks = len(tok.encode(prefix, add_special_tokens=False))
        prompts.append(q["prompt"] + prefix); meta.append((kd, qid, ri, e, side, prefix, prefix_toks))
outs = llm.generate(prompts, sp)
acc, mean_len = {}, {}
for (kd, qid, ri, e, side, prefix, prefix_toks), o in zip(meta, outs):
    al = R[qid]["aliases"]
    acc[(qid, ri, e["start"], side)] = float(np.mean([outcome_reward(prefix + c.text, al)["correct"] for c in o.outputs]))
    mean_len[(qid, ri, e["start"], side)] = float(np.mean([prefix_toks + len(c.token_ids) for c in o.outputs]))
rows = []
for kd, qid, ri, e in sel:
    a0, a1 = acc[(qid, ri, e["start"], "before")], acc[(qid, ri, e["start"], "after")]
    l0, l1 = mean_len[(qid, ri, e["start"], "before")], mean_len[(qid, ri, e["start"], "after")]
    rows.append({"kind": kd, "qid": qid, "rollout": ri, "delta": e["delta"], "acc_before": a0, "acc_after": a1,
                 "mc_delta": a1 - a0, "len_before": l0, "len_after": l1, "len_delta": l1 - l0,
                 "rollout_correct": R[qid]["rollouts"][ri]["correct"], "text": e["text"]})
with open(args.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("saved", len(rows))
