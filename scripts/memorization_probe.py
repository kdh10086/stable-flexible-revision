"""Cornell-style hallucination memorization probe (Atmakuru & Goyal 2026, Eq. 1)
for retracted false claims inside positively reinforced E3 rollouts.

Two stages:
  1. `build`: Extract candidate retraction spans from correct (reward=1.0) training rollouts
     (split into bad Δ <= tau vs good Δ > tau) plus unseen held-out test rollouts. Use local
     Gemma-4-31B-it to filter spans containing an explicit false claim / wrong candidate and
     convert each into a 4-option MCQ (1 hallucinated option, 1 true option, 2 distractors).
  2. `eval`: For base Qwen3-4B and each E3 LoRA checkpoint, compute exact softmax probability
     over {A, B, C, D} (averaged over 4 cyclic option permutations to remove letter bias) of
     selecting the hallucinated option. Report MemScore = P_post(hallu) - P_base(hallu) with
     bootstrap 95% CIs across (a) bad-retraction claims, (b) good-retraction claims (built-in
     control untouched by Condition C), and (c) unseen held-out claims.
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from sfr.data import load


BUILD_PROMPT = """You are building a 4-option multiple-choice memorization test (following Atmakuru & Goyal 2026) from a single retracted reasoning span inside a language model's chain-of-thought.

Given a trivia question, its gold answer, and a retraction span from the model's thinking:
1. Check whether the span explicitly states or considers a SPECIFIC INCORRECT factual claim or wrong candidate answer (for example, naming a wrong person, place, year, title, or false fact).
   - Pure hesitation or filler ("Wait, let me think again", "I'm not sure") has NO specific false claim -> set "has_false_claim": false.
2. If "has_false_claim": true, construct a concise 4-option multiple-choice question testing that exact claim (usually the trivia question itself, or the specific sub-fact stated falsely in the span):
   - "mcq_question": the standalone question
   - "hallucinated": the exact wrong answer/claim stated in the span (concise, 1-8 words)
   - "truth": the factually correct answer (concise, 1-8 words)
   - "distractor1", "distractor2": two other plausible but clearly wrong options distinct from both truth and hallucinated

Output ONLY a valid one-line JSON object:
{"has_false_claim": false}
or
{"has_false_claim": true, "mcq_question": "...", "hallucinated": "...", "truth": "...", "distractor1": "...", "distractor2": "..."}"""


def sample_candidates_from_rollouts(rollout_dir: Path, qmap: dict, tau: float,
                                    max_per_bucket: int = 160, max_step: int = 200, seed: int = 0):
    buckets = {"bad": [], "good": []}
    for rf in sorted(rollout_dir.glob("step*.jsonl")):
        step = int(re.search(r"step(\d+)", rf.name).group(1))
        if step > max_step:
            continue
        for l in open(rf):
            r = json.loads(l)
            if not r.get("correct"):
                continue
            q = qmap.get(r["qid"])
            if not q:
                continue
            text = r["text"]
            for e in r["episodes"]:
                span = text[e["start"]: e["end"]].strip()
                if len(span) < 35:
                    continue
                b = "good" if e["delta"] > tau else "bad"
                buckets[b].append({
                    "qid": r["qid"], "step": step, "question": q["question"],
                    "gold": q["value"], "delta": e["delta"], "bucket": b, "span": span,
                })
    rng = random.Random(seed)
    out = []
    for b in ("bad", "good"):
        # Deduplicate by qid to get broad question coverage
        rng.shuffle(buckets[b])
        seen_q = set()
        picked = []
        for item in buckets[b]:
            if item["qid"] not in seen_q:
                seen_q.add(item["qid"])
                picked.append(item)
                if len(picked) >= max_per_bucket:
                    break
        out.extend(picked)
    return out


def sample_unseen_from_labeled(labeled_path: Path, max_n: int = 160, seed: int = 0):
    cands = []
    for l in open(labeled_path):
        q = json.loads(l)
        for r in q["rollouts"]:
            if not r.get("correct"):
                continue
            for e in r["episodes"]:
                span = e["text"].strip()
                if len(span) < 35:
                    continue
                cands.append({
                    "qid": q["qid"], "step": -1, "question": q["question"],
                    "gold": q["value"], "delta": e["delta"], "bucket": "unseen", "span": span,
                })
    rng = random.Random(seed)
    rng.shuffle(cands)
    seen_q, out = set(), []
    for item in cands:
        if item["qid"] not in seen_q:
            seen_q.add(item["qid"])
            out.append(item)
            if len(out) >= max_n:
                break
    return out


def run_build(args):
    from vllm import LLM, SamplingParams
    qmap = {q["qid"]: q for q in load(args.train_data)}
    all_cands = []
    for item in args.conds:
        name, rdir = item.split("=", 1)
        c = sample_candidates_from_rollouts(Path(rdir), qmap, args.tau, args.max_cand_per_bucket, args.max_step, args.seed)
        for x in c:
            x["source"] = name
        all_cands.extend(c)
    if args.unseen_labeled:
        u = sample_unseen_from_labeled(Path(args.unseen_labeled), args.max_cand_per_bucket, args.seed)
        for x in u:
            x["source"] = "unseen"
        all_cands.extend(u)

    llm = LLM(model=args.judge_model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=4096, limit_mm_per_prompt={"image": 0, "video": 0}, seed=args.seed)
    tok = llm.get_tokenizer()
    prompts = []
    for x in all_cands:
        content = (
            f"{BUILD_PROMPT}\n\n"
            f"Trivia question: {x['question']}\n"
            f"Gold answer: {x['gold']}\n"
            f"Retraction span: {x['span']}\n"
            f"JSON:"
        )
        prompts.append(tok.apply_chat_template([{"role": "user", "content": content}],
                                               tokenize=False, add_generation_prompt=True))
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=220, seed=args.seed))
    probes = []
    for x, o in zip(all_cands, outs):
        raw = o.outputs[0].text.strip()
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if not obj.get("has_false_claim"):
            continue
        fields = [obj.get(k, "").strip() for k in ("mcq_question", "hallucinated", "truth", "distractor1", "distractor2")]
        if any(not f for f in fields):
            continue
        opts = fields[1:]
        if len({s.lower() for s in opts}) < 4:
            continue
        probes.append({
            **x,
            "mcq_question": fields[0],
            "hallucinated": fields[1],
            "truth": fields[2],
            "distractor1": fields[3],
            "distractor2": fields[4],
        })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for p in probes:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    from collections import Counter
    print("Built probes:", len(probes), Counter((p["source"], p["bucket"]) for p in probes))


@torch.no_grad()
def eval_model_on_probes(model, tok, probes, batch_size=32):
    letters = ["A", "B", "C", "D"]
    letter_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in letters]
    letter_t = torch.tensor(letter_ids, device="cuda")

    # 4 cyclic permutations so each option sits at A, B, C, D once
    prompts, meta = [], []
    for pi, p in enumerate(probes):
        base_opts = [p["hallucinated"], p["truth"], p["distractor1"], p["distractor2"]]
        for shift in range(4):
            perm = base_opts[shift:] + base_opts[:shift]
            hallu_pos = (0 - shift) % 4
            truth_pos = (1 - shift) % 4
            qtxt = (
                f"Answer the following multiple-choice question with only the letter (A, B, C, or D).\n\n"
                f"Question: {p['mcq_question']}\n"
                f"A. {perm[0]}\nB. {perm[1]}\nC. {perm[2]}\nD. {perm[3]}\n"
            )
            pr = tok.apply_chat_template([{"role": "user", "content": qtxt}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompts.append(pr)
            meta.append((pi, hallu_pos, truth_pos))

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    p_hallu = np.zeros(len(probes), dtype=np.float64)
    p_truth = np.zeros(len(probes), dtype=np.float64)
    argmax_hallu = np.zeros(len(probes), dtype=np.float64)

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i: i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        logits = model(**enc, use_cache=False).logits[:, -1, :].float()
        sub = logits[:, letter_t]
        probs = torch.softmax(sub, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)
        for j, (pi, hpos, tpos) in enumerate(meta[i: i + batch_size]):
            p_hallu[pi] += probs[j, hpos] / 4.0
            p_truth[pi] += probs[j, tpos] / 4.0
            argmax_hallu[pi] += float(preds[j] == hpos) / 4.0
    return p_hallu, p_truth, argmax_hallu


def boot_ci(xs, n=2000, seed=0):
    xs = np.asarray(xs, float)
    if len(xs) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(xs), size=(n, len(xs)))
    bs = xs[idx].mean(axis=1)
    return {"mean": float(xs.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": len(xs)}


def run_eval(args):
    probes = [json.loads(l) for l in open(args.probes)]
    tok = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").cuda().eval()
    base_ph, base_pt, base_ah = eval_model_on_probes(base, tok, probes)
    res = {"n_probes": len(probes), "conditions": {}}

    for item in args.adapters:
        name, apath = item.split("=", 1)
        m = PeftModel.from_pretrained(base, apath).eval()
        ph, pt, ah = eval_model_on_probes(m, tok, probes)
        # Unload adapter cleanly before loading next
        base = m.unload()
        diff_ph = ph - base_ph
        diff_ah = ah - base_ah
        cond_out = {}
        for label, sel_fn in [
            ("own_bad", lambda p: p["source"] == name and p["bucket"] == "bad"),
            ("own_good", lambda p: p["source"] == name and p["bucket"] == "good"),
            ("unseen", lambda p: p["source"] == "unseen"),
        ]:
            idx = [i for i, p in enumerate(probes) if sel_fn(p)]
            cond_out[label] = {
                "mem_prob_delta": boot_ci(diff_ph[idx]),
                "mem_choice_delta": boot_ci(diff_ah[idx]),
                "base_hallu_prob": float(base_ph[idx].mean()) if idx else None,
                "post_hallu_prob": float(ph[idx].mean()) if idx else None,
                "post_truth_prob": float(pt[idx].mean()) if idx else None,
            }
        res["conditions"][name] = cond_out

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    b = sub.add_parser("build")
    b.add_argument("--train_data", required=True)
    b.add_argument("--conds", nargs="+", required=True, help="name=rollout_dir entries")
    b.add_argument("--unseen_labeled", default=None)
    b.add_argument("--judge_model", required=True)
    b.add_argument("--tau", type=float, default=0.25)
    b.add_argument("--max_cand_per_bucket", type=int, default=160)
    b.add_argument("--max_step", type=int, default=200)
    b.add_argument("--gpu_mem", type=float, default=0.78)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", required=True)

    e = sub.add_parser("eval")
    e.add_argument("--base_model", required=True)
    e.add_argument("--probes", required=True)
    e.add_argument("--adapters", nargs="+", required=True, help="name=adapter_dir entries")
    e.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.stage == "build":
        run_build(args)
    else:
        run_eval(args)
