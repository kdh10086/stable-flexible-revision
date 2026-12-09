"""Sample reasoning rollouts with vLLM and score them with the outcome reward.

Training-rollout settings follow Atmakuru & Goyal (2026): 8 samples, temperature 0.7,
max 1,024 new tokens (2,048 for math). Top-p/top-k are set explicitly so vLLM does not
inherit the model's generation_config defaults."""
import argparse
import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from sfr.data import load
from sfr.math_task import math_chat_prompt, math_outcome_reward
from sfr.prompts import chat_prompt
from sfr.reward import outcome_reward

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--lora", default=None)
ap.add_argument("--max_lora_rank", type=int, default=32)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--task", choices=("triviaqa", "math"), default="triviaqa")
ap.add_argument("--levels", default=None, help="comma-separated math levels to keep (e.g. 2,3,4,5)")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--limit", type=int, default=1000)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--top_p", type=float, default=1.0)
ap.add_argument("--repetition_penalty", type=float, default=1.0)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--max_model_len", type=int, default=4096)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gpu_mem", type=float, default=0.85)
args = ap.parse_args()

rows = load(args.data)
if args.levels:
    keep_lvls = {int(x.strip()) for x in args.levels.split(",") if x.strip()}
    rows = [r for r in rows if r.get("level") in keep_lvls]
rows = rows[args.start: args.start + args.limit]

llm_kw = dict(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, seed=args.seed, enable_prefix_caching=True)
if args.lora:
    llm_kw.update(enable_lora=True, max_lora_rank=args.max_lora_rank, max_loras=1)
llm = LLM(**llm_kw)
tok = llm.get_tokenizer()
if args.task == "math":
    prompts = [math_chat_prompt(tok, r["question"]) for r in rows]
else:
    prompts = [chat_prompt(tok, r["question"]) for r in rows]

sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, top_k=-1,
                    repetition_penalty=args.repetition_penalty, max_tokens=args.max_tokens,
                    seed=args.seed)
lreq = LoRARequest("eval_lora", 1, args.lora) if args.lora else None
t0 = time.time()
outs = llm.generate(prompts, sp, lora_request=lreq)
dt = time.time() - t0
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
n_tok = 0
with open(args.out, "w") as f:
    for r, p, o in zip(rows, prompts, outs):
        rolls = []
        for c in o.outputs:
            n_tok += len(c.token_ids)
            if args.task == "math":
                sc = math_outcome_reward(c.text, r["value"])
            else:
                sc = outcome_reward(c.text, r["aliases"])
            rolls.append({"text": c.text, "n_tokens": len(c.token_ids), "finish": c.finish_reason,
                          **{k: sc[k] for k in ("answer", "format_ok", "correct", "reward")}})
        f.write(json.dumps({**r, "prompt": p, "rollouts": rolls}, ensure_ascii=False) + "\n")
meta = {"model": args.model, "lora": args.lora, "task": args.task, "levels": args.levels,
        "data": args.data, "start": args.start, "limit": args.limit, "n_rows": len(rows),
        "n": args.n, "temperature": args.temperature, "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty, "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len, "seed": args.seed,
        "seconds": round(dt, 1), "generated_tokens": n_tok}
Path(args.out + ".meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta))
