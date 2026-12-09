"""Hard-negative answer pool for CPMI: sample direct (non-thinking) answers from the
initial model and keep the most frequent wrong ones, as in CPMI's model-sampled
negatives. Supports both `--task triviaqa` (default) and `--task math`."""
import argparse
import json
from collections import Counter
from pathlib import Path

from vllm import LLM, SamplingParams

from sfr.data import load
from sfr.math_task import extract_last_boxed, math_is_correct, normalize_math_str
from sfr.reward import is_correct, normalize

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--task", choices=("triviaqa", "math"), default="triviaqa")
ap.add_argument("--levels", default=None)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--limit", type=int, default=1000)
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--keep", type=int, default=4)
ap.add_argument("--gpu_mem", type=float, default=0.5)
args = ap.parse_args()

rows = load(args.data)
if args.levels:
    keep_lvls = {int(x.strip()) for x in args.levels.split(",") if x.strip()}
    rows = [r for r in rows if r.get("level") in keep_lvls]
rows = rows[args.start: args.start + args.limit]

llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem, max_model_len=2048, seed=0)
tok = llm.get_tokenizer()
if args.task == "math":
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": f"Output only the final mathematical answer, with no explanation.\nProblem: {r['question']}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
else:
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": f"Answer the trivia question with only the answer, no explanation.\nQuestion: {r['question']}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]

sp = SamplingParams(n=args.n, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=24, seed=0)
outs = llm.generate(prompts, sp)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    for r, o in zip(rows, outs):
        cnt, surface = Counter(), {}
        for c in o.outputs:
            raw = c.text.strip().split("\n")[0].strip().rstrip(".")
            if args.task == "math":
                bx = extract_last_boxed(raw)
                a = bx.strip() if bx else raw
                if not a or len(a) > 60 or math_is_correct(a, r["value"]):
                    continue
                k = normalize_math_str(a)
            else:
                a = raw
                if not a or is_correct(a, r["aliases"]):
                    continue
                k = normalize(a)
            if not k:
                continue
            cnt[k] += 1
            surface.setdefault(k, a)
        negs = [surface[k] for k, _ in cnt.most_common(args.keep)]
        f.write(json.dumps({"qid": r["qid"], "negatives": negs, "n_wrong": sum(cnt.values())}, ensure_ascii=False) + "\n")
print("done", len(rows))
