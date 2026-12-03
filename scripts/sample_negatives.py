"""Hard-negative answer pool for CPMI: sample direct (non-thinking) answers from the
initial model and keep the most frequent wrong ones, as in CPMI's model-sampled
negatives. Wrong = no TriviaQA alias matches."""
import argparse
import json
from collections import Counter

from vllm import LLM, SamplingParams

from sfr.data import load
from sfr.reward import is_correct, normalize

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--limit", type=int, default=1000)
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--keep", type=int, default=4)
ap.add_argument("--gpu_mem", type=float, default=0.5)
args = ap.parse_args()

rows = load(args.data)[args.start: args.start + args.limit]
llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem, max_model_len=1024, seed=0)
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template(
    [{"role": "user", "content": f"Answer the trivia question with only the answer, no explanation.\nQuestion: {r['question']}"}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
sp = SamplingParams(n=args.n, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=24, seed=0)
outs = llm.generate(prompts, sp)
with open(args.out, "w") as f:
    for r, o in zip(rows, outs):
        cnt, surface = Counter(), {}
        for c in o.outputs:
            a = c.text.strip().split("\n")[0].strip().rstrip(".")
            if not a or is_correct(a, r["aliases"]):
                continue
            k = normalize(a)
            if not k:
                continue
            cnt[k] += 1
            surface.setdefault(k, a)
        negs = [surface[k] for k, _ in cnt.most_common(args.keep)]
        f.write(json.dumps({"qid": r["qid"], "negatives": negs, "n_wrong": sum(cnt.values())}, ensure_ascii=False) + "\n")
print("done")
