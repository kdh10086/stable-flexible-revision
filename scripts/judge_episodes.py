"""Local LLM-as-a-judge validation of CPMI good / idle / harmful retraction labels.

Uses a family-distinct local model (e.g. Gemma-4-31B-it) blind to CPMI delta and final
rollout correctness. Samples stratified episodes from distinct questions, classifies each
as GOOD / IDLE / HARMFUL, computes agreement with CPMI (binary good vs bad, and 3-way),
and writes a blind 30-case review sheet for human verification.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from vllm import LLM, SamplingParams

from sfr.data import load

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--rollouts", required=True)
ap.add_argument("--labeled", nargs="+", required=True)
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--n_good", type=int, default=50)
ap.add_argument("--n_idle", type=int, default=25)
ap.add_argument("--n_harmful", type=int, default=25)
ap.add_argument("--n_human_each", type=int, default=10, help="per class (good/idle/harmful) for blind sheet")
ap.add_argument("--out_jsonl", required=True)
ap.add_argument("--out_summary", required=True)
ap.add_argument("--human_md", required=True)
ap.add_argument("--human_key", required=True)
ap.add_argument("--gpu_mem", type=float, default=0.80)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

R = {q["qid"]: q for q in load(args.rollouts)}
pools = {"good": [], "idle": [], "harmful": []}
for f in args.labeled:
    for l in open(f):
        q = json.loads(l)
        for ri, r in enumerate(q["rollouts"]):
            for ei, e in enumerate(r["episodes"]):
                d = e["delta"]
                k = "good" if d > args.tau else ("harmful" if d < -args.tau else "idle")
                pools[k].append((q["qid"], ri, ei, e))

rng = random.Random(args.seed)
used_qids = set()
selected = []
for kind, target_n in [("good", args.n_good), ("idle", args.n_idle), ("harmful", args.n_harmful)]:
    cand = pools[kind][:]
    rng.shuffle(cand)
    picked = []
    # Prefer distinct questions across the entire sample
    for item in cand:
        if item[0] not in used_qids:
            picked.append((kind, *item))
            used_qids.add(item[0])
            if len(picked) >= target_n:
                break
    if len(picked) < target_n:
        for item in cand:
            if (kind, *item) not in picked:
                picked.append((kind, *item))
                if len(picked) >= target_n:
                    break
    selected.extend(picked)

rng.shuffle(selected)

SYSTEM_PROMPT = """You are evaluating a single self-retraction / self-revisit span inside a language model's chain-of-thought for a trivia question.
You are given:
1. The trivia question and its gold (correct) answer.
2. The model's thinking right BEFORE the retraction span.
3. The retraction span itself.

Classify the retraction span into EXACTLY ONE of three labels based on how this span alone changes progress toward the gold answer:
- GOOD: The span moves reasoning closer to the gold answer (for example: recalls or narrows toward the correct answer, discards an incorrect candidate in favor of the correct direction, or corrects a factual mistake toward the gold answer).
- IDLE: The span makes no meaningful progress toward or away from the gold answer (for example: generic hesitation like "Wait, let me think...", repeating the question or same uncertainty, circularly re-checking without new useful progress, or rambling between unrelated wrong guesses).
- HARMFUL: The span moves reasoning away from the gold answer (for example: doubts or abandons the correct answer, introduces a misleading false claim, or commits to a wrong answer).

Respond with ONLY a valid JSON object on one line:
{"label": "GOOD" | "IDLE" | "HARMFUL", "reason": "<one concise sentence>"}"""


def build_user_prompt(qid, ri, e):
    q = R[qid]
    text = q["rollouts"][ri]["text"]
    before = text[: e["start"]].replace("<think>", "", 1).strip()
    if len(before) > 1200:
        before = "... " + before[-1200:]
    span = e["text"].strip()
    aliases = q["aliases"][:6]
    return (
        f"Question: {q['question']}\n"
        f"Gold answer: {q['value']} (aliases: {', '.join(aliases)})\n\n"
        f"Thinking BEFORE the retraction span:\n{before}\n\n"
        f"Retraction span to evaluate:\n{span}\n\n"
        f'Output JSON: {{"label": "GOOD" | "IDLE" | "HARMFUL", "reason": "..."}}'
    )


llm = LLM(
    model=args.model,
    dtype="bfloat16",
    gpu_memory_utilization=args.gpu_mem,
    max_model_len=4096,
    limit_mm_per_prompt={"image": 0, "video": 0},
    seed=args.seed,
)
tok = llm.get_tokenizer()

prompts = []
for kind, qid, ri, ei, e in selected:
    msgs = [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + build_user_prompt(qid, ri, e)}]
    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

sp = SamplingParams(temperature=0.0, max_tokens=160, seed=args.seed)
outs = llm.generate(prompts, sp)


def parse_label(raw: str):
    raw_s = raw.strip()
    m = re.search(r"\{.*?\}", raw_s, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            lab = str(obj.get("label", "")).strip().upper()
            if lab in ("GOOD", "IDLE", "HARMFUL"):
                return lab.lower(), str(obj.get("reason", "")).strip()
        except Exception:
            pass
    m2 = re.search(r"\b(GOOD|IDLE|HARMFUL)\b", raw_s, re.I)
    if m2:
        return m2.group(1).lower(), raw_s[:200]
    return "parse_error", raw_s[:200]


rows = []
for idx, ((cpmi_kind, qid, ri, ei, e), o) in enumerate(zip(selected, outs)):
    raw = o.outputs[0].text
    j_lab, j_reason = parse_label(raw)
    q = R[qid]
    before = q["rollouts"][ri]["text"][: e["start"]].replace("<think>", "", 1).strip()
    rows.append({
        "idx": idx,
        "qid": qid,
        "question": q["question"],
        "gold": q["value"],
        "aliases": q["aliases"][:6],
        "rollout": ri,
        "ep_idx": ei,
        "cpmi_kind": cpmi_kind,
        "cpmi_bin": "good" if cpmi_kind == "good" else "bad",
        "delta": e["delta"],
        "gold_term": e["gold_term"],
        "neg_term": e["neg_term"],
        "marker": e["marker"],
        "before_tail": before[-600:],
        "span": e["text"].strip(),
        "judge_label": j_lab,
        "judge_bin": ("good" if j_lab == "good" else ("bad" if j_lab in ("idle", "harmful") else "parse_error")),
        "judge_reason": j_reason,
        "judge_raw": raw,
    })

Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
with open(args.out_jsonl, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

valid = [r for r in rows if r["judge_label"] in ("good", "idle", "harmful")]
bin_agree = sum(r["cpmi_bin"] == r["judge_bin"] for r in valid) / max(1, len(valid))
three_agree = sum(r["cpmi_kind"] == r["judge_label"] for r in valid) / max(1, len(valid))

# Cohen's kappa (binary)
p_c_g = sum(r["cpmi_bin"] == "good" for r in valid) / max(1, len(valid))
p_j_g = sum(r["judge_bin"] == "good" for r in valid) / max(1, len(valid))
pe = p_c_g * p_j_g + (1 - p_c_g) * (1 - p_j_g)
kappa_bin = (bin_agree - pe) / (1 - pe) if pe < 1 else 0.0

conf3 = Counter((r["cpmi_kind"], r["judge_label"]) for r in valid)
conf2 = Counter((r["cpmi_bin"], r["judge_bin"]) for r in valid)

# Also check strong-margin subset (|delta| > 0.2)
strong = [r for r in valid if abs(r["delta"]) > 0.2]
strong_bin_agree = sum(r["cpmi_bin"] == r["judge_bin"] for r in strong) / max(1, len(strong))

summary = {
    "model": args.model,
    "tau": args.tau,
    "n_total": len(rows),
    "n_valid": len(valid),
    "binary_agreement": round(bin_agree, 4),
    "binary_kappa": round(kappa_bin, 4),
    "three_way_agreement": round(three_agree, 4),
    "strong_margin_n": len(strong),
    "strong_margin_binary_agreement": round(strong_bin_agree, 4),
    "confusion_2x2": {f"cpmi_{a}__judge_{b}": c for (a, b), c in sorted(conf2.items())},
    "confusion_3x3": {f"cpmi_{a}__judge_{b}": c for (a, b), c in sorted(conf3.items())},
    "by_cpmi_kind_judge_good_rate": {
        k: round(sum(r["judge_label"] == "good" for r in valid if r["cpmi_kind"] == k) /
                 max(1, sum(r["cpmi_kind"] == k for r in valid)), 4)
        for k in ("good", "idle", "harmful")
    },
    "by_cpmi_kind_judge_harmful_rate": {
        k: round(sum(r["judge_label"] == "harmful" for r in valid if r["cpmi_kind"] == k) /
                 max(1, sum(r["cpmi_kind"] == k for r in valid)), 4)
        for k in ("good", "idle", "harmful")
    },
}
Path(args.out_summary).write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print(json.dumps(summary, indent=1, ensure_ascii=False))

# Export blind 30-case human check sheet (balanced across good / idle / harmful)
human_items = []
for k in ("good", "idle", "harmful"):
    sub = [r for r in valid if r["cpmi_kind"] == k]
    human_items.extend(sub[: args.n_human_each])
rng2 = random.Random(args.seed + 101)
rng2.shuffle(human_items)

Path(args.human_md).parent.mkdir(parents=True, exist_ok=True)
with open(args.human_md, "w") as f:
    f.write("# 철회 라벨 직접 확인 시트 (30건, 블라인드)\n\n")
    f.write("각 사례의 철회 구간이 정답에 기여했는지 `G`(좋음) / `I`(헛돔) / `H`(해로움) 중 하나로 표시해 주세요.\n")
    f.write("예: `1:G, 2:I, 3:H, ...` 처럼 번호와 기호만 답해 주시면 됩니다.\n\n")
    for i, r in enumerate(human_items, 1):
        f.write(f"## #{i}\n")
        f.write(f"- **질문:** {r['question']}\n")
        f.write(f"- **정답:** {r['gold']}\n")
        f.write(f"- **직전 생각 (끝부분):**\n> {r['before_tail'].replace(chr(10), ' ')}\n")
        f.write(f"- **철회 구간:**\n> **{r['span'].replace(chr(10), ' ')}**\n\n")

Path(args.human_key).write_text(json.dumps(
    [{"num": i, "qid": r["qid"], "rollout": r["rollout"], "ep_idx": r["ep_idx"],
      "cpmi_kind": r["cpmi_kind"], "cpmi_bin": r["cpmi_bin"], "delta": r["delta"],
      "judge_label": r["judge_label"], "judge_bin": r["judge_bin"], "judge_reason": r["judge_reason"]}
     for i, r in enumerate(human_items, 1)],
    indent=1, ensure_ascii=False,
))
print(f"wrote blind human sheet ({len(human_items)} items) -> {args.human_md}")
