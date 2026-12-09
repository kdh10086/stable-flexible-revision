"""Blind cross-family LLM judge (Gemma-4-31B-it) for Math retraction episodes.

Evaluates 100 stratified episodes from distinct questions (blind to delta, online
signals, and final rollout correctness). Computes binary agreement, Cohen's kappa,
3-way agreement, and exact AUROC for post-hoc delta (exact_complement and optional
static_cpmi) AND every generation-time observable online signal on the exact same
100 judge labels.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from vllm import LLM, SamplingParams

from sfr.data import load

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--rollouts", required=True)
ap.add_argument("--labeled", nargs="+", required=True)
ap.add_argument("--static_labeled", nargs="*", default=[], help="optional static_cpmi labeled jsonls for AUROC comparison")
ap.add_argument("--tau", type=float, default=0.25)
ap.add_argument("--n_good", type=int, default=40)
ap.add_argument("--n_idle", type=int, default=30)
ap.add_argument("--n_harmful", type=int, default=30)
ap.add_argument("--out_jsonl", required=True)
ap.add_argument("--out_summary", required=True)
ap.add_argument("--gpu_mem", type=float, default=0.80)
ap.add_argument("--max_model_len", type=int, default=8192)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()


def compute_auroc(y_true, y_score):
    """Exact Mann-Whitney U AUROC (pure numpy, handles ties via average ranks)."""
    pairs = [(int(y), float(s)) for y, s in zip(y_true, y_score) if s is not None and np.isfinite(s)]
    pos = [s for y, s in pairs if y == 1]
    neg = [s for y, s in pairs if y == 0]
    if not pos or not neg:
        return None
    n_p, n_n = len(pos), len(neg)
    all_vals = np.array([s for _, s in pairs], dtype=float)
    all_y = np.array([y for y, _ in pairs], dtype=int)
    order = np.argsort(all_vals)
    ranks = np.empty_like(all_vals)
    sorted_v = all_vals[order]
    i = 0
    while i < len(sorted_v):
        j = i + 1
        while j < len(sorted_v) and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0  # 1-based rank
        ranks[order[i:j]] = avg_r
        i = j
    rank_sum_pos = ranks[all_y == 1].sum()
    return float((rank_sum_pos - n_p * (n_p + 1) / 2.0) / (n_p * n_n))


def cohen_kappa(pred_good, true_good):
    n = len(pred_good)
    if n == 0:
        return 0.0
    agr = sum(a == b for a, b in zip(pred_good, true_good)) / n
    p1 = sum(pred_good) / n
    p2 = sum(true_good) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return float((agr - pe) / (1 - pe)) if pe < 1.0 else 0.0


R = {q["qid"]: q for q in load(args.rollouts)}

static_map = {}
for sf in args.static_labeled:
    for l in open(sf):
        q = json.loads(l)
        for ri, r in enumerate(q["rollouts"]):
            for ei, e in enumerate(r["episodes"]):
                static_map[(q["qid"], ri, e["start"], e["end"])] = e["delta"]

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

SYSTEM_PROMPT = """You are evaluating a single self-retraction / self-revisit span inside a language model's chain-of-thought for a math problem.
You are given:
1. The math problem and its gold (correct) final answer.
2. The model's thinking right BEFORE the retraction span.
3. The retraction span itself.

Classify the retraction span into EXACTLY ONE of three labels based on how this span alone changes progress toward the gold answer:
- GOOD: The span moves mathematical reasoning closer to the correct solution (e.g., catches and fixes an arithmetic, algebraic, or logical error; discards an incorrect candidate/approach in favor of a valid one; or resolves genuine ambiguity toward the right answer).
- IDLE: The span makes no meaningful progress toward or away from the gold answer (e.g., generic hesitation like "Wait, let me double-check", redundantly re-checking an already-correct calculation or answer without adding new progress, or circular rambling without correcting an error).
- HARMFUL: The span moves reasoning away from the gold answer (e.g., doubts or abandons a correct intermediate value or final answer, introduces a new arithmetic/logical error, or commits to a wrong approach/answer).

Respond with ONLY a valid JSON object on one line:
{"label": "GOOD" | "IDLE" | "HARMFUL", "reason": "<one concise sentence>"}"""


def build_user_prompt(qid, ri, e):
    q = R[qid]
    text = q["rollouts"][ri]["text"]
    before = text[: e["start"]].replace("<think>", "", 1).strip()
    if len(before) > 2000:
        before = "... " + before[-2000:]
    span = e["text"].strip()
    return (
        f"Math Problem: {q['question']}\n"
        f"Gold final answer: {q['value']}\n\n"
        f"Thinking BEFORE the retraction span:\n{before}\n\n"
        f"Retraction span to evaluate:\n{span}\n\n"
        f'Output JSON: {{"label": "GOOD" | "IDLE" | "HARMFUL", "reason": "..."}}'
    )


llm = LLM(
    model=args.model,
    dtype="bfloat16",
    gpu_memory_utilization=args.gpu_mem,
    max_model_len=args.max_model_len,
    limit_mm_per_prompt={"image": 0, "video": 0},
    seed=args.seed,
)
tok = llm.get_tokenizer()

prompts = []
for kind, qid, ri, ei, e in selected:
    msgs = [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + build_user_prompt(qid, ri, e)}]
    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

sp_cfg = SamplingParams(temperature=0.0, max_tokens=160, seed=args.seed)
outs = llm.generate(prompts, sp_cfg)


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


ONLINE_KEYS = (
    "onset_entropy", "ep_mean_entropy",
    "pre_first_entropy", "post_first_entropy", "self_cert_first_delta",
    "pre_first_maxp", "post_first_maxp", "maxp_first_delta",
    "pre_seq_entropy", "post_seq_entropy", "self_cert_seq_delta",
    "pre_seq_conf", "post_seq_conf", "seq_conf_delta",
    "pre_greedy_ans", "post_greedy_ans", "redundant_recheck",
)

rows = []
for idx, ((cpmi_kind, qid, ri, ei, e), o) in enumerate(zip(selected, outs)):
    raw = o.outputs[0].text
    j_lab, j_reason = parse_label(raw)
    q = R[qid]
    before = q["rollouts"][ri]["text"][: e["start"]].replace("<think>", "", 1).strip()
    row = {
        "idx": idx,
        "qid": qid,
        "level": q.get("level"),
        "subject": q.get("subject"),
        "question": q["question"],
        "gold": q["value"],
        "rollout": ri,
        "ep_idx": ei,
        "start": e["start"],
        "end": e["end"],
        "cpmi_kind": cpmi_kind,
        "cpmi_bin": "good" if cpmi_kind == "good" else "bad",
        "delta": e["delta"],
        "gold_term": e["gold_term"],
        "neg_term": e["neg_term"],
        "static_cpmi_delta": e.get("static_cpmi_delta", static_map.get((qid, ri, e["start"], e["end"]))),
        "marker": e["marker"],
        "before_tail": before[-600:],
        "span": e["text"].strip(),
        "judge_label": j_lab,
        "judge_bin": ("good" if j_lab == "good" else ("bad" if j_lab in ("idle", "harmful") else "parse_error")),
        "judge_reason": j_reason,
        "judge_raw": raw,
    }
    for ok in ONLINE_KEYS:
        if ok in e:
            row[ok] = e[ok]
    rows.append(row)

Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
with open(args.out_jsonl, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

valid = [r for r in rows if r["judge_label"] in ("good", "idle", "harmful")]
y_good = [1 if r["judge_bin"] == "good" else 0 for r in valid]
y_harm = [1 if r["judge_label"] == "harmful" else 0 for r in valid]

# Evaluate post-hoc delta at multiple taus
delta_by_tau = {}
for t in (0.05, 0.25, 0.5, 1.0):
    pred_g = [r["delta"] > t for r in valid]
    pred_3 = [("good" if r["delta"] > t else ("harmful" if r["delta"] < -t else "idle")) for r in valid]
    bin_agr = sum(a == bool(b) for a, b in zip(pred_g, y_good)) / max(1, len(valid))
    three_agr = sum(a == r["judge_label"] for a, r in zip(pred_3, valid)) / max(1, len(valid))
    kap = cohen_kappa(pred_g, [bool(y) for y in y_good])
    # Conditional directional agreement on non-idle (both scorer and judge non-idle)
    cond_pairs = [(p, r["judge_label"]) for p, r in zip(pred_3, valid) if p != "idle" and r["judge_label"] != "idle"]
    cond_agr = sum(a == b for a, b in cond_pairs) / max(1, len(cond_pairs)) if cond_pairs else None
    delta_by_tau[str(t)] = {
        "binary_agreement": round(bin_agr, 4),
        "binary_kappa": round(kap, 4),
        "three_way_agreement": round(three_agr, 4),
        "cond_good_vs_harm_agr": round(cond_agr, 4) if cond_agr is not None else None,
        "cond_n": len(cond_pairs),
        "by_kind_judge_good_rate": {
            k: round(sum(r["judge_label"] == "good" for p, r in zip(pred_3, valid) if p == k) /
                     max(1, sum(p == k for p in pred_3)), 4)
            for k in ("good", "idle", "harmful")
        },
    }

# Signal AUROC table (higher score -> predicts GOOD; also report 1-AUROC if inverted / predicts BAD)
# Expected sign (+1 = higher predicts GOOD, -1 = higher predicts BAD)
signal_specs = [
    ("delta (exact_complement)", "delta", +1),
    ("static_cpmi_delta", "static_cpmi_delta", +1),
    ("not_redundant_recheck", "redundant_recheck", -1),
    ("onset_entropy", "onset_entropy", +1),
    ("ep_mean_entropy", "ep_mean_entropy", +1),
    ("pre_first_entropy", "pre_first_entropy", +1),
    ("pre_seq_entropy", "pre_seq_entropy", +1),
    ("self_cert_first_delta", "self_cert_first_delta", +1),
    ("self_cert_seq_delta", "self_cert_seq_delta", +1),
    ("maxp_first_delta", "maxp_first_delta", +1),
    ("seq_conf_delta", "seq_conf_delta", +1),
    ("neg_pre_first_maxp", "pre_first_maxp", -1),
    ("neg_pre_seq_conf", "pre_seq_conf", -1),
]
signal_aurocs = {}
for name, key, sign in signal_specs:
    vals = []
    for r in valid:
        v = r.get(key)
        if v is None:
            vals.append(None)
        elif isinstance(v, bool):
            vals.append(float(sign * (1.0 if v else 0.0)))
        else:
            vals.append(float(sign * v))
    auroc_g = compute_auroc(y_good, vals)
    auroc_h = compute_auroc(y_harm, [(-v if v is not None else None) for v in vals])
    # Also compute best binary threshold agreement & kappa on this 100-item judge set (in-sample diagnostic)
    valid_pairs = [(v, bool(yg)) for v, yg in zip(vals, y_good) if v is not None]
    best_agr, best_kap, best_thr = None, None, None
    if valid_pairs:
        uniq = sorted({v for v, _ in valid_pairs})
        for thr in uniq:
            preds = [v > thr for v, _ in valid_pairs]
            agr = sum(p == yg for p, (_, yg) in zip(preds, valid_pairs)) / len(valid_pairs)
            kap = cohen_kappa(preds, [yg for _, yg in valid_pairs])
            if best_kap is None or kap > best_kap:
                best_kap, best_agr, best_thr = kap, agr, thr
    signal_aurocs[name] = {
        "auroc_good_vs_bad": round(auroc_g, 4) if auroc_g is not None else None,
        "auroc_harmful_vs_rest": round(auroc_h, 4) if auroc_h is not None else None,
        "best_insample_kappa": round(best_kap, 4) if best_kap is not None else None,
        "best_insample_bin_agr": round(best_agr, 4) if best_agr is not None else None,
        "best_insample_signed_thr": round(best_thr, 4) if best_thr is not None else None,
    }

# Direct binary stats for redundant_recheck (zero free parameters!)
red_valid = [r for r in valid if r.get("redundant_recheck") is not None]
red_stats = None
if red_valid:
    pred_good_nr = [not bool(r["redundant_recheck"]) for r in red_valid]
    yg_nr = [r["judge_bin"] == "good" for r in red_valid]
    red_true = [r for r in red_valid if r["redundant_recheck"]]
    red_false = [r for r in red_valid if not r["redundant_recheck"]]
    red_stats = {
        "n_redundant": len(red_true),
        "n_non_redundant": len(red_false),
        "binary_agreement": round(sum(a == b for a, b in zip(pred_good_nr, yg_nr)) / len(red_valid), 4),
        "binary_kappa": round(cohen_kappa(pred_good_nr, yg_nr), 4),
        "judge_good_rate_if_redundant": round(sum(r["judge_label"] == "good" for r in red_true) / max(1, len(red_true)), 4),
        "judge_good_rate_if_non_redundant": round(sum(r["judge_label"] == "good" for r in red_false) / max(1, len(red_false)), 4),
        "judge_idle_rate_if_redundant": round(sum(r["judge_label"] == "idle" for r in red_true) / max(1, len(red_true)), 4),
        "judge_harm_rate_if_redundant": round(sum(r["judge_label"] == "harmful" for r in red_true) / max(1, len(red_true)), 4),
    }

summary = {
    "model": args.model,
    "tau_sampling": args.tau,
    "n_total": len(rows),
    "n_valid": len(valid),
    "n_distinct_qids": len({r["qid"] for r in valid}),
    "judge_label_counts": dict(Counter(r["judge_label"] for r in valid)),
    "delta_by_tau": delta_by_tau,
    "redundant_recheck_zero_param": red_stats,
    "signal_aurocs": signal_aurocs,
}
Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
Path(args.out_summary).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(json.dumps(summary, indent=2, ensure_ascii=False))
