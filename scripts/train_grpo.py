"""Lightweight GRPO with LoRA (toy scale) for the retraction conditions.

One process, one GPU: vLLM generates rollouts with the current LoRA adapter, the policy
(transformers + PEFT) takes one on-policy gradient step per batch, then saves the adapter
for the next rollout. Outcome reward, batch size, group size, temperature and generation
length follow Atmakuru & Goyal (2026). Retraction spans get a condition-dependent offset
(sfr.advantage). Contributions are scored with the frozen initial model (adapter disabled).
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from sfr.advantage import CONDITIONS, batch_span_offsets, group_advantages, token_advantages
from sfr.cpmi import CPMIScorer
from sfr.data import load
from sfr.prompts import chat_prompt
from sfr.retraction import body_start_offset, find_episodes
from sfr.reward import is_correct, normalize, outcome_reward

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--train_data", required=True)
ap.add_argument("--negatives", default=None)
ap.add_argument("--condition", choices=CONDITIONS, required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--limit", type=int, default=3609)
ap.add_argument("--batch_q", type=int, default=8)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--lora_r", type=int, default=32)
ap.add_argument("--lora_alpha", type=int, default=64)
ap.add_argument("--lam", type=float, default=0.35)
ap.add_argument("--tau", type=float, default=0.25)
ap.add_argument("--scale", type=float, default=2.0)
ap.add_argument("--kl_coef", type=float, default=0.04, help="Schulman k3 KL penalty vs frozen base")
ap.add_argument("--score_mode", choices=("exact_complement", "static_cpmi"), default="exact_complement")
ap.add_argument("--micro_bs", type=int, default=4)
ap.add_argument("--n_ckpt", type=int, default=8)
ap.add_argument("--vllm_mem", type=float, default=0.30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_steps", type=int, default=-1, help="debug: stop early")
ap.add_argument("--resume", action="store_true", help="resume from adapter_latest & train_log.jsonl")
args = ap.parse_args()

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
out = Path(args.out_dir); (out / "rollouts").mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps(vars(args), indent=1))
data = load(args.train_data)[: args.limit]
random.Random(args.seed).shuffle(data)
neg_pool = {}
if args.negatives:
    for l in open(args.negatives):
        r = json.loads(l); neg_pool[r["qid"]] = r["negatives"]

tok = AutoTokenizer.from_pretrained(args.model)
llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.vllm_mem, max_model_len=2048,
          enable_lora=True, max_lora_rank=args.lora_r, max_loras=1, max_cpu_loras=2,
          enable_prefix_caching=True, seed=args.seed)
base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base.enable_input_require_grads()
adapter_dir = out / "adapter_latest"
start_step = 0
if args.resume and adapter_dir.exists() and (out / "train_log.jsonl").exists():
    prev_logs = [json.loads(l) for l in open(out / "train_log.jsonl") if l.strip()]
    if prev_logs:
        start_step = prev_logs[-1]["step"]
    policy = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
    print(f"resumed from step {start_step} ({adapter_dir})", flush=True)
else:
    policy = get_peft_model(base, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
scorer = CPMIScorer(model=policy, tokenizer=tok, mode=args.score_mode)

n_steps = math.ceil(len(data) / args.batch_q)
if args.max_steps > 0:
    n_steps = min(n_steps, args.max_steps)
ckpt_steps = {round(n_steps * (k + 1) / args.n_ckpt) for k in range(args.n_ckpt)}
sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=1.0, top_k=-1,
                    max_tokens=args.max_tokens, seed=args.seed)
log_f = open(out / "train_log.jsonl", "a")


def char_spans(text, ids):
    ids = list(ids)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] == ids:
        return enc["offset_mapping"]
    if ids and ids[-1] == tok.eos_token_id and enc["input_ids"] == ids[:-1]:
        return enc["offset_mapping"] + [(len(text), len(text))]
    spans, prev = [], 0
    for k in range(len(ids)):
        cur = len(tok.decode(ids[: k + 1], skip_special_tokens=True))
        spans.append((prev, cur)); prev = cur
    return spans


for step in range(start_step + 1, n_steps + 1):
    t0 = time.time()
    batch = data[(step - 1) * args.batch_q: step * args.batch_q]
    prompts = [chat_prompt(tok, q["question"]) for q in batch]
    lreq = LoRARequest(f"s{step}", step, str(adapter_dir)) if adapter_dir.exists() else None
    outs = llm.generate(prompts, sp, lora_request=lreq, use_tqdm=False)
    t_gen = time.time() - t0

    # ---- rewards, episodes, contributions (frozen initial model) ----
    policy.eval()
    batch_items = []
    with policy.disable_adapter():
        for q, o in zip(batch, outs):
            rolls = [(c.text, list(c.token_ids), c.finish_reason, outcome_reward(c.text, q["aliases"])) for c in o.outputs]
            negs, seen = [], set()
            for a in neg_pool.get(q["qid"], []) + [sc["answer"] for _, _, _, sc in rolls if sc["format_ok"] and not sc["correct"] and sc["answer"]]:
                k = normalize(a)
                if k and k not in seen and not is_correct(a, q["aliases"]):
                    seen.add(k); negs.append(a)
            negs = negs[:4]
            advs = group_advantages([sc["reward"] for _, _, _, sc in rolls])
            for (text, ids, fin, sc), adv in zip(rolls, advs):
                te = text.find("</think>")
                eps = find_episodes(text if te < 0 else text[:te])[:12]
                spans = [(e.start, e.end) for e in eps]
                deltas = [s.delta for s in scorer.score_rollout(o.prompt, text, spans, q["value"], negs,
                                                                aliases=q.get("aliases"))]
                batch_items.append((q, o, text, ids, fin, sc, float(adv), eps, spans, deltas))
    batch_offs = batch_span_offsets(
        args.condition,
        [it[9] for it in batch_items],
        args.lam,
        args.tau,
        args.scale,
        rng=random.Random(args.seed * 100000 + step),
    )
    samples, recs = [], []
    for (q, o, text, ids, fin, sc, adv, eps, spans, deltas), offs in zip(batch_items, batch_offs):
        if args.condition == "penalize_bad_nomarker":
            apply_spans = [(e.start + body_start_offset(e.text), e.end) for e in eps]
        else:
            apply_spans = spans
        tadv = token_advantages(len(ids), char_spans(text, ids), adv, apply_spans, offs)
        samples.append((list(o.prompt_token_ids), ids, tadv))
        recs.append({"qid": q["qid"], "text": text, "answer": sc["answer"], "correct": sc["correct"],
                     "format_ok": sc["format_ok"], "finish": fin,
                     "reward": sc["reward"], "adv": adv, "n_tokens": len(ids),
                     "episodes": [{"start": e.start, "end": e.end, "apply_start": as_,
                                   "marker": e.marker, "delta": d, "offset": f}
                                  for e, (as_, _), d, f in zip(eps, apply_spans, deltas, offs)]})
    t_score = time.time() - t0 - t_gen

    # ---- one on-policy policy-gradient step (token-mean over the whole batch) ----
    policy.train()
    n_resp = sum(len(ids) for _, ids, _ in samples)
    opt.zero_grad(set_to_none=True)
    loss_sum = 0.0
    kl_sum = 0.0
    for i in range(0, len(samples), args.micro_bs):
        mb = samples[i: i + args.micro_bs]
        L = max(len(p) + len(r) for p, r, _ in mb)
        ids = torch.full((len(mb), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(mb), L), dtype=torch.long)
        adv = torch.zeros((len(mb), L), dtype=torch.float32)
        rmask = torch.zeros((len(mb), L), dtype=torch.float32)
        for j, (p, r, a) in enumerate(mb):
            n = len(p) + len(r)
            ids[j, :n] = torch.tensor(p + r); att[j, :n] = 1
            adv[j, len(p): n] = torch.from_numpy(a)
            rmask[j, len(p): n] = 1.0
        ids, att, adv, rmask = ids.cuda(), att.cuda(), adv.cuda(), rmask.cuda()
        logits = policy(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        logp = torch.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        del logits
        a = adv[:, 1:]
        pg_loss = -(a * logp).sum() / n_resp
        if args.kl_coef > 0.0:
            with torch.no_grad(), policy.disable_adapter():
                ref_logits = policy(input_ids=ids, attention_mask=att).logits[:, :-1].float()
                ref_logp = torch.log_softmax(ref_logits, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
                del ref_logits
            diff = (ref_logp - logp).clamp(-10.0, 10.0)
            kl_tok = torch.exp(diff) - diff - 1.0
            kl_loss = (kl_tok * rmask[:, 1:]).sum() / n_resp
            loss = pg_loss + args.kl_coef * kl_loss
            kl_sum += float(kl_loss.detach())
        else:
            loss = pg_loss
        loss.backward()
        loss_sum += float(loss.detach())
        del logp
    gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0))
    opt.step()
    policy.save_pretrained(str(adapter_dir))
    if step in ckpt_steps:
        shutil.copytree(adapter_dir, out / f"ckpt_step{step:04d}", dirs_exist_ok=True)
    t_all = time.time() - t0

    eps_all = [e for r in recs for e in r["episodes"]]
    good = sum(1 for e in eps_all if e["delta"] > args.tau)
    harmful = sum(1 for e in eps_all if e["delta"] < -args.tau)
    idle = len(eps_all) - good - harmful
    entry = {"step": step, "reward": float(np.mean([r["reward"] for r in recs])),
             "acc": float(np.mean([r["correct"] for r in recs])),
             "format_ok": float(np.mean([r["format_ok"] for r in recs])),
             "truncated": float(np.mean([r["finish"] == "length" for r in recs])),
             "len": float(np.mean([r["n_tokens"] for r in recs])),
             "episodes_per_rollout": len(eps_all) / len(recs),
             "good_per_rollout": good / len(recs),
             "bad_per_rollout": (len(eps_all) - good) / len(recs),
             "idle_per_rollout": idle / len(recs),
             "harmful_per_rollout": harmful / len(recs),
             "mean_delta": float(np.mean([e["delta"] for e in eps_all])) if eps_all else 0.0,
             "kl": kl_sum, "loss": loss_sum, "grad_norm": gnorm, "t_gen": round(t_gen, 1), "t_score": round(t_score, 1),
             "t_step": round(t_all, 1)}
    log_f.write(json.dumps(entry) + "\n"); log_f.flush()
    with open(out / "rollouts" / f"step{step:04d}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(entry), flush=True)
print("done", flush=True)
