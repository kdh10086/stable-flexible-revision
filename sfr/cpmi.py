"""Contrastive step contribution (CPMI & Exact-Complement CPMI) for retraction spans.

Two scoring modes are implemented:

1. `exact_complement` (default; validated for open-ended QA retractions):
   Replaces the static hard-negative pool with the exact complement (1 - P(A*)),
   aggregated over prefix-free canonical gold answer aliases A*_pf:

       lp_g(c)  = log sum_{a in A*_pf} P(a | prefix[:c] + ANSWER_OPEN)
       gold_term = lp_g(c1) - lp_g(c0)
       neg_term  = log(1 - exp(lp_g(c1))) - log(1 - exp(lp_g(c0)))
       delta     = gold_term - neg_term = logit(P_1) - logit(P_0)

   Because A*_pf is prefix-free in token space, the events are mutually exclusive
   and sum_a P(a) <= 1 is an exact lower bound on P(correct | prefix). This avoids
   two open-ended QA failure modes of static-pool CPMI: (i) TriviaQA ALL-CAPS /
   alias surface-form mismatches, and (ii) sign inversion when a harmful retraction
   hallucinates an off-pool wrong entity that depresses static negatives more than
   the gold answer.

2. `static_cpmi`:
   Re-implementation of Lee et al. (ACL 2026), "Efficient Process Reward Modeling
   via Contrastive Mutual Information" (https://aclanthology.org/2026.acl-long.1744/,
   reference: https://github.com/nakyungLee20/CPMI):

       delta(step) = [LP(A* | <=step) - LP(A* | <step)]
                     - mean_m [LP(A~_m | <=step) - LP(A~_m | <step)]

Efficiency: each rollout is encoded once; the KV cache is sliced and all unique
cut points are evaluated in batched forward passes with per-row attention masks
and RoPE position_ids.
"""
import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ANSWER_OPEN = "\n</think>\n\n<answer>"
ANSWER_CLOSE = "</answer>"
_ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+", re.I)


@dataclass
class SpanScore:
    delta: float
    gold_term: float
    neg_term: float


def _lse(xs: Sequence[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _log1mexp(lp: float) -> float:
    """Numerically stable log(1 - exp(lp)) for lp <= 0."""
    p = min(max(math.exp(min(lp, 0.0)), 1e-12), 1.0 - 1e-7)
    return math.log(1.0 - p)


def prefix_free_gold_variants(gold: str, aliases: Optional[Sequence[str]], tok,
                              max_variants: int = 6) -> List[List[int]]:
    """Build a small prefix-free set of tokenized canonical gold answer variants.

    Prioritizes `gold` (fixing ALL-CAPS TriviaQA strings, plus lowercase and
    article-stripped forms), then fills remaining slots with the shortest ASCII
    TriviaQA aliases. Enforces token-level prefix-freeness so P(a) sum is
    mutually exclusive without forcing `</answer>` immediately after short names.
    """
    v = gold.strip()
    min_len = 1 if len(v) <= 2 else 2

    def forms(s: str) -> List[str]:
        s = s.strip()
        if not s:
            return []
        out = []
        if s.isupper() and len(s) > 3:
            out.append(s.title())
        out.append(s)
        out.append(s.lower())
        stripped = _ARTICLE_RE.sub("", s).strip()
        if stripped and stripped != s:
            if stripped.isupper() and len(stripped) > 3:
                out.append(stripped.title())
            out.append(stripped)
            out.append(stripped.lower())
        return out

    primary = forms(v)
    secondary = []
    if aliases:
        for a in sorted(aliases, key=len):
            a = a.strip()
            if len(a) < min_len or len(a) > 60 or not a.isascii():
                continue
            secondary.extend(forms(a))

    def to_toks(strings: Sequence[str]):
        res, seen = [], set()
        for s in strings:
            ids = tuple(tok(s, add_special_tokens=False)["input_ids"])
            if ids and ids not in seen:
                seen.add(ids)
                res.append(ids)
        return res

    # Keep primary variants first (shortest first within primary), then secondary
    prim_toks = sorted(to_toks(primary), key=len)
    sec_toks = sorted(to_toks(secondary), key=len)

    kept: List[tuple] = []
    for ids in prim_toks + sec_toks:
        if any(ids[:len(k)] == k for k in kept):
            continue
        # If this new sequence is a strict prefix of an already-kept sequence,
        # replace the longer ones so the set stays prefix-free and covers more continuations.
        kept = [k for k in kept if k[:len(ids)] != ids]
        kept.append(ids)
        if len(kept) >= max_variants:
            break
    if not kept:
        kept = [tuple(tok(v, add_special_tokens=False)["input_ids"])]
    return [list(k) for k in kept]


class CPMIScorer:
    def __init__(self, model_path: str = None, device: str = "cuda", dtype=torch.bfloat16,
                 model=None, tokenizer=None, mode: str = "exact_complement",
                 max_gold_variants: int = 6):
        """Either load a frozen model from `model_path`, or reuse an existing `model`
        (e.g. the policy with its LoRA adapter disabled by the caller)."""
        if mode not in ("exact_complement", "static_cpmi"):
            raise ValueError(f"Unknown CPMI mode: {mode}")
        if model is None:
            self.tok = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        else:
            self.tok, self.model = tokenizer, model
        self.device = device
        self.mode = mode
        self.max_gold_variants = max_gold_variants
        self.open_ids = self.tok(ANSWER_OPEN, add_special_tokens=False)["input_ids"]

    def _target_ids(self, ans: str) -> List[int]:
        return self.tok(ans.strip() + ANSWER_CLOSE, add_special_tokens=False)["input_ids"]

    def _char_to_tok(self, offsets, cut_char: int) -> int:
        """Number of tokens that start before cut_char."""
        n = 0
        for s, _ in offsets:
            if s < cut_char:
                n += 1
            else:
                break
        return n

    @torch.no_grad()
    def _answer_logprobs_batch(self, kv, cuts: List[int], targets: List[List[int]],
                               chunk_cuts: int = 8) -> dict:
        """Mean log-prob of each target continued from each prefix length in `cuts`."""
        T = len(targets)
        suffixes = [self.open_ids + t for t in targets]
        S = max(len(s) for s in suffixes)
        n_open = len(self.open_ids)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        targ_tensors = [torch.tensor(t, device=self.device) for t in targets]
        idx_tensors = [torch.arange(n_open, n_open + len(t), device=self.device) - 1 for t in targets]
        cut_to_lp = {}
        for ci in range(0, len(cuts), chunk_cuts):
            chunk = cuts[ci: ci + chunk_cuts]
            L_max = max(chunk)
            B = len(chunk) * T
            ids = torch.full((B, S), pad, dtype=torch.long, device=self.device)
            att = torch.zeros((B, L_max + S), dtype=torch.long, device=self.device)
            pos = torch.zeros((B, S), dtype=torch.long, device=self.device)
            row = 0
            for c in chunk:
                for s in suffixes:
                    ids[row, :len(s)] = torch.tensor(s, device=self.device)
                    att[row, :c] = 1
                    att[row, L_max: L_max + len(s)] = 1
                    pos[row] = torch.arange(c, c + S, device=self.device)
                    row += 1
            cache = DynamicCache(ddp_cache_data=[
                (k[:, :, :L_max].expand(B, -1, -1, -1), v[:, :, :L_max].expand(B, -1, -1, -1)) for k, v in kv
            ])
            cache_pos = torch.arange(L_max, L_max + S, device=self.device)
            logits = self.model(input_ids=ids, attention_mask=att, past_key_values=cache,
                                position_ids=pos, cache_position=cache_pos, use_cache=False).logits.float()
            logp = torch.log_softmax(logits, dim=-1)
            row = 0
            for c in chunk:
                lps = []
                for ti in range(T):
                    lp = logp[row, idx_tensors[ti], targ_tensors[ti]]
                    lps.append(float(lp.mean()))
                    row += 1
                cut_to_lp[c] = lps
        return cut_to_lp

    @torch.no_grad()
    def score_rollout(self, prompt: str, response: str, spans: Sequence[tuple],
                      gold: str, negatives: Sequence[str] = (),
                      aliases: Optional[Sequence[str]] = None) -> List[SpanScore]:
        """spans: list of (start_char, end_char) in `response` (thinking text offsets)."""
        if not spans:
            return []
        full = prompt + response
        enc = self.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        x = torch.tensor([ids], device=self.device)
        o = self.model(input_ids=x, use_cache=True)
        pkv = o.past_key_values
        kv = [(layer.keys, layer.values) for layer in pkv.layers]
        base = len(prompt)
        cut_pairs = [(self._char_to_tok(offsets, base + s), self._char_to_tok(offsets, base + e)) for s, e in spans]
        uniq_cuts = sorted({c for pair in cut_pairs for c in pair})

        if self.mode == "exact_complement":
            targets = prefix_free_gold_variants(gold, aliases, self.tok, max_variants=self.max_gold_variants)
            cut_to_lp = self._answer_logprobs_batch(kv, uniq_cuts, targets)
            res = []
            for c0, c1 in cut_pairs:
                s0 = [v * len(t) for v, t in zip(cut_to_lp[c0], targets)]
                s1 = [v * len(t) for v, t in zip(cut_to_lp[c1], targets)]
                lp0 = min(0.0, _lse(s0))
                lp1 = min(0.0, _lse(s1))
                g = lp1 - lp0
                n = _log1mexp(lp1) - _log1mexp(lp0)
                res.append(SpanScore(delta=g - n, gold_term=g, neg_term=n))
            return res

        # static_cpmi (vanilla Lee et al. formula)
        targets = [self._target_ids(gold)] + [self._target_ids(n) for n in negatives]
        cut_to_lp = self._answer_logprobs_batch(kv, uniq_cuts, targets)
        res = []
        for c0, c1 in cut_pairs:
            lp0, lp1 = cut_to_lp[c0], cut_to_lp[c1]
            g = lp1[0] - lp0[0]
            if len(targets) > 1:
                n = sum(lp1[m] - lp0[m] for m in range(1, len(targets))) / (len(targets) - 1)
            else:
                n = 0.0
            res.append(SpanScore(delta=g - n, gold_term=g, neg_term=n))
        return res
