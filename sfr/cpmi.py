"""Contrastive step contribution (CPMI & Exact-Complement gold log-odds shift) plus
generation-time observable (online) retraction signals in a single shared KV-cache pass.

Two gold-conditioned scoring modes are implemented:

1. `exact_complement` (default):
   Replaces the static hard-negative pool with the exact complement (1 - P(A*)),
   aggregated over prefix-free canonical gold answer variants A*_pf:

       lp_g(c)  = log sum_{a in A*_pf} P(a | prefix[:c] + ANSWER_OPEN)
       gold_term = lp_g(c1) - lp_g(c0)
       neg_term  = log(1 - exp(lp_g(c1))) - log(1 - exp(lp_g(c0)))
       delta     = gold_term - neg_term = logit(P_1) - logit(P_0)

   For `task="triviaqa"`, A*_pf uses `prefix_free_gold_variants` (unchanged from main).
   For `task="math"`, every gold variant ends with `</answer>` so single-digit or
   short-expression answers (e.g. "4") never absorb probability mass from longer
   answers (e.g. "42") while remaining strictly prefix-free in token space.

2. `static_cpmi`:
   Re-implementation of Lee et al. (ACL 2026), "Efficient Process Reward Modeling
   via Contrastive Mutual Information":

       delta(step) = [LP(A* | <=step) - LP(A* | <step)]
                     - mean_m [LP(A~_m | <=step) - LP(A~_m | <step)]

Online (generation-time observable, gold-free) signals (`compute_online=True`):
Computed from the exact same single-pass KV cache + logits without using A*:
  - `onset_entropy`: next-token entropy right before the first retraction token (`c0 - 1`).
  - `ep_mean_entropy`: mean next-token entropy across tokens inside the retraction span.
  - `pre_first_entropy` / `post_first_entropy` / `self_cert_first_delta`:
    entropy H(<r), H(<=r) of the first token after forced `<answer>`, and H(<r) - H(<=r).
  - `pre_first_maxp` / `post_first_maxp` / `maxp_first_delta`:
    max next-token prob at `<r` vs `<=r`.
  - `pre_seq_entropy` / `post_seq_entropy` / `self_cert_seq_delta`:
    mean token entropy over the full forced greedy answer at `<r` vs `<=r`, and H_seq(<r) - H_seq(<=r).
  - `pre_seq_conf` / `post_seq_conf` / `seq_conf_delta`:
    geometric-mean token probability exp(mean logp) of the full forced greedy answer.
  - `pre_greedy_ans` / `post_greedy_ans` / `redundant_recheck`:
    full forced greedy answers before/after `r` and whether they are equivalent.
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
    static_cpmi_delta: Optional[float] = None
    # Online (gold-free, observable at generation time) signals — None when compute_online=False
    onset_entropy: Optional[float] = None
    ep_mean_entropy: Optional[float] = None
    pre_first_entropy: Optional[float] = None
    post_first_entropy: Optional[float] = None
    self_cert_first_delta: Optional[float] = None
    pre_first_maxp: Optional[float] = None
    post_first_maxp: Optional[float] = None
    maxp_first_delta: Optional[float] = None
    pre_seq_entropy: Optional[float] = None
    post_seq_entropy: Optional[float] = None
    self_cert_seq_delta: Optional[float] = None
    pre_seq_conf: Optional[float] = None
    post_seq_conf: Optional[float] = None
    seq_conf_delta: Optional[float] = None
    pre_greedy_ans: Optional[str] = None
    post_greedy_ans: Optional[str] = None
    redundant_recheck: Optional[bool] = None

    def to_dict(self, include_online: bool = False) -> dict:
        d = {
            "delta": self.delta,
            "gold_term": self.gold_term,
            "neg_term": self.neg_term,
        }
        if self.static_cpmi_delta is not None:
            d["static_cpmi_delta"] = self.static_cpmi_delta
        if include_online:
            d.update({
                "onset_entropy": self.onset_entropy,
                "ep_mean_entropy": self.ep_mean_entropy,
                "pre_first_entropy": self.pre_first_entropy,
                "post_first_entropy": self.post_first_entropy,
                "self_cert_first_delta": self.self_cert_first_delta,
                "pre_first_maxp": self.pre_first_maxp,
                "post_first_maxp": self.post_first_maxp,
                "maxp_first_delta": self.maxp_first_delta,
                "pre_seq_entropy": self.pre_seq_entropy,
                "post_seq_entropy": self.post_seq_entropy,
                "self_cert_seq_delta": self.self_cert_seq_delta,
                "pre_seq_conf": self.pre_seq_conf,
                "post_seq_conf": self.post_seq_conf,
                "seq_conf_delta": self.seq_conf_delta,
                "pre_greedy_ans": self.pre_greedy_ans,
                "post_greedy_ans": self.post_greedy_ans,
                "redundant_recheck": self.redundant_recheck,
            })
        return d


def _lse(xs: Sequence[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _log1mexp(lp: float) -> float:
    """Numerically stable log(1 - exp(lp)) for lp <= 0."""
    p = min(max(math.exp(min(lp, 0.0)), 1e-12), 1.0 - 1e-7)
    return math.log(1.0 - p)


def prefix_free_gold_variants(gold: str, aliases: Optional[Sequence[str]], tok,
                              max_variants: int = 6) -> List[List[int]]:
    """Build a small prefix-free set of tokenized canonical gold answer variants (TriviaQA)."""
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

    prim_toks = sorted(to_toks(primary), key=len)
    sec_toks = sorted(to_toks(secondary), key=len)

    kept: List[tuple] = []
    for ids in prim_toks + sec_toks:
        if any(ids[:len(k)] == k for k in kept):
            continue
        kept = [k for k in kept if k[:len(ids)] != ids]
        kept.append(ids)
        if len(kept) >= max_variants:
            break
    if not kept:
        kept = [tuple(tok(v, add_special_tokens=False)["input_ids"])]
    return [list(k) for k in kept]


def prefix_free_math_variants(gold: str, aliases: Optional[Sequence[str]], tok,
                              max_variants: int = 6) -> List[List[int]]:
    """Build prefix-free tokenized gold variants for math answers.

    Each variant is terminated with `</answer>` so that short answers like '4' cannot
    match prefixes of wrong answers like '42', while distinct variants stay strictly
    prefix-free in token space (sum_a P(a) <= 1).
    """
    from sfr.math_task import math_gold_variants

    strings = list(math_gold_variants(gold, max_variants=max_variants))
    if aliases:
        for a in aliases:
            a = a.strip()
            if a and a not in strings:
                strings.append(a)

    kept: List[tuple] = []
    seen = set()
    for s in strings:
        ids = tuple(tok(s + ANSWER_CLOSE, add_special_tokens=False)["input_ids"])
        if not ids or ids in seen:
            continue
        if any(ids[:len(k)] == k or k[:len(ids)] == ids for k in kept):
            continue
        seen.add(ids)
        kept.append(ids)
        if len(kept) >= max_variants:
            break
    if not kept:
        kept = [tuple(tok(gold.strip() + ANSWER_CLOSE, add_special_tokens=False)["input_ids"])]
    return [list(k) for k in kept]


def _answers_equivalent(a0: str, a1: str, task: str) -> bool:
    if not a0 or not a1:
        return False
    if task == "math":
        from sfr.math_task import math_is_correct
        return math_is_correct(a0, a1)
    from sfr.reward import normalize
    n0, n1 = normalize(a0), normalize(a1)
    return bool(n0) and n0 == n1


class CPMIScorer:
    def __init__(self, model_path: str = None, device: str = "cuda", dtype=torch.bfloat16,
                 model=None, tokenizer=None, mode: str = "exact_complement",
                 max_gold_variants: int = 6, task: str = "triviaqa",
                 max_ans_tokens: int = 20):
        """Either load a frozen model from `model_path`, or reuse an existing `model`
        (e.g. the policy with its LoRA adapter disabled by the caller)."""
        if mode not in ("exact_complement", "static_cpmi"):
            raise ValueError(f"Unknown CPMI mode: {mode}")
        if task not in ("triviaqa", "math"):
            raise ValueError(f"Unknown task: {task}")
        if model is None:
            self.tok = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        else:
            self.tok, self.model = tokenizer, model
        self.device = device
        self.mode = mode
        self.task = task
        self.max_gold_variants = max_gold_variants
        self.max_ans_tokens = max_ans_tokens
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
    def _online_probe_batch(self, kv, cuts: List[int], chunk_cuts: int = 8,
                            first_only: bool = False) -> dict:
        """Batched forced-answer probe reusing the shared KV cache.

        For each unique cut `c`, appends `ANSWER_OPEN` and computes first-token entropy
        and max probability. Unless `first_only=True`, also greedily decodes up to
        `self.max_ans_tokens` tokens (stopping early once all rows emit `</answer>` or EOS)
        for sequence-level entropy/confidence and forced greedy answer equivalence.
        """
        n_open = len(self.open_ids)
        eos_id = self.tok.eos_token_id
        open_t = torch.tensor(self.open_ids, dtype=torch.long, device=self.device)
        cut_info = {}

        for ci in range(0, len(cuts), chunk_cuts):
            chunk = cuts[ci: ci + chunk_cuts]
            B = len(chunk)
            L_max = max(chunk)
            ids = open_t.unsqueeze(0).expand(B, -1).contiguous()
            att = torch.zeros((B, L_max + n_open), dtype=torch.long, device=self.device)
            pos = torch.zeros((B, n_open), dtype=torch.long, device=self.device)
            for row, c in enumerate(chunk):
                att[row, :c] = 1
                att[row, L_max: L_max + n_open] = 1
                pos[row] = torch.arange(c, c + n_open, device=self.device)
            cache = DynamicCache(ddp_cache_data=[
                (k[:, :, :L_max].expand(B, -1, -1, -1) if first_only else k[:, :, :L_max].expand(B, -1, -1, -1).clone(),
                 v[:, :, :L_max].expand(B, -1, -1, -1) if first_only else v[:, :, :L_max].expand(B, -1, -1, -1).clone())
                for k, v in kv
            ])
            cache_pos = torch.arange(L_max, L_max + n_open, device=self.device)
            out = self.model(input_ids=ids, attention_mask=att, past_key_values=cache,
                             position_ids=pos, cache_position=cache_pos, use_cache=(not first_only))
            logits_last = out.logits[:, -1, :].float()
            logp = torch.log_softmax(logits_last, dim=-1)
            probs = torch.exp(logp)
            ent = -(probs * logp).sum(dim=-1)
            maxp, next_tok = probs.max(dim=-1)
            next_lp = logp.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)

            first_ents = ent.tolist()
            first_maxps = maxp.tolist()
            if first_only:
                for row, c in enumerate(chunk):
                    cut_info[c] = {
                        "first_entropy": float(first_ents[row]),
                        "first_maxp": float(first_maxps[row]),
                        "seq_entropy": float(first_ents[row]),
                        "seq_conf": float(first_maxps[row]),
                        "greedy_ans": "",
                    }
                continue
            gen_ids = [[int(t)] for t in next_tok.tolist()]
            gen_ents = [[float(e)] for e in first_ents]
            gen_lps = [[float(lp)] for lp in next_lp.tolist()]
            done = [(eos_id is not None and int(t) == eos_id) for t in next_tok.tolist()]

            cur_cache = out.past_key_values
            cur_att = att
            cur_pos = torch.tensor([[c + n_open] for c in chunk], dtype=torch.long, device=self.device)
            cur_cache_pos = L_max + n_open

            for _ in range(self.max_ans_tokens - 1):
                if all(done):
                    break
                cur_att = torch.cat([cur_att, torch.ones((B, 1), dtype=torch.long, device=self.device)], dim=1)
                cpos = torch.tensor([cur_cache_pos], dtype=torch.long, device=self.device)
                out = self.model(
                    input_ids=next_tok.unsqueeze(1),
                    attention_mask=cur_att,
                    past_key_values=cur_cache,
                    position_ids=cur_pos,
                    cache_position=cpos,
                    use_cache=True,
                )
                logits_last = out.logits[:, -1, :].float()
                logp = torch.log_softmax(logits_last, dim=-1)
                probs = torch.exp(logp)
                ent = -(probs * logp).sum(dim=-1)
                _, next_tok = probs.max(dim=-1)
                next_lp = logp.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)

                nt_list = next_tok.tolist()
                ent_list = ent.tolist()
                lp_list = next_lp.tolist()
                for row in range(B):
                    if done[row]:
                        continue
                    tid = int(nt_list[row])
                    if eos_id is not None and tid == eos_id:
                        done[row] = True
                        continue
                    gen_ids[row].append(tid)
                    gen_ents[row].append(float(ent_list[row]))
                    gen_lps[row].append(float(lp_list[row]))
                    txt = self.tok.decode(gen_ids[row], skip_special_tokens=True)
                    if ANSWER_CLOSE in txt or "\n\n" in txt:
                        done[row] = True

                cur_cache = out.past_key_values
                cur_pos = cur_pos + 1
                cur_cache_pos += 1

            for row, c in enumerate(chunk):
                # Keep only tokens strictly belonging to the answer content (before `</answer>` or `</`)
                ans_ents, ans_lps, ans_tids = [], [], []
                for k_idx, tid in enumerate(gen_ids[row]):
                    ans_tids.append(tid)
                    txt_so_far = self.tok.decode(ans_tids, skip_special_tokens=True)
                    if "</" in txt_so_far:
                        ans_tids.pop()
                        break
                    ans_ents.append(gen_ents[row][k_idx])
                    ans_lps.append(gen_lps[row][k_idx])
                raw_txt = self.tok.decode(gen_ids[row], skip_special_tokens=True)
                if ANSWER_CLOSE in raw_txt:
                    ans_str = raw_txt.split(ANSWER_CLOSE, 1)[0].strip()
                elif "</" in raw_txt:
                    ans_str = raw_txt.split("</", 1)[0].strip()
                else:
                    ans_str = raw_txt.strip()
                if not ans_ents:
                    ans_ents = [first_ents[row]]
                    ans_lps = [gen_lps[row][0]]
                mean_ent = sum(ans_ents) / len(ans_ents)
                mean_lp = sum(ans_lps) / len(ans_lps)
                cut_info[c] = {
                    "first_entropy": float(first_ents[row]),
                    "first_maxp": float(first_maxps[row]),
                    "seq_entropy": float(mean_ent),
                    "seq_conf": float(math.exp(min(0.0, mean_lp))),
                    "greedy_ans": ans_str,
                }
        return cut_info

    @torch.no_grad()
    def score_rollout(self, prompt: str, response: str, spans: Sequence[tuple],
                      gold: Optional[str] = None, negatives: Sequence[str] = (),
                      aliases: Optional[Sequence[str]] = None,
                      compute_online: bool = False,
                      skip_gold: bool = False,
                      also_static_cpmi: bool = False,
                      online_first_only: bool = False) -> List[SpanScore]:
        """spans: list of (start_char, end_char) in `response` (thinking text offsets).

        When `compute_online=True`, computes all gold-free observable signals in the same
        single-pass KV cache. When `skip_gold=True`, skips gold/CPMI scoring completely
        (sets delta/gold_term/neg_term to 0.0) so online-only scoring never touches `gold`.
        """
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

        # 1) Optional online signals from logits + shared KV cache
        online_by_cut = None
        onset_ents = None
        ep_mean_ents = None
        if compute_online:
            L = len(ids)
            onset_ents = []
            ep_mean_ents = []
            for c0, c1 in cut_pairs:
                idx_on = max(0, min(c0 - 1, L - 1))
                lg_on = o.logits[0, idx_on, :].float()
                lp_on = torch.log_softmax(lg_on, dim=-1)
                onset_ents.append(float(-(torch.exp(lp_on) * lp_on).sum()))
                # Mean next-token entropy across tokens inside the retraction episode
                lo = max(0, min(c0 - 1, L - 1))
                hi = max(lo + 1, min(c1 - 1, L))
                if hi - lo > 64:
                    # Subsample evenly if episode is very long to keep memory light
                    idxs = torch.linspace(lo, hi - 1, 64, device=self.device).long()
                    lg_ep = o.logits[0, idxs, :].float()
                else:
                    lg_ep = o.logits[0, lo:hi, :].float()
                lp_ep = torch.log_softmax(lg_ep, dim=-1)
                ep_mean_ents.append(float(-(torch.exp(lp_ep) * lp_ep).sum(dim=-1).mean()))
            online_by_cut = self._online_probe_batch(kv, uniq_cuts, first_only=online_first_only)

        # Free full logits tensor before batched answer forward passes
        del o

        # 2) Gold-conditioned delta (exact_complement or static_cpmi)
        static_deltas = [None] * len(cut_pairs)
        if skip_gold or gold is None:
            gold_res = [(0.0, 0.0, 0.0) for _ in cut_pairs]
        elif self.mode == "exact_complement":
            if self.task == "math":
                targets = prefix_free_math_variants(gold, aliases, self.tok, max_variants=self.max_gold_variants)
            else:
                targets = prefix_free_gold_variants(gold, aliases, self.tok, max_variants=self.max_gold_variants)
            cut_to_lp = self._answer_logprobs_batch(kv, uniq_cuts, targets)
            gold_res = []
            for c0, c1 in cut_pairs:
                s0 = [v * len(t) for v, t in zip(cut_to_lp[c0], targets)]
                s1 = [v * len(t) for v, t in zip(cut_to_lp[c1], targets)]
                lp0 = min(0.0, _lse(s0))
                lp1 = min(0.0, _lse(s1))
                g = lp1 - lp0
                n = _log1mexp(lp1) - _log1mexp(lp0)
                gold_res.append((g - n, g, n))
            if also_static_cpmi:
                st_targets = [self._target_ids(gold)] + [self._target_ids(n) for n in negatives]
                st_lp = self._answer_logprobs_batch(kv, uniq_cuts, st_targets)
                static_deltas = []
                for c0, c1 in cut_pairs:
                    lp0, lp1 = st_lp[c0], st_lp[c1]
                    g_st = lp1[0] - lp0[0]
                    if len(st_targets) > 1:
                        n_st = sum(lp1[m] - lp0[m] for m in range(1, len(st_targets))) / (len(st_targets) - 1)
                    else:
                        n_st = 0.0
                    static_deltas.append(g_st - n_st)
        else:
            targets = [self._target_ids(gold)] + [self._target_ids(n) for n in negatives]
            cut_to_lp = self._answer_logprobs_batch(kv, uniq_cuts, targets)
            gold_res = []
            for c0, c1 in cut_pairs:
                lp0, lp1 = cut_to_lp[c0], cut_to_lp[c1]
                g = lp1[0] - lp0[0]
                if len(targets) > 1:
                    n = sum(lp1[m] - lp0[m] for m in range(1, len(targets))) / (len(targets) - 1)
                else:
                    n = 0.0
                gold_res.append((g - n, g, n))
                static_deltas[len(gold_res) - 1] = g - n

        res = []
        for idx, ((c0, c1), (delta, g, n)) in enumerate(zip(cut_pairs, gold_res)):
            if compute_online:
                i0, i1 = online_by_cut[c0], online_by_cut[c1]
                red = _answers_equivalent(i0["greedy_ans"], i1["greedy_ans"], self.task)
                res.append(SpanScore(
                    delta=delta, gold_term=g, neg_term=n,
                    static_cpmi_delta=static_deltas[idx],
                    onset_entropy=onset_ents[idx],
                    ep_mean_entropy=ep_mean_ents[idx],
                    pre_first_entropy=i0["first_entropy"],
                    post_first_entropy=i1["first_entropy"],
                    self_cert_first_delta=i0["first_entropy"] - i1["first_entropy"],
                    pre_first_maxp=i0["first_maxp"],
                    post_first_maxp=i1["first_maxp"],
                    maxp_first_delta=i1["first_maxp"] - i0["first_maxp"],
                    pre_seq_entropy=i0["seq_entropy"],
                    post_seq_entropy=i1["seq_entropy"],
                    self_cert_seq_delta=i0["seq_entropy"] - i1["seq_entropy"],
                    pre_seq_conf=i0["seq_conf"],
                    post_seq_conf=i1["seq_conf"],
                    seq_conf_delta=i1["seq_conf"] - i0["seq_conf"],
                    pre_greedy_ans=i0["greedy_ans"],
                    post_greedy_ans=i1["greedy_ans"],
                    redundant_recheck=red,
                ))
            else:
                res.append(SpanScore(delta=delta, gold_term=g, neg_term=n, static_cpmi_delta=static_deltas[idx]))
        return res
