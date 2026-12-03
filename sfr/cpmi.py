"""Contrastive step contribution (CPMI) for retraction spans.

Re-implementation of the contrastive step score of Lee et al. (ACL 2026),
"Efficient Process Reward Modeling via Contrastive Mutual Information"
(https://aclanthology.org/2026.acl-long.1744/, reference code:
https://github.com/nakyungLee20/CPMI, `compute_step_contrastive_cmi_ensemble_batch`):

    delta(step) = [LP(A* | <=step) - LP(A* | <step)]
                  - mean_m [LP(A~_m | <=step) - LP(A~_m | <step)]

where LP is the length-normalized log-probability of an answer string forced after the
prefix, A* is the gold answer and A~_m are hard negative answers. Here a "step" is a
retraction span inside the model's thinking, the answer is forced by closing the
thinking block, and the scoring model is a frozen copy of the initial policy.

Efficiency: each rollout is encoded once; the KV cache is sliced at every cut point
and only the short answer suffixes are run on top of it.
"""
from dataclasses import dataclass
from typing import List, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ANSWER_OPEN = "\n</think>\n\n<answer>"
ANSWER_CLOSE = "</answer>"


@dataclass
class SpanScore:
    delta: float
    gold_term: float
    neg_term: float


class CPMIScorer:
    def __init__(self, model_path: str = None, device: str = "cuda", dtype=torch.bfloat16,
                 model=None, tokenizer=None):
        """Either load a frozen model from `model_path`, or reuse an existing `model`
        (e.g. the policy with its LoRA adapter disabled by the caller)."""
        if model is None:
            self.tok = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        else:
            self.tok, self.model = tokenizer, model
        self.device = device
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
    def _answer_logprobs(self, kv, cut: int, targets: List[List[int]]) -> List[float]:
        """Mean log-prob of each target (open + target) continued from the first `cut` tokens."""
        B = len(targets)
        suffixes = [self.open_ids + t for t in targets]
        S = max(len(s) for s in suffixes)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids = torch.full((B, S), pad, dtype=torch.long, device=self.device)
        att = torch.zeros((B, cut + S), dtype=torch.long, device=self.device)
        att[:, :cut] = 1
        for i, s in enumerate(suffixes):
            ids[i, :len(s)] = torch.tensor(s, device=self.device)
            att[i, cut:cut + len(s)] = 1
        cache = DynamicCache(ddp_cache_data=[
            (k[:, :, :cut].expand(B, -1, -1, -1), v[:, :, :cut].expand(B, -1, -1, -1)) for k, v in kv])
        pos = torch.arange(cut, cut + S, device=self.device).unsqueeze(0).expand(B, -1)
        logits = self.model(input_ids=ids, attention_mask=att, past_key_values=cache,
                            position_ids=pos, use_cache=False).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        out = []
        n_open = len(self.open_ids)
        for i, t in enumerate(targets):
            # token at suffix position j is predicted by logits at position j-1
            idx = torch.arange(n_open, n_open + len(t), device=self.device)
            lp = logp[i, idx - 1, torch.tensor(t, device=self.device)]
            out.append(float(lp.mean()))
        return out

    @torch.no_grad()
    def score_rollout(self, prompt: str, response: str, spans: Sequence[tuple],
                      gold: str, negatives: Sequence[str]) -> List[SpanScore]:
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
        targets = [self._target_ids(gold)] + [self._target_ids(n) for n in negatives]
        base = len(prompt)
        res = []
        for (s, e) in spans:
            c0 = self._char_to_tok(offsets, base + s)
            c1 = self._char_to_tok(offsets, base + e)
            lp0 = self._answer_logprobs(kv, c0, targets)
            lp1 = self._answer_logprobs(kv, c1, targets)
            g = lp1[0] - lp0[0]
            if len(targets) > 1:
                n = sum(lp1[m] - lp0[m] for m in range(1, len(targets))) / (len(targets) - 1)
            else:
                n = 0.0
            res.append(SpanScore(delta=g - n, gold_term=g, neg_term=n))
        return res
