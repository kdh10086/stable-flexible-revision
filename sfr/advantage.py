"""Token-level advantages: GRPO outcome advantage plus a bounded offset on retraction spans.

The decomposition follows the decoupled estimator of SRaR (Step-wise Rubric Rewards for
LLM Reasoning, arXiv 2605.17291; reference implementation recipe/SRaR/srar_advantage.py,
Apache-2.0): A_t = (r - mean_group) / (std_group + eps) + offset_t, where offset_t is
non-zero only on tokens of the step it belongs to. Here the steps are retraction spans and
the offset depends on the experimental condition:

  outcome        no offset (Atmakuru & Goyal 2026 baseline)
  penalize_all   -lam on every retraction span
  penalize_bad   -lam on spans whose contribution delta <= tau (good spans untouched)
  cpmi_offset    lam * clip(delta / scale, -1, 1) on every span
"""
from typing import List, Sequence

import numpy as np

CONDITIONS = ("outcome", "penalize_all", "penalize_bad", "cpmi_offset")


def group_advantages(rewards: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    r = np.asarray(rewards, dtype=np.float64)
    std = r.std(ddof=1) if len(r) > 1 else 1.0
    return (r - r.mean()) / (std + eps)


def span_offsets(condition: str, deltas: List[float], lam: float, tau: float, scale: float) -> List[float]:
    if condition == "outcome":
        return [0.0] * len(deltas)
    if condition == "penalize_all":
        return [-lam] * len(deltas)
    if condition == "penalize_bad":
        return [(-lam if (d is not None and d <= tau) else 0.0) for d in deltas]
    if condition == "cpmi_offset":
        return [lam * float(np.clip((d or 0.0) / scale, -1.0, 1.0)) for d in deltas]
    raise ValueError(condition)


def token_advantages(n_tokens: int, token_char_spans: List[tuple], adv: float,
                     episodes: List[tuple], offsets: List[float]) -> np.ndarray:
    """token_char_spans: (start, end) char offsets of each response token.
    episodes: (start, end) char spans of retraction episodes in the response."""
    a = np.full(n_tokens, adv, dtype=np.float32)
    for (es, ee), off in zip(episodes, offsets):
        if off == 0.0:
            continue
        for k, (ts, te) in enumerate(token_char_spans[:n_tokens]):
            if te > es and ts < ee:
                a[k] += off
    return a
