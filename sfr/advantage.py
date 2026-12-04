"""Token-level advantages: GRPO outcome advantage plus a bounded offset on retraction spans.

The decomposition follows the decoupled estimator of SRaR (Step-wise Rubric Rewards for
LLM Reasoning, arXiv 2605.17291; reference implementation recipe/SRaR/srar_advantage.py,
Apache-2.0): A_t = (r - mean_group) / (std_group + eps) + offset_t, where offset_t is
non-zero only on tokens of the step it belongs to. Here the steps are retraction spans and
the offset depends on the experimental condition:

  outcome               no offset (Atmakuru & Goyal 2026 baseline)
  penalize_all          -lam on every retraction span
  penalize_bad          -lam on spans whose contribution delta <= tau (good spans untouched)
  cpmi_offset           lam * clip(delta / scale, -1, 1) on every span
  penalize_random       within-batch random permutation of the (delta <= tau) mask (-lam)
  cpmi_shuffle          within-batch random permutation of delta values for cpmi_offset
  penalize_bad_nomarker same as penalize_bad, but skips opening marker tokens
"""
import random
from typing import List, Optional, Sequence

import numpy as np

CONDITIONS = (
    "outcome",
    "penalize_all",
    "penalize_bad",
    "cpmi_offset",
    "penalize_random",
    "cpmi_shuffle",
    "penalize_bad_nomarker",
)


def group_advantages(rewards: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    r = np.asarray(rewards, dtype=np.float64)
    std = r.std(ddof=1) if len(r) > 1 else 1.0
    return (r - r.mean()) / (std + eps)


def span_offsets(condition: str, deltas: List[float], lam: float, tau: float, scale: float) -> List[float]:
    if condition == "outcome":
        return [0.0] * len(deltas)
    if condition == "penalize_all":
        return [-lam] * len(deltas)
    if condition in ("penalize_bad", "penalize_bad_nomarker"):
        return [(-lam if (d is not None and d <= tau) else 0.0) for d in deltas]
    if condition == "cpmi_offset":
        return [lam * float(np.clip((d or 0.0) / scale, -1.0, 1.0)) for d in deltas]
    raise ValueError(condition)


def batch_span_offsets(
    condition: str,
    batch_deltas: List[List[float]],
    lam: float,
    tau: float,
    scale: float,
    rng: Optional[random.Random] = None,
) -> List[List[float]]:
    """Compute per-rollout span offsets across a batch.

    Supports within-batch matched random controls (`penalize_random` preserves the exact
    count of penalized spans in the batch; `cpmi_shuffle` preserves the exact multiset of
    deltas in the batch) while delegating deterministic conditions to `span_offsets`.
    """
    if condition == "penalize_random":
        rng = rng or random.Random(0)
        flat_bad = [d is not None and d <= tau for ds in batch_deltas for d in ds]
        rng.shuffle(flat_bad)
        out, idx = [], 0
        for ds in batch_deltas:
            n = len(ds)
            out.append([(-lam if b else 0.0) for b in flat_bad[idx: idx + n]])
            idx += n
        return out
    if condition == "cpmi_shuffle":
        rng = rng or random.Random(0)
        flat_d = [d for ds in batch_deltas for d in ds]
        rng.shuffle(flat_d)
        out, idx = [], 0
        for ds in batch_deltas:
            n = len(ds)
            out.append([lam * float(np.clip((d or 0.0) / scale, -1.0, 1.0)) for d in flat_d[idx: idx + n]])
            idx += n
        return out
    return [span_offsets(condition, ds, lam, tau, scale) for ds in batch_deltas]


def token_advantages(n_tokens: int, token_char_spans: List[tuple], adv: float,
                     episodes: List[tuple], offsets: List[float]) -> np.ndarray:
    """token_char_spans: (start, end) char offsets of each response token.
    episodes: (start, end) char spans of retraction episodes in the response."""
    a = np.full(n_tokens, adv, dtype=np.float32)
    for (es, ee), off in zip(episodes, offsets):
        if off == 0.0 or es >= ee:
            continue
        for k, (ts, te) in enumerate(token_char_spans[:n_tokens]):
            if te > es and ts < ee:
                a[k] += off
    return a
