"""Token-level advantages: GRPO outcome advantage plus a bounded offset on retraction spans.

The decomposition follows the decoupled estimator of SRaR (Step-wise Rubric Rewards for
LLM Reasoning, arXiv 2605.17291; reference implementation recipe/SRaR/srar_advantage.py,
Apache-2.0): A_t = (r - mean_group) / (std_group + eps) + offset_t, where offset_t is
non-zero only on tokens of the step it belongs to. Here the steps are retraction spans and
the offset depends on the experimental condition:

  outcome                 no offset (Atmakuru & Goyal 2026 baseline)
  penalize_all            -lam on every retraction span
  penalize_bad            -lam on spans whose contribution delta <= tau (good spans untouched)
  cpmi_offset             lam * clip(delta / scale, -1, 1) on every span
  penalize_random         within-batch random permutation of the (delta <= tau) mask (-lam)
  cpmi_shuffle            within-batch random permutation of delta values for cpmi_offset
  penalize_bad_nomarker   same as penalize_bad, but skips opening marker tokens
  online_penalize_bad     -lam on spans flagged bad by a generation-time observable rule (Condition E)
  online_penalize_random  within-batch random permutation of the online bad mask (Condition E-random)
"""
import random
from typing import Any, List, Optional, Sequence

import numpy as np

CONDITIONS = (
    "outcome",
    "penalize_all",
    "penalize_bad",
    "cpmi_offset",
    "penalize_random",
    "cpmi_shuffle",
    "penalize_bad_nomarker",
    "online_penalize_bad",
    "online_penalize_random",
)

ONLINE_RULES = (
    "redundant_recheck",
    "low_pre_first_entropy",
    "low_pre_seq_entropy",
    "low_onset_entropy",
    "low_self_cert_first_delta",
    "low_self_cert_seq_delta",
    "low_maxp_first_delta",
    "low_seq_conf_delta",
    "high_pre_seq_conf",
    "redundant_or_low_cert_seq",
    "redundant_and_low_pre_seq_ent",
    "redundant_and_high_pre_conf",
)


def is_online_bad(ep: Any, rule: str, thresh: float = 0.0) -> bool:
    """Evaluate a generation-time observable (gold-free) bad-retraction rule on a SpanScore or dict."""
    def g(name):
        return ep[name] if isinstance(ep, dict) else getattr(ep, name)

    if rule == "redundant_recheck":
        return bool(g("redundant_recheck"))
    if rule == "low_pre_first_entropy":
        return float(g("pre_first_entropy")) <= thresh
    if rule == "low_pre_seq_entropy":
        return float(g("pre_seq_entropy")) <= thresh
    if rule == "low_onset_entropy":
        return float(g("onset_entropy")) <= thresh
    if rule == "low_self_cert_first_delta":
        return float(g("self_cert_first_delta")) <= thresh
    if rule == "low_self_cert_seq_delta":
        return float(g("self_cert_seq_delta")) <= thresh
    if rule == "low_maxp_first_delta":
        return float(g("maxp_first_delta")) <= thresh
    if rule == "low_seq_conf_delta":
        return float(g("seq_conf_delta")) <= thresh
    if rule == "high_pre_seq_conf":
        return float(g("pre_seq_conf")) >= thresh
    if rule == "redundant_or_low_cert_seq":
        return bool(g("redundant_recheck")) or (float(g("self_cert_seq_delta")) <= thresh)
    if rule == "redundant_and_low_pre_seq_ent":
        return bool(g("redundant_recheck")) and (float(g("pre_seq_entropy")) <= thresh)
    if rule == "redundant_and_high_pre_conf":
        return bool(g("redundant_recheck")) and (float(g("pre_seq_conf")) >= thresh)
    raise ValueError(f"Unknown online rule: {rule}")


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


def batch_online_offsets(
    condition: str,
    batch_bad_flags: List[List[bool]],
    lam: float,
    rng: Optional[random.Random] = None,
) -> List[List[float]]:
    """Compute per-rollout span offsets for online Condition E and matched E-random."""
    if condition == "online_penalize_bad":
        return [[(-lam if b else 0.0) for b in flags] for flags in batch_bad_flags]
    if condition == "online_penalize_random":
        rng = rng or random.Random(0)
        flat = [bool(b) for flags in batch_bad_flags for b in flags]
        rng.shuffle(flat)
        out, idx = [], 0
        for flags in batch_bad_flags:
            n = len(flags)
            out.append([(-lam if b else 0.0) for b in flat[idx: idx + n]])
            idx += n
        return out
    raise ValueError(condition)


def batch_span_offsets(
    condition: str,
    batch_deltas: List[List[float]],
    lam: float,
    tau: float,
    scale: float,
    rng: Optional[random.Random] = None,
    batch_online_flags: Optional[List[List[bool]]] = None,
) -> List[List[float]]:
    """Compute per-rollout span offsets across a batch.

    Supports within-batch matched random controls (`penalize_random`, `online_penalize_random`
    preserve the exact count of penalized spans in the batch; `cpmi_shuffle` preserves the
    exact multiset of deltas in the batch) while delegating deterministic conditions to `span_offsets`.
    """
    if condition in ("online_penalize_bad", "online_penalize_random"):
        assert batch_online_flags is not None, "batch_online_flags required for online conditions"
        return batch_online_offsets(condition, batch_online_flags, lam, rng=rng)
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
