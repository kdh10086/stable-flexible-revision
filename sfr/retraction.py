"""Retraction episode detection in thinking text.

A retraction episode is a span that starts with a sentence signalling that the model
revisits something it said before ("Wait", "No,", "Actually", "Hold on", "Or was it",
...). The span runs until the next such sentence, at most `max_sentences` sentences.
Whether the revisit helps is decided later by its contribution score (sfr.cpmi);
this module only finds candidate spans with a fixed, documented rule.
"""
import re
from dataclasses import dataclass
from typing import List

MARKERS = [
    r"wait", r"no wait", r"no,", r"no\.", r"nope", r"hmm,? (?:no|wait|but)", r"oh,? wait", r"but wait",
    r"actually", r"hold on", r"on second thought", r"correction", r"scratch that",
    r"i(?:'m| am) (?:confusing|mixing)", r"i think i(?:'m| am| was) (?:confus|mix|wrong)",
    r"i (?:might|may) be (?:confusing|mixing|wrong)", r"that(?:'s| is) not right",
    r"or (?:is|was) it", r"or maybe", r"maybe (?:it(?:'s| is| was)|i(?:'m| am))",
    r"let me (?:double[- ]check|re-?check|reconsider|verify|think again|correct)",
]
# Leading interjections ("Hmm,", "Oh,", "But", "So") are skipped before matching.
_LEAD_RE = re.compile(r"^(?:(?:hmm+|oh|ah|um+|uh|but|and|so|well|okay|ok)[,.!]?\s+)*", re.I)
_MARKER_BODY_RE = re.compile(r"(?:" + "|".join(MARKERS) + r")(?!\w)", re.I)


class _MarkerMatcher:
    def match(self, sent: str):
        body = sent[_LEAD_RE.match(sent).end():]
        return _MARKER_BODY_RE.match(body)


_MARKER_RE = _MarkerMatcher()
_SENT_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|\n|$)")


@dataclass
class Episode:
    start: int          # char offset in thinking text
    end: int
    marker: str
    text: str


def sentences(text: str):
    for m in _SENT_RE.finditer(text):
        s, e = m.start(), m.end()
        raw = text[s:e]
        lead = len(raw) - len(raw.lstrip())
        if raw.strip():
            yield s + lead, e


def body_start_offset(ep_text: str) -> int:
    """Char offset inside `ep_text` immediately after any leading retraction marker chain
    (e.g. 'But wait, maybe it's ', 'Wait, no, ') and trailing punctuation/whitespace."""
    pos = 0
    while True:
        start = pos
        m1 = _LEAD_RE.match(ep_text[pos:])
        if m1:
            pos += m1.end()
        m2 = _MARKER_BODY_RE.match(ep_text[pos:])
        if not m2:
            pos = start
            break
        pos += m2.end()
        m3 = re.match(r"[\s,.:;!?—-]+", ep_text[pos:])
        if m3:
            pos += m3.end()
    return pos


def find_episodes(thinking: str, max_sentences: int = 3) -> List[Episode]:
    sents = list(sentences(thinking))
    is_marker = [bool(_MARKER_RE.match(thinking[s:e].lstrip())) for s, e in sents]
    eps = []
    i = 0
    while i < len(sents):
        if not is_marker[i]:
            i += 1
            continue
        j = i + 1
        while j < len(sents) and j - i < max_sentences and not is_marker[j]:
            j += 1
        s, e = sents[i][0], sents[j - 1][1]
        m = _MARKER_RE.match(thinking[sents[i][0]: sents[i][1]].lstrip())
        eps.append(Episode(start=s, end=e, marker=(m.group(0).lower() if m else "retract"), text=thinking[s:e]))
        i = j
    return eps
