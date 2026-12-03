"""Outcome reward following Atmakuru & Goyal (2026): 1 if format and answer are
correct, 0.2 if only the format is correct, 0 otherwise. Correctness is a
substring match of a normalized TriviaQA alias inside the normalized answer."""
import re
import string

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def split_response(text: str):
    """Return (thinking, answer_or_None, format_ok)."""
    if "</think>" not in text:
        return text, None, False
    think, after = text.split("</think>", 1)
    think = think.replace("<think>", "", 1)
    m = _ANSWER_RE.findall(after)
    if not m:
        return think, None, False
    return think, m[-1].strip(), True


def is_correct(answer: str, aliases) -> bool:
    if answer is None:
        return False
    a = f" {normalize(answer)} "
    for al in aliases:
        n = normalize(al)
        if n and f" {n} " in a:
            return True
    return False


def outcome_reward(text: str, aliases) -> dict:
    think, answer, fmt = split_response(text)
    correct = fmt and is_correct(answer, aliases)
    reward = 1.0 if correct else (0.2 if fmt else 0.0)
    return {"thinking": think, "answer": answer, "format_ok": fmt, "correct": correct, "reward": reward}
