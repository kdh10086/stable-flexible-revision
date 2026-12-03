"""TriviaQA split: 4,609 random questions -> 3,609 train / 1,000 test, matching the
sizes of Atmakuru & Goyal (2026). Their exact question IDs are not public."""
import ast
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

SEED = 0


def make_split(raw_parquet: str, out_dir: str, seed: int = SEED):
    t = pq.read_table(raw_parquet, columns=["question", "question_id", "answer"]).to_pylist()
    idx = random.Random(seed).sample(range(len(t)), 4609)
    rows = []
    for i in idx:
        r = t[i]
        ans = r["answer"] if isinstance(r["answer"], dict) else ast.literal_eval(r["answer"])
        rows.append({
            "qid": r["question_id"],
            "question": r["question"],
            "value": ans["value"],
            "aliases": sorted(set(ans["aliases"]) | set(ans["normalized_aliases"])),
        })
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", rows[:3609]), ("test", rows[3609:])]:
        with open(out / f"triviaqa_{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def load(path: str):
    with open(path) as f:
        return [json.loads(l) for l in f]


if __name__ == "__main__":
    import sys
    print(make_split(sys.argv[1], sys.argv[2]))
