"""Bootstrap evaluation of Math E3 runs across token budgets (4,096 and 8,192),
plus training-time penalty audit (correct vs wrong/truncated rollouts) and
per-level MATH-500 breakdown."""
import argparse
import json
from pathlib import Path

import numpy as np

from sfr.retraction import find_episodes


def load_raw_metrics(path: Path, max_tok: int):
    rows = []
    with open(path) as f:
        for line in f:
            q = json.loads(line)
            rs = q["rollouts"]
            accs = [1.0 if r.get("correct") else 0.0 for r in rs]
            fmts = [1.0 if r.get("format_ok") else 0.0 for r in rs]
            truncs = [1.0 if (r.get("finish") == "length" or r.get("n_tokens", 0) >= max_tok) else 0.0 for r in rs]
            toks = [float(r.get("n_tokens", 0)) for r in rs]
            uncap = []
            for r in rs:
                txt = r.get("text", "")
                te = txt.find("</think>")
                uncap.append(float(len(find_episodes(txt if te < 0 else txt[:te]))))
            fin_n = sum(1 for t in truncs if t == 0.0)
            fin_corr = sum(a for a, t in zip(accs, truncs) if t == 0.0)
            rows.append({
                "qid": q["qid"],
                "level": int(q.get("level", 0) or 0),
                "acc": float(np.mean(accs)),
                "format_ok": float(np.mean(fmts)),
                "truncated": float(np.mean(truncs)),
                "mean_tokens": float(np.mean(toks)),
                "episodes_uncapped": float(np.mean(uncap)),
                "total_uncap": float(sum(uncap)),
                "total_toks": float(sum(toks)),
                "fin_n": float(fin_n),
                "fin_corr": float(fin_corr),
            })
    return rows


def summarize_budget(rows, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(rows)
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {"n_questions": n}
    for k in ("acc", "format_ok", "truncated", "mean_tokens", "episodes_uncapped"):
        vals = np.array([r[k] for r in rows], dtype=float)
        boots = vals[idx].mean(axis=1)
        out[k] = {
            "mean": float(vals.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        }
    # Ratio-of-sums: acc given finished, uncapped density per 100 tok
    fc = np.array([r["fin_corr"] for r in rows], dtype=float)
    fn = np.array([r["fin_n"] for r in rows], dtype=float)
    fc_boots = fc[idx].sum(axis=1) / np.maximum(1.0, fn[idx].sum(axis=1))
    out["acc_given_finished"] = {
        "mean": float(fc.sum() / max(1.0, fn.sum())),
        "ci95": [float(np.percentile(fc_boots, 2.5)), float(np.percentile(fc_boots, 97.5))],
        "n_finished": int(fn.sum()),
    }
    tu = np.array([r["total_uncap"] for r in rows], dtype=float)
    tt = np.array([r["total_toks"] for r in rows], dtype=float)
    d_boots = 100.0 * tu[idx].sum(axis=1) / np.maximum(1.0, tt[idx].sum(axis=1))
    out["uncapped_density_ratio"] = {
        "mean": float(100.0 * tu.sum() / max(1.0, tt.sum())),
        "ci95": [float(np.percentile(d_boots, 2.5)), float(np.percentile(d_boots, 97.5))],
    }
    lvls = sorted({r["level"] for r in rows if r["level"]})
    out["by_level"] = {
        str(l): {
            "acc": round(float(np.mean([r["acc"] for r in rows if r["level"] == l])), 4),
            "truncated": round(float(np.mean([r["truncated"] for r in rows if r["level"] == l])), 4),
            "mean_tokens": round(float(np.mean([r["mean_tokens"] for r in rows if r["level"] == l])), 1),
        }
        for l in lvls
    }
    return out


def paired_budget(rows_a, rows_b, n_boot=2000, seed=0):
    ma = {r["qid"]: r for r in rows_a}
    mb = {r["qid"]: r for r in rows_b}
    common = sorted(set(ma) & set(mb))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    out = {"n_common_questions": len(common)}
    for k in ("acc", "format_ok", "truncated", "mean_tokens", "episodes_uncapped"):
        diffs = np.array([mb[q][k] - ma[q][k] for q in common], dtype=float)
        boots = diffs[idx].mean(axis=1)
        out[k] = {
            "diff": float(diffs.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        }
    return out


def audit_training(e3_dir: Path, tau: float = 0.25, online_thresh: float = 0.165):
    """Compute per-run training trajectory summaries and penalty landing rates
    on correct vs incorrect/truncated rollouts."""
    out = {}
    rule_map = {
        "a_outcome": "none",
        "a_outcome_s1": "none",
        "b_penalize_all": "all",
        "c_penalize_bad": "c",
        "c_random": "c_rand",
        "c_random_s1": "c_rand",
        "e_online_low_ent": "e",
        "e_online_low_ent_s1": "e",
        "e_random": "e_rand",
    }
    for name, rule in rule_map.items():
        d = e3_dir / name
        lp = d / "train_log.jsonl"
        if not lp.exists():
            continue
        logs = [json.loads(l) for l in open(lp) if l.strip()]
        if not logs:
            continue
        l20 = logs[-20:]
        s1_60 = logs[:60]
        entry = {
            "n_steps": len(logs),
            "last20_acc": round(float(np.mean([r["acc"] for r in l20])), 4),
            "last20_len": round(float(np.mean([r["len"] for r in l20])), 1),
            "last20_kl": round(float(np.mean([r["kl"] for r in l20])), 4),
            "max_kl": round(float(max(r["kl"] for r in logs)), 4),
            "s1_60_penalized_per_rollout": round(float(np.mean([r.get("penalized_per_rollout", 0.0) for r in s1_60])), 3),
            "s1_60_episodes_per_rollout": round(float(np.mean([r.get("episodes_per_rollout", 0.0) for r in s1_60])), 3),
            "s1_60_approx_offset": round(float(-0.35 * np.mean([r.get("penalized_per_rollout", 0.0) for r in s1_60])), 3),
        }
        rdir = d / "rollouts"
        if rdir.exists() and rule != "none":
            c_pen, c_tot, w_pen, w_tot = 0.0, 0, 0.0, 0
            for rf in sorted(rdir.glob("step*.jsonl")):
                recs = [json.loads(l) for l in open(rf)]
                all_eps = [e for rec in recs for e in rec.get("episodes", [])]
                if not all_eps:
                    continue
                if rule == "all":
                    p_rand = 1.0
                elif rule.startswith("c"):
                    p_rand = sum(1 for e in all_eps if e.get("delta", 0.0) <= tau) / len(all_eps)
                else:
                    p_rand = sum(
                        1 for e in all_eps
                        if (e.get("pre_first_entropy") if e.get("pre_first_entropy") is not None else 999.0) <= online_thresh
                    ) / len(all_eps)
                for rec in recs:
                    corr = bool(rec.get("correct"))
                    for e in rec.get("episodes", []):
                        if rule == "all":
                            v = 1.0
                        elif rule == "c":
                            v = 1.0 if e.get("delta", 0.0) <= tau else 0.0
                        elif rule == "e":
                            ent = e.get("pre_first_entropy")
                            v = 1.0 if (ent is not None and ent <= online_thresh) else 0.0
                        else:
                            v = p_rand
                        if corr:
                            c_tot += 1
                            c_pen += v
                        else:
                            w_tot += 1
                            w_pen += v
            entry["pen_rate_correct_rollouts"] = round(float(c_pen / max(1, c_tot)), 4)
            entry["pen_rate_wrong_rollouts"] = round(float(w_pen / max(1, w_tot)), 4)
            entry["pen_rate_gap_corr_minus_wrong"] = round(
                float(c_pen / max(1, c_tot) - w_pen / max(1, w_tot)), 4
            )
            entry["n_ep_correct_rollouts"] = c_tot
            entry["n_ep_wrong_rollouts"] = w_tot
        out[name] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget_dir", required=True)
    ap.add_argument("--max_tokens", type=int, required=True)
    ap.add_argument("--suffix", required=True, help="filename suffix after run name, e.g. _test500_n4_tok4096.jsonl")
    ap.add_argument("--runs", nargs="+", required=True, help="ordered run names (first is reference)")
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit_e3_dir", default=None)
    ap.add_argument("--audit_out", default=None)
    args = ap.parse_args()

    bdir = Path(args.budget_dir)
    parsed = {}
    for name in args.runs:
        p = bdir / f"{name}{args.suffix}"
        if p.exists():
            parsed[name] = load_raw_metrics(p, args.max_tokens)

    res = {"max_tokens": args.max_tokens, "runs": {}, "paired_vs_first": {}, "targeted_pairs": {}}
    order = [n for n in args.runs if n in parsed]
    ref = order[0]
    for name in order:
        res["runs"][name] = summarize_budget(parsed[name])
        if name != ref:
            res["paired_vs_first"][f"{name}_minus_{ref}"] = paired_budget(parsed[ref], parsed[name])
    for pair in args.pairs:
        b_name, a_name = pair.split(":", 1)
        if a_name in parsed and b_name in parsed:
            res["targeted_pairs"][f"{b_name}_minus_{a_name}"] = paired_budget(parsed[a_name], parsed[b_name])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"Wrote {args.out} ({len(order)} runs)")

    if args.audit_e3_dir and args.audit_out:
        audit = audit_training(Path(args.audit_e3_dir))
        Path(args.audit_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.audit_out).write_text(json.dumps(audit, indent=2, ensure_ascii=False))
        print(f"Wrote {args.audit_out} ({len(audit)} runs)")


if __name__ == "__main__":
    main()
