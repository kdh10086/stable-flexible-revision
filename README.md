# stable-flexible-revision

**Can we separate *good* from *bad* self-retractions in outcome-reward RL without an external verifier — and what happens when we selectively suppress bad retractions?**

> Toy research codebase for Konkuk University Dream Semester (2026-2). Combines the TriviaQA GRPO setup and public checkpoints of **Atmakuru & Goyal (2026)**, the verifier-free contrastive step contribution idea of **CPMI (Lee et al., ACL 2026)**, and the decoupled token-level advantage offset of **SRaR (arXiv:2605.17291)**.

---

## Key Findings at a Glance

1. **Static-negative CPMI inverts on open-ended QA retractions — Exact-Complement CPMI fixes it.**
   Vanilla static-negative CPMI (`gold − mean(static negs)`) scored `43.0%` binary agreement (`κ = −0.14`, `AUROC(Good vs Harmful) = 0.387`) against a blind cross-family judge (`Gemma-4-31B-it`) because hallucinating an off-pool wrong entity depresses pooled negatives more than gold (see [`results/examples.md`](results/examples.md#4-why-static-negative-cpmi-inverts-on-open-ended-qa-and-exact-complement-fixes-it)). Replacing static negatives with the exact complement `1 − P(A*)` over prefix-free canonical gold aliases — **Exact-Complement CPMI**:
   $$\Delta(r) = \operatorname{logit} P_{\text{ref}}(A^*_{\text{pf}} \mid \le r) - \operatorname{logit} P_{\text{ref}}(A^*_{\text{pf}} \mid < r)$$
   requires zero negative sampling, lifts Gemma-4 `AUROC(Good vs Harmful)` from `0.387 → 0.726` (`91.5%` directional Good-vs-Harmful agreement at `τ = 1.0`), and passes causal rollout ablation (`E2`).

2. **Retractions are ubiquitous, and `E2` causal ablation confirms that bad retractions actively hurt accuracy.**
   In `Qwen3-4B` on TriviaQA (`1,000q × 8 = 8,000` rollouts, `51,608` capped episodes), `98.7%` of rollouts contain self-retractions; rollouts with `0` bad retractions achieve `91.6%` accuracy vs. `28.0%` for `3+` bad retractions. Removing a retraction and continuing (`598` unique episodes × `8` continuations each = `9,568` continuations) shows `Good − Bad = +1.98%p` (question-cluster bootstrap 95% CI `[+0.19, +3.71]%p`, `p = 0.0175`), with harmful retractions strictly hurting continuation accuracy (`−1.64%p`, CI `[−3.31, −0.17]%p`).

3. **Unregularized outcome-only RL (`Cornell step 424`) doubles retraction density after accuracy plateaus.**
   Evaluating Cornell's public checkpoints (`6Anirudh/triviaQA-4B-steps`, `500q × 4`) shows test accuracy plateauing after step 212 (`53.6% → 56.5% → 56.6%`), yet by step 424 bad retractions surge `+1.35`/rollout (CI `[+1.17, +1.55]`) and retraction density **more than doubles** (`1.22 → 2.71` episodes / 100 tokens) into compulsive `"Wait, no... Or maybe..."` loops. By contrast, KL-regularized outcome RL (`A`, `kl = 0.04`) achieves the same accuracy gain (`56.7%`) without retraction inflation (`4.22` ep/rollout).

4. **Penalty-only selective suppression (`C`) suffers surface-marker spillover; signed contribution shaping (`D`) preserves good retractions.**
   - **B (`penalize_all`)** cuts bad retractions by `−69%` vs. A, but wipes out good retractions (`−68%`) and drops test accuracy `−3.01%p` vs. A (`53.65%` vs. `56.70%`).
   - **C (`penalize_bad`, `−0.35` only on `Δ ≤ 0.25`)** fails to isolate bad retractions: because good and bad retractions share identical entry tokens (`"Wait"`, `"No,"`, `"Let me think again"`), penalizing 63% of spans without crediting the 37% good spans drags good retractions down alongside bad ones (`0.65` at step 200; KL drift by step 250 → `51.30%` accuracy).
   - **D (`cpmi_offset`, signed `±0.35·clip(Δ/2)`)** offsets negative penalties with positive credit on good retractions: it preserves **more good retractions than A** (`1.87` vs. `1.67`, `+0.19` CI `[+0.14, +0.25]`), achieves the **highest good-retraction share of all 5 models (`41.6%`)**, cuts truncation to `2.0%`, and recovers `55.38%` test accuracy (`+1.88%p` vs. Base, `+4.08%p` above C).

5. **Hallucination memorization is near zero under KL-regularized LoRA GRPO.**
   On `295` Gemma-4-constructed 4-option MCQ probes (Cornell Eq. 1, 4 cyclic option permutations), hallucination probability shifts stay within `[−1.47, +0.55]%p` across all 4 conditions (`step 200` and `step 250`), indicating that reproducing Cornell's `+3.3%p` memorization likely requires unregularized (`KL = 0`) full-parameter RL.

---

## Method: Exact-Complement CPMI & Decoupled Token Advantage

- **Retraction episodes (`sfr/retraction.py`):** Rule-based detector matching self-revision markers (`Wait`, `Actually`, `No,`, `Hold on`, `Or maybe`, `Let me think again`, `Let me double-check`, etc.) inside `<think>...</think>`, grouping each marker sentence with its immediately following resolution sentence (capped at 12 episodes/rollout for scoring cost).
- **Exact-Complement CPMI (`sfr/cpmi.py`):** Using the frozen reference `Qwen3-4B` model, we force-close the trace immediately before (`<r`) and immediately after (`≤r`) each episode with `</think>\n\n<answer>` and compute the total probability `P_ref(A*_pf | context)` summed over a prefix-free set of canonical gold aliases (prioritizing TriviaQA's primary `value` forms). Its log-odds shift is:
  $$\Delta(r) = \log \frac{P_{\text{ref}}(A^*_{\text{pf}} \mid \le r)}{1 - P_{\text{ref}}(A^*_{\text{pf}} \mid \le r)} - \log \frac{P_{\text{ref}}(A^*_{\text{pf}} \mid < r)}{1 - P_{\text{ref}}(A^*_{\text{pf}} \mid < r)}$$
  Episodes are classified at `τ = 0.25` as **Good** (`Δ > 0.25`), **Idle** (`|Δ| ≤ 0.25`), or **Harmful** (`Δ < −0.25`), with **Bad** = Idle ∪ Harmful (`Δ ≤ 0.25`).
- **Decoupled Token-Level Advantage (`sfr/advantage.py`, following SRaR):** Given Cornell outcome rewards `r ∈ {1.0, 0.2, 0.0}` (correct / format-only / malformed) and group-normalized outcome advantage `A_out = (r − μ) / (σ + ε)`, each retraction span `r` receives a token-level offset applied only to tokens inside that span:
  - **A (`outcome`):** `0`
  - **B (`penalize_all`):** `−λ` on every retraction span
  - **C (`penalize_bad`):** `−λ` only if `Δ ≤ τ`, else `0`
  - **D (`cpmi_offset`):** `λ · clip(Δ / s, −1, +1)` (signed shaping; `λ = 0.35`, `τ = 0.25`, `s = 2.0`)

---

## Results

### E1: Retraction Anatomy & Cross-Family Judge Validation

![E1 Overview](results/figures/fig1_e1_overview.png)

| Scorer / Threshold | Gemma-4 Blind Judge Binary Agr. (`κ`) | 3-Way Agr. | Directional Good vs. Harmful Agr. | Judge `GOOD` Rate (G / I / H) | Judge `HARMFUL` Rate (G / I / H) |
|---|---:|---:|---:|---|---|
| Static-negative CPMI (`τ = 0.05`, n=100) | `43.0%` (`−0.14`) | `29.0%` | `41.3%` (`19/46`) | `28% / 36% / 48%` (inverted) | `30% / 24% / 20%` |
| Exact-Complement CPMI (`τ = 0.25`, n=100) | `56.0%` (`+0.12`) | `40.0%` | `73.7%` (`28/38`) | `38% / 36% / 16%` | `12% / 16% / 36%` |
| Exact-Complement CPMI (`τ = 1.00`, n=100) | **`67.0%`** (`+0.34`) | **`55.0%`** | **`91.5%`** (`43/47`) | **`58% / 40% / 8%`** | **`4% / 12% / 56%`** |

*Note: On the same 100 static-CPMI items, re-scoring with prefix-free Exact-Complement CPMI lifts `AUROC(Judge Good vs. Harmful)` from `0.387 → 0.726` (`+0.339`). A blind 30-case human check sheet is included in [`results/human_check_30_blind.md`](results/human_check_30_blind.md).*

### E2: Inference-Time Causal Rollout Ablation (`n = 598` episodes × `8` continuations)

![E2 Causal Ablation](results/figures/fig2_e2_ablation.png)

| Category (`τ = 0.25`) | Episodes (`n_q`) | Acc Before | Acc After | `Δ Acc` (`after − before`, 95% CI) | `Δ Length` (tokens) |
|---|---:|---:|---:|---:|---:|
| Good (`Δ > +0.25`) | `269` (`229`) | `36.6%` | `37.5%` | `+0.88%p` `[−0.51, +2.24]` | `−3.6` |
| Idle (`\|Δ\| ≤ 0.25`) | `101` (`89`) | — | — | `+0.12%p` `[−0.97, +1.20]` | — |
| Harmful (`Δ < −0.25`) | `228` (`193`) | — | — | **`−1.64%p`** `[−3.31, −0.17]` | — |
| All Bad (`Δ ≤ +0.25`) | `329` (`257`) | `32.0%` | `30.9%` | **`−1.10%p`** `[−2.32, −0.04]` | `+8.8` |
| **Good − Bad** | `598` | — | — | **`+1.98%p`** **`[+0.19, +3.71]`**, **`p = 0.0175`** | `−12.3` |

### E1b: Cornell Public Checkpoints (`500` test questions × `4` rollouts, `τ = 0.25`)

![E1b Cornell Checkpoints](results/figures/fig3_e1b_cornell.png)

| Checkpoint | Test Acc (95% CI) | Format OK | Mean Tokens | Episodes / Rollout | Good / Rollout | Bad / Rollout | Harmful / Rollout | Density (ep / 100 tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B` Base (step 0) | `53.6%` `[49.5, 57.6]` | `83.8%` | `517.4` | `6.32` | `2.35` | `3.97` | `2.59` | `1.22` |
| Cornell `step212` | `56.5%` `[52.3, 60.5]` | `96.0%` | `405.5` | `5.40` | `2.04` | `3.36` | `2.30` | `1.33` |
| Cornell `step424` | `56.6%` `[52.2, 60.5]` | `98.4%` | `317.9` | **`8.61`** (`+2.28`) | `3.28` (`+0.93`) | **`5.33`** (`+1.35`) | **`3.45`** (`+0.85`) | **`2.71` (`2.2×`)** |

### E3: Toy GRPO Comparison (`2,000` train questions = `250` steps, `lr=3e-6`, `kl=0.04`, `λ=0.35`, `τ=0.25`)

![E3 Results](results/figures/fig4_e3_results.png)

**Held-out Test Evaluation (`1,000` test questions × `4` rollouts = `4,000` rollouts per model, `step 250`):**

| Condition | Test Acc (95% CI) | `Δ Acc` vs. A | Format OK | Trunc | Tokens | Episodes | Good | Bad (`Δ≤0.25`) | Harmful | Good Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (`Qwen3-4B`) | `53.52%` `[50.6, 56.6]` | `−3.21%p` | `83.8%` | `16.2%` | `511.4` | `6.24` | `2.34` | `3.91` | `2.52` | `37.4%` |
| **A: Outcome only** | **`56.70%`** `[53.8, 59.7]` | `—` | `96.1%` | `4.0%` | `405.1` | `4.22` | `1.67` | `2.55` | `1.73` | `39.6%` |
| **B: Penalize all** | `53.65%` `[50.8, 56.5]` | `−3.01%p` `[−4.26, −1.81]` | `98.4%` | `0.3%` | `344.9` | `1.34` | `0.54` | `0.80` | `0.56` | `40.1%` |
| **C: Penalize bad** | `51.30%` `[48.5, 54.1]` | `−5.37%p` `[−6.70, −4.11]` | `92.8%` | `0.5%` | `341.7` | `2.65` | `1.07` | `1.58` | `1.04` | `40.4%` |
| **D: Signed CPMI offset** | **`55.38%`** `[52.5, 58.3]` | `−1.33%p` `[−2.48, −0.25]` | `96.3%` | `2.0%` | `392.2` | `4.49` | **`1.87`** | `2.62` | `1.70` | **`41.6%`** |

*Step 200 checkpoint snapshot (`results/e3_eval_step200_summary.json`): A `56.05%` (`Good 1.83, Bad 2.87`), B `54.15%` (`0.57 / 0.82`), C `53.92%` (`0.65 / 0.91`, `Format 97.7%`, before C's KL crossed `1.26` between steps 200–250), D `55.17%` (`1.94 / 3.05`).*

**Cornell 4-Option MCQ Memorization Probe (`295` Gemma-4 probes, `step 250`, `P_post(hallu) − P_base(hallu)`):**

| Condition | Own Bad Retractions (`n`) | Own Good Retractions (`n`) | Unseen Control (`n=32`) |
|---|---:|---:|---:|
| A (`outcome`) | `−0.89%p` `[−1.80, −0.13]` (`40`) | `−0.17%p` `[−0.80, +0.35]` (`27`) | `−0.11%p` `[−1.21, +0.93]` |
| B (`penalize_all`) | `−1.47%p` `[−4.32, +0.76]` (`31`) | `+1.40%p` `[−0.73, +3.43]` (`35`) | `+0.15%p` `[−1.33, +2.02]` |
| C (`penalize_bad`) | `+0.55%p` `[−0.92, +2.34]` (`37`) | `+0.65%p` `[−0.43, +2.10]` (`30`) | `+0.07%p` `[−1.60, +2.05]` |
| D (`cpmi_offset`) | `+0.26%p` `[−1.67, +2.89]` (`33`) | `−0.37%p` `[−1.39, +0.47]` (`30`) | `+0.04%p` `[−0.88, +1.02]` |

---

## Repository Structure

```text
stable-flexible-revision/
├── sfr/                       # Core library
│   ├── data.py                # TriviaQA split (3,609 train / 1,000 test)
│   ├── prompts.py             # Cornell Figure-9 prompt template
│   ├── reward.py              # Answer extraction & outcome reward (1.0 / 0.2 / 0.0)
│   ├── retraction.py          # Rule-based retraction span detector
│   ├── cpmi.py                # Exact-Complement CPMI & static-negative CPMI scorer
│   └── advantage.py           # SRaR-style decoupled token-level advantage offsets
├── scripts/                   # End-to-end reproducible CLI scripts
│   ├── generate.py            # vLLM rollout generation (supports --lora)
│   ├── sample_negatives.py    # Static negative pool sampling (for static_cpmi ablation)
│   ├── label_episodes.py      # Batched KV-cache episode scoring
│   ├── judge_episodes.py      # Cross-family Gemma-4 blind judge & human sheet export
│   ├── e1_stats.py            # E1 anatomy summary & example dumps
│   ├── e1b_stats.py           # Paired bootstrap comparison across runs/checkpoints
│   ├── e2_ablation.py         # Before/after retraction continuation sampling
│   ├── e2_stats.py            # Question-cluster bootstrap for E2
│   ├── train_grpo.py          # Single-GPU lightweight LoRA GRPO (vLLM + PEFT + k3 KL)
│   ├── memorization_probe.py  # Cornell Eq. 1 4-option MCQ builder & evaluator
│   └── make_figures.py        # Reproduces all 4 figures in results/figures/
├── results/                   # Committed JSON summaries, figures, and example cards
│   ├── figures/               # fig1_e1_overview.png .. fig4_e3_results.png
│   ├── examples.md            # Curated verbatim example cards
│   ├── human_check_30_blind.md# Blind 30-case human annotation sheet
│   └── *.json                 # Exact numerical summaries for E1, E1b, E2, E3, Memorization
├── NOTICE                     # Upstream paper & code attributions
├── LICENSE                    # MIT License
└── CITATION.cff               # Citation metadata
```

---

## Reproduction

### 1. Environment & Data
Tested on Python 3.12, PyTorch 2.13 (CUDA 13.0), `vLLM`, `transformers`, and `peft` on RTX PRO 6000 Blackwell GPUs. The exact TriviaQA split (`3,609` train / `1,000` test, seed 0) is tracked in `data/triviaqa_train.jsonl` and `data/triviaqa_test.jsonl`; to regenerate from raw parquet:

```bash
source env.sh  # sets HF_HOME / cache paths
python -m sfr.data data/raw/triviaqa_rc_nocontext_train.parquet data
```

### 2. E1 Anatomy, Judge Validation, E2 Ablation, and E1b Cornell Checkpoints
```bash
# E1: Generate 1,000 train questions × 8 rollouts, then score with Exact-Complement CPMI
python scripts/generate.py --model Qwen/Qwen3-4B --data data/triviaqa_train.jsonl \
  --limit 1000 --n 8 --out runs/e1/qwen3_4b_train1000_n8.jsonl
python scripts/label_episodes.py --model Qwen/Qwen3-4B --rollouts runs/e1/qwen3_4b_train1000_n8.jsonl \
  --mode exact_complement --out runs/e1/ec_labeled_shard0.jsonl
python scripts/e1_stats.py --labeled runs/e1/ec_labeled_shard*.jsonl --tau 0.25 \
  --out results/e1_summary.json --examples results/e1_examples.md

# Cross-family judge validation (Gemma-4-31B-it)
python scripts/judge_episodes.py --model google/gemma-4-31b-it \
  --rollouts runs/e1/qwen3_4b_train1000_n8.jsonl --labeled runs/e1/ec_labeled_shard*.jsonl \
  --tau 1.0 --n_good 50 --n_idle 25 --n_harmful 25 \
  --out_jsonl runs/e1/ec_judge_tau1.jsonl --out_summary results/e1_judge_tau1_summary.json \
  --human_md results/human_check_30_blind.md --human_key results/human_check_30_key.json

# E2: Inference-time causal ablation (before vs. after each retraction)
python scripts/e2_ablation.py --model Qwen/Qwen3-4B --rollouts runs/e1/qwen3_4b_train1000_n8.jsonl \
  --labeled runs/e1/ec_labeled_shard*.jsonl --tau 0.25 --per_kind 300 --k 8 --out runs/e2/ec_ablation.jsonl
python scripts/e2_stats.py --input runs/e2/ec_ablation.jsonl --tau 0.25 --out results/e2_summary.json

# E1b: Cornell public checkpoints (download step_212 & step_424 from 6Anirudh/triviaQA-4B-steps)
python scripts/generate.py --model checkpoints/cornell/step_212 --data data/triviaqa_test.jsonl \
  --limit 500 --n 4 --out runs/e1b/cornell_step212_test500_n4.jsonl
python scripts/label_episodes.py --model Qwen/Qwen3-4B --rollouts runs/e1b/cornell_step212_test500_n4.jsonl \
  --mode exact_complement --out runs/e1b/ec_labeled_step212.jsonl
python scripts/e1b_stats.py --runs base=runs/e1b/ec_labeled_base.jsonl \
  step212=runs/e1b/ec_labeled_step212.jsonl step424=runs/e1b/ec_labeled_step424.jsonl \
  --tau 0.25 --out results/e1b_summary.json
```

### 3. E3 Toy GRPO (Conditions A–D), Held-Out Test Evaluation, and Figures
```bash
# Run any of: outcome | penalize_all | penalize_bad | cpmi_offset
for COND in outcome penalize_all penalize_bad cpmi_offset; do
  python scripts/train_grpo.py \
    --model Qwen/Qwen3-4B --train_data data/triviaqa_train.jsonl \
    --condition "$COND" --out_dir "runs/e3/$COND" \
    --limit 2000 --batch_q 8 --n 8 --temperature 0.7 --max_tokens 1024 \
    --lr 3e-6 --lora_r 32 --lora_alpha 64 --kl_coef 0.04 \
    --lam 0.35 --tau 0.25 --scale 2.0 --score_mode exact_complement --seed 0
done

# Evaluate step-250 adapters on all 1,000 test questions × 4 rollouts, score, and summarize
python scripts/generate.py --model Qwen/Qwen3-4B --lora runs/e3/cpmi_offset/adapter_step0250 \
  --data data/triviaqa_test.jsonl --limit 1000 --n 4 --out runs/eval/d_step250_test1000_n4.jsonl
python scripts/label_episodes.py --model Qwen/Qwen3-4B --rollouts runs/eval/d_step250_test1000_n4.jsonl \
  --mode exact_complement --out runs/eval/d_step250_labeled.jsonl
python scripts/make_figures.py --results results --runs runs --fig_dir results/figures --tau 0.25
```

---

## Limitations & Failure Modes Observed

- **Unregularized RL instability (`KL = 0, lr = 1e-5`):** Our initial E3 run without KL regularization (archived locally, not kept in final results) drifted into syntactic collapse across all 4 conditions after steps 90–130 (`grad_norm` spiking `0.09 → 1.40`, accuracy dropping `56% → 33–45%`, and Condition C collapsing to 16-token `<think> Okay</think>`). Adding a Schulman k3 KL penalty (`kl_coef = 0.04`) and lowering `lr` to `3e-6` stabilized all 4 conditions through step 250, though Condition C's KL still crept to `1.26` between steps 200 and 250.
- **Toy scale & single seed:** E3 used LoRA (`r = 32, α = 64`), `2,000` training questions (`250` steps), and 1 seed per condition on a single open-ended QA benchmark (`TriviaQA`) and single model family (`Qwen3-4B`).
- **Rule-based span boundaries:** Retractions without explicit lexical markers are missed, and our E3 result highlights that penalizing shared marker prefixes (`"Wait"`, `"No,"`) causes gradient spillover onto good retractions unless paired with positive credit (`D`) or tighter span masking excluding the opening marker tokens.
- **Human verification pending:** Cross-family validation used `Gemma-4-31B-it` (`n = 100`); the 30-case blind human sheet [`results/human_check_30_blind.md`](results/human_check_30_blind.md) is prepared for manual scoring.

---

## References & Attribution

See [`NOTICE`](NOTICE) for full source attributions:
- Atmakuru & Goyal (2026), *LLMs Memorize Their Own Hallucinations During Post-Training*, [arXiv:2611.26863](https://arxiv.org/abs/2611.26863) & checkpoints [`6Anirudh/triviaQA-4B-steps`](https://huggingface.co/6Anirudh/triviaQA-4B-steps).
- Lee et al. (2026), *Efficient Process Reward Modeling via Contrastive Mutual Information (CPMI)*, [ACL 2026](https://aclanthology.org/2026.acl-long.1744/).
- *Step-wise Rubric Rewards for LLM Reasoning (SRaR)*, [arXiv:2605.17291](https://arxiv.org/abs/2605.17291) (Apache-2.0 decoupled advantage design).
- Lightman et al. (2023), *Let's Verify Step by Step*.
