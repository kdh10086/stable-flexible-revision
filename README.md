# stable-flexible-revision

**Should RL penalize *bad* self-retractions — and can it actually tell them apart from good ones?**

<p align="left">
  <a href="#the-short-story">Overview</a> ·
  <a href="#part-1--triviaqa-penalties-hurt">TriviaQA (Part 1)</a> ·
  <a href="#part-2--math-500-suppression-flips-sign">MATH-500 (Part 2)</a> ·
  <a href="#why-this-happened">Why This Happened</a> ·
  <a href="#method">Method</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#limitations">Limitations</a>
</p>

When a reasoning model writes *"Wait, let me check that again..."*, it might be catching a real mistake. Or it might be burning tokens in circles.

We tested verifier-free retraction penalties in `Qwen3-4B` LoRA-GRPO across two opposite regimes: **factual recall (TriviaQA)** and **multi-step math (MATH-500)**. Every labeled shaping run is paired with a batch-matched random control that applies the exact same penalty count at random.

**The verdict is split in half.** Switching from TriviaQA to MATH flipped the sign of retraction suppression completely — from hurting accuracy (`−5.1%p`) to boosting it (`+8.3%p`, with shorter traces even at `8,192` tokens). Yet in *both* tasks, selective targeting never beat unselective or random penalties on accuracy.

![Part 1 TriviaQA vs Part 2 MATH-500 synthesis](results/math/figures/05_triviaqa_vs_math_synthesis.png)

*Figure 1. Accuracy change against outcome-only GRPO (`A`, 2-seed mean) by share of retractions penalized. Hollow circles are batch-matched random controls. Task structure flips the slope from negative to positive; selectivity loses to the gray dose–response line in both.*

---

## The Short Story

| | Part 1 · TriviaQA (factual recall) | Part 2 · MATH-500 (multi-step reasoning) |
|---|---|---|
| **Base `Qwen3-4B` failure mode** | Missing parametric facts (`53.5%`, `511` tok) | Overthinking into truncation (`56.8%` at `2k`; `95%+` acc when finished) |
| **Blind Gemma-4 judge (`n=100`)** | Post-hoc `Δ`: `56%` agr at `τ=0.25` (below `70%` target) | Post-hoc `Δ` fails (`AUROC 0.422`); **online entropy wins (`0.654–0.660`)** |
| **Fresh OOS continuation (`n=300`)** | `Δ` `0.00%p` (`p=0.53`), `78.7%` unchanged, `+9` tok/ep | `Δ` `+2.08%p` (`p=0.072`), `74.7%` unchanged, **`+28` tok/ep (3× tax)** |
| **RL effect vs outcome-only `A`** | Every penalty hurts (`A 56.4%` > `B 53.7%` > `C 51.3%`) | Every penalty helps (`A 65.8%` < `C/E/rand ~71.3%` < **`B 74.1%`**) |
| **Selective vs matched random** | `C (51.3%) < C-random (54.0%)` | `C (70.9%) ≈ C-rand (71.3%)`, `E (71.3%) ≈ E-rand (71.8%)` |
| **Did composition actually shift?** | No — good share locked at `40%` in all 9 runs | **Yes, only in online `E`** (`+4.4%p` high-entropy share vs `A`) |
| **Winner** | **`A` (outcome only)** | **`B` (penalize all)** across `2k / 4k / 8k` budgets |

Three things stood out:

- **Post-hoc gold scoring (`Δ`) broke in RL on both tasks.** On TriviaQA it did worse than random masking (`−2.7%p`). On MATH it fell below chance even on offline blind judging (`AUROC 0.422`).
- **Online signals fixed observability.** Measuring pre-retraction answer entropy without the gold answer jumped judge AUROC to `0.654–0.660`. In RL, `E` was the only method that actually shifted retraction composition (`+2.3–2.8%p` over `E-random`, both seeds).
- **On accuracy, global suppression still won MATH.** Penalizing *every* retraction (`B`) beat `A` by `+8.25%p` at `2,048` tokens, `+3.55%p` at `4,096`, and `+2.20%p` at `8,192` — while cutting `148` to `386` tokens per solution.

---

## Part 1 · TriviaQA: Penalties Hurt

We started on Atmakuru & Goyal's TriviaQA setup (`3,609` train / `1,000` test, `max_tokens=1024`, `250` GRPO steps). Our outcome-only baseline `A` hit `56.7%` (`s0`) and `56.0%` (`s1`), matching Cornell's public `step 212` checkpoint (`56.5%`).

Then we turned on retraction penalties. None of them beat `A`.

![TriviaQA E3 results and matched diagnostic controls](results/figures/fig5_e3_diagnostics.png)

*Figure 2. TriviaQA test accuracy (`1,000 × 4`, step 250), good-retraction share, and training diagnostics. Hollow markers are matched controls. Question-cluster bootstrap CIs exclude training-seed variance (`A` seeds differ by `0.7%p`).*

Look at Panel B first: good-retraction share sat glued around `40%` (`39.6%–41.6%`) across all nine runs. Condition `C` was supposed to cut bad retractions while sparing good ones. Instead it shrank both together, and dropped `−5.37%p` below `A`.

The diagnostic controls ruled out the usual excuses:

- **`C-random` (`54.0%`) beat `C` (`51.3%`) by `+2.68%p [+1.50, +3.76]`.** Same penalty count per batch (`~−42`/rollout), random selection. `C` even penalized correct rollouts *less* often than `C-random` (`56.0%` vs `62.0%`), yet lost more accuracy.
- **`D-shuffle` (`56.0%`) matched `D` (`55.3%`).** Shuffling the signed `Δ` offsets across a batch did not hurt `D` at all (`+0.60%p [−0.45, +1.68]`). `D` stayed close to `A` simply because its net offset was tiny (`−5`/rollout), not because the model used the sign of `Δ`.
- **Where penalties land matters more than size.** Three runs shared the same `~−40` early penalty mass and landed miles apart: `C-random 54.0%`, `C 51.3%`, and `C-nomarker 45.0%` (single-seed collapse, `KL 1.99`, where exempting marker tokens triggered free-marker loops).

### Two useful side findings from TriviaQA

First, **vanilla static-negative CPMI inverted on open-ended QA.** When a model hallucinates an entity outside the pre-sampled negative pool, every pooled negative drops faster than the gold answer — so a bad retraction scores *positive*. Against blind `Gemma-4-31B-it` (`n=100`), static CPMI agreed only `43%` of the time (`κ = −0.14`, `AUROC 0.387`). Swapping the negative pool for the exact complement `1 − P(A*)` turned the score into a **gold log-odds shift** (`Δ`) and fixed the inversion (`56%` at `τ=0.25`, `67%` at `τ=1.0`, `91.5%` directional on non-idle spans — still below our `70%` G2 target; see [Figure 1](results/figures/fig1_e1_overview.png) and [`results/examples.md`](results/examples.md)).

Second, **Cornell's public checkpoints enter compulsive retraction loops late in training.** Accuracy peaks by `step 212` (`56.5%`) and stalls at `step 424` (`56.6%`). Past that plateau, uncapped retraction density nearly doubles to `3.65` per 100 tokens (`1.96×` base).

![Cornell public checkpoints uncapped retraction density](results/figures/fig3_e1b_cornell.png)

*Figure 3. Cornell public checkpoints (`500 × 4`, uncapped counts). Accuracy plateaus after step 212 while retraction density jumps `1.55 → 3.65` per 100 tokens.*

<details>
<summary><strong>Full Part 1 tables (TriviaQA E1, E2, E3, and MCQ memorization probes)</strong></summary>

#### TriviaQA E3 & Matched Controls (`1,000 × 4`, step 250)

| Condition | Seed | Acc (95% CI) | Δ vs `A(s0)` | Tok | Uncapped Ep (per 100 tok) | Good % | Last-20 KL |
|---|---:|---:|---:|---:|---|---:|---:|
| Base (`Qwen3-4B`) | — | `53.52%` `[50.6, 56.6]` | `−3.21%p` | `511` | `9.20` (`1.80`) | `37.4%` | `0.00` |
| **A** (`outcome`) | 0 / 1 | `56.70%` / `56.03%` | `—` / `−0.70%p` | `405` / `402` | `4.56` / `4.72` | `39.6%` / `40.3%` | `0.47` / `0.45` |
| **D-shuffle** *(ctrl)* | 0 | `56.00%` `[53.2, 58.9]` | `−0.73%p` | `394` | `4.26` (`1.08`) | `40.4%` | `0.57` |
| **D** (`cpmi_offset`) | 0 / 1 | `55.38%` / `55.30%` | `−1.33%p` / `−1.45%p` | `392` / `409` | `4.63` / `4.33` | `41.6%` / `41.2%` | `0.77` / `0.65` |
| **C-random** *(ctrl)* | 0 | `53.97%` `[51.1, 56.9]` | `−2.68%p` | `318` | `2.17` (`0.68`) | `39.7%` | `1.27` |
| **B** (`penalize_all`) | 0 | `53.65%` `[50.8, 56.5]` | `−3.01%p` | `345` | `1.34` (`0.39`) | `40.1%` | `1.04` |
| **C** (`penalize_bad`) | 0 | `51.30%` `[48.5, 54.1]` | `−5.37%p` | `342` | `2.66` (`0.78`) | `40.4%` | `1.13` |
| **C-nomarker** *(ctrl)* | 0 | `45.00%` `[42.4, 47.8]` | `−11.66%p` | `477` | `10.48` (`2.20`) | `40.0%` | `1.99` |

- **TriviaQA Judge (`n=100`):** Static CPMI `43.0%` (`κ=−0.14`); Gold log-odds shift `56.0%` (`τ=0.25`, `κ=+0.12`) / `67.0%` (`τ=1.0`, `κ=+0.34`, `91.5%` directional on `47/100` non-idle). Full plot: [`fig1_e1_overview.png`](results/figures/fig1_e1_overview.png).
- **TriviaQA E2 (`n=300` fresh OOS, `seed=101`):** Good `+0.92%p`, Bad `+0.92%p`, Idle `+3.00%p` (unadjusted 5-subgroup multiple testing), Harmful `−0.12%p` → `Good − Bad = 0.00%p [−2.99, +3.27], p = 0.532`, `78.7%` unchanged. Formula-excluded combined (`n=598`): `+0.79%p, p = 0.214` (`80.1%` unchanged).
- **Cornell MCQ Memorization Probes (`295` probes, `27–40`/bucket, no positive control):** `P_post(hallu) − P_base(hallu)` stayed inside `[−1.47, +1.40]%p` across `A–D` — not detected at this scale. Training curves: [`fig4_e3_results.png`](results/figures/fig4_e3_results.png).

</details>

---

## Part 2 · MATH-500: Suppression Flips Sign

TriviaQA left two obvious open questions. Maybe factual recall simply isn't a task where self-revision can create missing knowledge. And maybe hindsight scores (`Δ`) fail because the policy has no access to the gold answer while generating.

So we moved to **MATH** (`7,496` clean train items from `MATH-lighteval` L1–L5, `0` normalized-text overlap with `MATH-500` test, `max_tokens=2048`) and tested **generation-time observable signals** computed without the gold answer.

### 1. Offline audit: online entropy beats post-hoc `Δ` decisively

On `4,000` frozen `Qwen3-4B` rollouts (`24,095` episodes), `98.8%` of traces contained retractions (`6.97`/rollout). Yet **`86.3%` left the model's forced greedy answer completely unchanged**, with a median pre-retraction top-token confidence of `0.9978`. Whenever `Qwen3-4B` actually finished before the `2,048`-token cap, it was right `97%–99%` of the time. Its main failure mode was compulsive double-checking into truncation (`39%` truncated).

![Math E1 delta distribution and blind Gemma-4 judge AUROC](results/math/figures/01_math_e1_judge_auroc.png)

*Figure 4. Math E1 (`24,095` episodes) and blind `Gemma-4-31B-it` judging (`100` distinct questions: `24 GOOD / 74 IDLE / 2 HARMFUL`). Generation-time signals clear chance cleanly; both post-hoc gold scorers fall below `0.50`.*

Why did post-hoc `Δ` collapse to `AUROC 0.422` (`κ = −0.03`)? Two failure modes stand out in [`results/math/examples.md`](results/math/examples.md):

1. **Logit noise at `P ≈ 1`:** On `math_train_01111`, the model already has the exact midpoint `(5, 2)` and mutters *"Wait, 9 − 5 is 4..."*. Gemma-4 calls it `IDLE`. Because `logit(P)` explodes near `1`, bfloat16 noise turns it into `Δ = +4.37` (`GOOD`). Pre-retraction entropy is `0.0003` — caught immediately.
2. **Strategy pivots look bad right away:** On `math_train_04860`, the model abandons brute force and switches to modular arithmetic. Gemma-4 calls it `GOOD`. Forcing an immediate answer mid-pivot lowers `P(gold)` and gives `Δ = −12.02` (`HARMFUL`). Pre-retraction entropy is `0.266` — spared cleanly.

Zero-parameter `redundant_recheck` (did the forced greedy answer change?) hit `79.0%` agreement (`κ = +0.268`, `3.4×` GOOD lift). For RL condition **`E`**, we locked **`pre_first_entropy <= 0.165`** (`AUROC 0.654`, fast 1-step KV-cache lookup, `~60%` penalty rate matching `C`) alongside its batch-matched control **`E-random`**.

### 2. Fresh OOS continuation ablation: same weak accuracy lift, 3× token tax

Before running RL, we ran a strictly question-disjoint `E2` continuation test (`300` episodes × `8` continuations, zero overlap with the `100` judge questions) and compared it directly to TriviaQA's fresh `300`.

![Fresh OOS E2 comparison: TriviaQA vs MATH](results/math/figures/02_math_e2_vs_triviaqa.png)

*Figure 5. Keeping vs. deleting a single retraction on strictly out-of-sample episodes (`300 × 8` each). Every accuracy contrast crosses zero; MATH retractions cost roughly `3×` as many tokens (`+28` vs `+9`).*

Single-retraction accuracy effects stayed noisy in both domains (`74.7%` unchanged on MATH vs `78.7%` on TriviaQA; all `Good − Bad` CIs cross zero — our offline E2 accuracy gate was not passed). The real difference sits in Panel B: **every retraction in MATH burns `+28` extra tokens on average**, pushing borderline solutions over the token cap (`−0.83%p` at `2,048`).

### 3. RL on MATH-500: every penalty beats `A`, `E` learns selectivity, and `B` wins all three budgets

We ran `250`-step LoRA-GRPO across `A` (`2` seeds), `B`, `C`, `C-random` (`2` seeds), `E` (`2` seeds), and `E-random` — all converged smoothly (`max KL < 0.16`, see [`04_math_e3_training_curves.png`](results/math/figures/04_math_e3_training_curves.png)). To test whether suppression only helps under tight truncation, we evaluated all `10` checkpoints at **`2,048` (`1×`), `4,096` (`2×`), and `8,192` (`4×`)** tokens.

![Math E3 headline results, online selectivity, budget relaxation, and penalty audit](results/math/figures/03_math_e3_headline.png)

*Figure 6. (A) `MATH-500` accuracy at `2,048` tokens (`500 × 4`, step 250). (B) High-entropy share of retractions on the same rows. (C) Budget relaxation from `2,048` to `8,192` tokens (2-seed means where available). (D) Share of retractions penalized on correct vs. wrong/truncated rollouts during training.*

| Condition | Seeds | `2,048` Acc | `2,048` Tok | `2,048` Ep | Hi-Ent % | `4,096` Acc (Tok) | `8,192` Acc (Tok) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-4B`) | — | `56.8%` | `1,419` | `7.10` | `39.1%` | `68.8%` (`2,044`) | `74.9%` (`2,616`) |
| **A** (`outcome`) | 2 | `65.8%` | `1,286` | `6.02` | `40.8%` | `80.6%` (`1,755`) | `87.4%` (`2,158`) |
| **C** (`post-hoc Δ`) | 1 | `70.9%` | `1,198` | `2.82` | `42.8%` | `83.3%` (`1,577`) | `88.4%` (`1,932`) |
| **C-random** *(ctrl)* | 2 | `71.3%` | `1,178` | `2.64` | `42.9%` | `83.3%` (`1,550`) | `88.6%` (`1,879`) |
| **E** (`online ent`) | 2 | `71.3%` | `1,183` | `3.02` | **`45.0%`** | `83.4%` (`1,553`) | `89.5%` (`1,861`) |
| **E-random** *(ctrl)* | 1 | `71.8%` | `1,190` | `2.59` | `42.4%` | `83.9%` (`1,546`) | `89.0%` (`1,890`) |
| **B** (`penalize_all`) | 1 | **`74.1%`** | **`1,133`** | **`1.43`** | `42.3%` | **`84.6%`** (`1,461`) | **`90.0%`** (`1,740`) |

*Values for 2-seed rows (`A`, `C-random`, `E`) are 2-seed averages; per-seed numbers and 95% bootstrap CIs are in the collapsible table below. Same-condition seed spread at `2,048` is `0.0%p` (`A`), `1.35%p` (`C-random`), and `1.55%p` (`E`).*

Four things happen in Figure 6:

1. **Clean three-tier dose–response at `2,048`:** `0%` penalized (`A 65.8%`) → `~60%` penalized (all six `C`, `C-random`, `E`, `E-random` runs land on the same `70.5%–72.1%` plateau, mean `71.3%`) → `100%` penalized (`B 74.1%`, `+8.25%p` over `A`, `+2.00%p` over `E s0`).
2. **`B` keeps winning even at `8,192` tokens:** Relaxing the budget `4×` drops truncation to `4.2%–6.6%`, yet `B` still reaches **`90.0%`** (`+2.20%p [+1.05, +3.40]` vs `A s0`, `+2.95%p` vs `A s1`) while saving **`386–450` tokens** and finishing with higher accuracy even *among completed rollouts* (`94.2%` vs `93.4%`).
3. **`E` genuinely learned conditional control (Panel B):** Both seeds of `E` raised high-entropy retraction share (`45.2% / 44.7%`) cleanly above `A` (`+4.66%p [+2.31, +6.94]` / `+4.17%p`), `E-random` (`+2.80%p [+0.46, +5.07]` / `+2.31%p`), and `B` (`+2.92%p`). Unlike hindsight `Δ`, an online signal is learnable.
4. **Why `E`'s selectivity did not beat `B` (Panel D):** Auditing all `250` training steps shows `E` put **`71.8%`** of its penalties on *correct* rollouts and only **`39.1%`** on *wrong or truncated* rollouts. By sparing `60.9%` of uncertain retractions, `E` left intact the high-entropy loops that cause truncation on hard Level 4–5 problems. `B` suppressed `100%` of them.

<details>
<summary><strong>Full Part 2 per-seed table, paired CIs, Level 1–5 breakdown, and training curves</strong></summary>

#### Per-Seed MATH-500 Results (`500 × 4`, step 250)

| Run | `2,048` Acc (95% CI) | `2,048` Tok | `2,048` Ep | Hi-Ent % | `4,096` Acc (Tok) | `8,192` Acc (Tok) | Last-20 KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | `56.75%` `[52.8, 60.8]` | `1,419` | `7.10` | `39.1%` | `68.80%` (`2,044`) | `74.90%` (`2,616`) | `0.000` |
| `a_outcome` (s0) | `65.80%` `[61.9, 69.6]` | `1,281` | `6.09` | `40.6%` | `81.05%` (`1,746`) | `87.80%` (`2,126`) | `0.012` |
| `a_outcome_s1` | `65.80%` `[61.7, 69.7]` | `1,291` | `5.94` | `41.0%` | `80.15%` (`1,764`) | `87.05%` (`2,190`) | `0.011` |
| `b_penalize_all` | `74.05%` `[70.5, 77.5]` | `1,133` | `1.43` | `42.3%` | `84.60%` (`1,461`) | `90.00%` (`1,740`) | `0.127` |
| `c_penalize_bad` | `70.85%` `[67.1, 74.6]` | `1,198` | `2.82` | `42.8%` | `83.25%` (`1,577`) | `88.35%` (`1,932`) | `0.064` |
| `c_random` (s0) | `72.00%` `[68.3, 75.5]` | `1,155` | `2.54` | `43.0%` | `84.25%` (`1,507`) | `89.50%` (`1,824`) | `0.080` |
| `c_random_s1` | `70.65%` `[66.7, 74.4]` | `1,201` | `2.73` | `42.7%` | `82.25%` (`1,593`) | `87.60%` (`1,934`) | `0.061` |
| `e_online_low_ent` (s0) | `72.05%` `[68.2, 75.7]` | `1,159` | `2.75` | `45.2%` | `83.25%` (`1,511`) | `89.80%` (`1,792`) | `0.073` |
| `e_online_low_ent_s1` | `70.50%` `[66.7, 74.1]` | `1,207` | `3.29` | `44.7%` | `83.60%` (`1,595`) | `89.10%` (`1,931`) | `0.051` |
| `e_random` | `71.80%` `[68.0, 75.3]` | `1,190` | `2.59` | `42.4%` | `83.85%` (`1,546`) | `89.00%` (`1,890`) | `0.069` |

#### Key Paired Contrasts (2,000× question-cluster bootstrap)

- `B − A(s0)`: `2k` **`+8.25%p [+6.40, +10.20]`** (`−148` tok) · `4k` **`+3.55%p [+2.30, +4.85]`** (`−285` tok) · `8k` **`+2.20%p [+1.05, +3.40]`** (`−386` tok)
- `B − E(s0)`: `2k` **`+2.00%p [+0.80, +3.20]`** · `4k` **`+1.35%p [+0.15, +2.60]`** · `8k` `+0.20%p [−0.80, +1.30]`
- `E(s0) − E-random`: `2k` `+0.25%p [−0.95, +1.45]` (hi-ent **`+2.80%p [+0.46, +5.07]`**) · `4k` `−0.60%p [−1.80, +0.50]` · `8k` `+0.80%p [−0.40, +2.05]`
- `C-random(s0 / s1) − C`: `2k` `+1.15%p` / `−0.20%p` · `4k` `+1.00%p` / `−1.00%p` · `8k` `+1.15%p` / `−0.75%p`
- **Level 5 (`2k → 4k → 8k`):** Base `26.3 → 41.2 → 48.9%` · `A(s0)` `37.5 → 60.6 → 75.0%` · `B` `48.9 → 66.8 → 79.8%` · `E(s0)` `46.8 → 65.7 → 80.6%`

![Math E3 training curves](results/math/figures/04_math_e3_training_curves.png)

</details>

---

## Why This Happened

Keeping raw observations separate from our interpretation:

- **What the data directly shows:** Post-hoc `Δ` failed in RL across both domains. Online entropy (`E`) is learnable and shifts retraction composition, yet global suppression (`B`) beat every selective rule on MATH-500 accuracy and token efficiency across `2,048`, `4,096`, and `8,192` tokens.
- **Our interpretation (untested):** `Qwen3-4B` arrives already reasoning-tuned and heavily over-cautious on MATH (`98.8%` of traces retract, `86.3%` without changing their answer). Within `250` LoRA steps, blanket suppression (`B`) sits in a sweet spot — stripping out compulsive re-checks without cutting deep enough to harm real error correction. On TriviaQA, the same pressure removes tentative recall without fixing missing facts.
- **Open hypothesis:** Selective control (`E`) might only overtake `B` when (1) longer or stronger RL pushes `B` past the point where it loses genuine self-correction, or (2) the task/model starts under-retracting on harder problems (e.g., AIME or a non-reasoning base model).

---

## Method

1. **Retraction detection (`sfr/retraction.py`):** Matches `20` English self-revision markers (`Wait`, `Actually`, `Hold on`, `Or maybe`, `Let me double-check`, …) inside `<think>...</think>`, grouping up to 3 sentences per episode. Training scores and applies offsets to the first `12` episodes per rollout; evaluation always reports uncapped counts alongside capped counts.
2. **Post-hoc gold log-odds shift (`sfr/cpmi.py`):** Using the frozen reference model, we force-close the trace immediately before (`<r`) and after (`≤r`) an episode with `\n</think>\n\n<answer>` and sum probabilities over prefix-free gold variants (appending `</answer>` on math so `"4"` cannot absorb `"42"`):
   $$\Delta(r) = \operatorname{logit} P_{\text{ref}}(A^*_{\text{pf}} \mid \le r) - \operatorname{logit} P_{\text{ref}}(A^*_{\text{pf}} \mid < r)$$
3. **Online observable signals (`sfr/cpmi.py`, gold-free):** Computed in the same shared KV-cache pass at `<r` and `≤r` — pre-retraction answer entropy (`pre_first_entropy`, `pre_seq_entropy`), self-certainty shift (`H(<r) − H(≤r)`), and zero-parameter `redundant_recheck` (whether the forced greedy answers match).
4. **Decoupled token-level GRPO (`sfr/advantage.py`, `scripts/train_grpo.py`):** Outcome rewards `r ∈ {1.0, 0.2, 0.0}` are group-normalized (`8` rollouts/question) into `A_out`. Scored retraction tokens receive an additive offset (`λ = 0.35`, `kl_coef = 0.04` Schulman k3, `lr = 3e-6`, LoRA `r=32, α=64`, `250` steps = `2,000` questions):
   - `A` (`outcome`): `0`
   - `B` (`penalize_all`): `−λ` on all episodes
   - `C` (`penalize_bad`): `−λ` if `Δ ≤ 0.25`
   - `E` (`online_penalize_bad`): `−λ` if `pre_first_entropy ≤ 0.165`
   - `C-random` / `E-random`: exact per-batch penalty count permuted uniformly at random

---

## Quick Start

Everything runs on a single 96 GB GPU (vLLM generation + PEFT training share the card; `disable_adapter()` supplies the frozen reference model).

```bash
source env.sh

# 1. Build leak-checked MATH split (7,498 train / 500 test, asserts 0 text overlap)
python -m sfr.math_task .cache/hf data/math

# 2. Train online Condition E (MATH, 250 steps, 2,048 token budget)
python scripts/train_grpo.py \
  --model Qwen/Qwen3-4B --train_data data/math/math_train.jsonl --task math --levels 1,2,3,4,5 \
  --condition online_penalize_bad --online_rule low_pre_first_entropy --online_thresh 0.165 \
  --out_dir runs/math/e3/e_online_low_ent --limit 2000 --batch_q 8 --n 8 \
  --max_tokens 2048 --max_model_len 4096 --lr 3e-6 --kl_coef 0.04 --lam 0.35 --seed 0

# 3. Evaluate on MATH-500 (set --max_tokens 2048 / 4096 / 8192)
python scripts/generate.py \
  --model Qwen/Qwen3-4B --lora runs/math/e3/e_online_low_ent/ckpt_step0250 \
  --data data/math/math_test500.jsonl --task math --limit 500 --n 4 --max_tokens 2048 \
  --out runs/math/eval/e_online_low_ent_test500_n4.jsonl

# 4. Reproduce all figures (Part 1 + Part 2)
python scripts/make_figures.py --results results --runs runs --fig_dir results/figures
python scripts/make_math_figures.py --root . --figs 1,2,3,4,5
```

<details>
<summary><strong>Repository layout &amp; TriviaQA reproduction commands</strong></summary>

```text
stable-flexible-revision/
├── sfr/
│   ├── data.py, prompts.py, reward.py   # TriviaQA split, Cornell Figure-9 prompt, grader
│   ├── math_task.py                     # Zero-leakage MATH split & SymPy grader
│   ├── retraction.py                    # 20-marker retraction detector + marker stripping
│   ├── cpmi.py                          # Gold log-odds shift, static CPMI, & online signals
│   └── advantage.py                     # SRaR-style offsets + batch-matched random controls
├── scripts/
│   ├── generate.py, label_episodes.py   # vLLM sampling & batched KV-cache scoring
│   ├── judge_episodes.py, judge_math_episodes.py  # Blind Gemma-4-31B-it judging
│   ├── e2_ablation.py                   # Out-of-sample continuation ablation
│   ├── train_grpo.py                    # Single-GPU LoRA GRPO (--task triviaqa|math)
│   ├── eval_math_e3.py, eval_math_budgets.py      # Cluster-bootstrap stats & training audit
│   └── make_figures.py, make_math_figures.py      # Reproduces all 10 figures
├── results/
│   ├── figures/                         # Part 1 TriviaQA figures (fig1..fig5)
│   ├── examples.md                      # TriviaQA example cards
│   └── math/
│       ├── figures/                     # Part 2 MATH + synthesis figures (01..05)
│       ├── examples.md                  # MATH judge failure & overthinking examples
│       ├── notion_package/              # Korean follow-up report + 5 PNGs
│       └── *.json                       # Phase 1 gate, 2k/4k/8k summaries, training audit
└── NOTICE  LICENSE  CITATION.cff
```

```bash
# TriviaQA E3 reproduction
# Conditions: outcome | penalize_all | penalize_bad | cpmi_offset
#             penalize_random | cpmi_shuffle | penalize_bad_nomarker
python scripts/train_grpo.py \
  --model Qwen/Qwen3-4B --train_data data/triviaqa_train.jsonl --task triviaqa \
  --condition penalize_random --out_dir runs/e3/c_random \
  --limit 2000 --batch_q 8 --n 8 --max_tokens 1024 \
  --lr 3e-6 --kl_coef 0.04 --lam 0.35 --tau 0.25 --scale 2.0 --seed 0
```

</details>

---

## Limitations

- **Scale:** One backbone (`Qwen3-4B`, already reasoning-tuned), LoRA `r=32`, `250` steps (`2,000` questions). Longer runs or non-reasoning base models could shift where `B` and `E` cross.
- **Seed coverage:** Two seeds on TriviaQA `A`/`D` and MATH `A`/`C-random`/`E`; one seed on `B`, `C`, and `E-random`. Treat `~1–1.5%p` differences on MATH (`~0.7%p` on TriviaQA) as within seed noise.
- **Judging & threshold selection:** Offline judging relies on a single LLM (`gemma-4-31B-it`, `100` items per task) with no human annotation. Condition `E`'s threshold (`0.165`) was picked on those `100` MATH judge items (E2 and MATH-500 were completely held out).
- **Detector & grader edges:** Retractions are rule-detected and capped at `12`/rollout during training. On MATH, `1` of `100` judge traces used a unicode radical (`4√2`) that our LaTeX/SymPy grader missed; we kept the grader frozen mid-experiment for consistency across all runs.
- **Unregularized RL instability:** Early TriviaQA runs at `kl_coef = 0, lr = 1e-5` collapsed after steps `90–130`. All reported runs use Schulman k3 `kl_coef = 0.04` and `lr = 3e-6`.

---

## References

Full attributions are in [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff).

- Atmakuru & Goyal (2026), *LLMs Memorize Their Own Hallucinations During Post-Training*, [arXiv:2611.26863](https://arxiv.org/abs/2611.26863) · Checkpoints [`6Anirudh/triviaQA-4B-steps`](https://huggingface.co/6Anirudh/triviaQA-4B-steps)
- Lee et al. (2026), *Efficient Process Reward Modeling via Contrastive Mutual Information (CPMI)*, [ACL 2026](https://aclanthology.org/2026.acl-long.1744/)
- *Step-wise Rubric Rewards for LLM Reasoning (SRaR)*, [arXiv:2605.17291](https://arxiv.org/abs/2605.17291)
- Lightman et al. (2023), *Let's Verify Step by Step*
