# stable-flexible-revision

**Can a verifier-free step score separate *good* from *bad* self-retractions in outcome-reward RL — and does penalizing bad retractions improve reasoning?**

> **Short answer (negative result, diagnosed with matched controls):** In our TriviaQA `Qwen3-4B` LoRA-GRPO setup, a verifier-free **gold log-odds shift** scorer (an exact-complement variant of CPMI) produces a weak offline signal, **but no retraction-shaping condition outperformed the outcome-only baseline `A` (2-seed mean `56.36%`)**, and good-retraction share stayed nearly invariant (`39.6%–41.6%`) across all 9 RL runs. Four matched diagnostic controls (`C-random`, `D-shuffle`, `C-nomarker`, and 2-seed `A`/`D`) show that (i) random/shuffled offsets matched or beat the labeled conditions (`C-random 53.97% > C 51.30%`; `D-shuffle 56.00%` vs `D 55.34%`, no gain from signed `Δ` labels detected), (ii) across three conditions with nearly identical total offset (`~−40`/rollout), accuracy diverged sharply (`54.0%`, `51.3%`, `45.0%`), showing that *where* penalties fall matters more than magnitude alone, and (iii) final 20-step KL from the frozen base co-occurred closely with test accuracy (`r = −0.94`).

Toy research codebase for Konkuk University Dream Semester (2026-2), re-implementing ideas from **Atmakuru & Goyal (2026)** (TriviaQA GRPO setup, public checkpoints, Eq. 1 memorization probe), **Lee et al. (ACL 2026, CPMI)** (verifier-free step contribution), and **SRaR (arXiv:2605.17291)** (decoupled token-level advantage offset).

---

## Summary of Observed Findings

1. **Outcome-only `A` beats every retraction-shaping condition, and matched random controls equal or beat labeled shaping (`E3` + Diagnostics).**
   - On held-out TriviaQA (`1,000` test questions × `4` rollouts, fixed endpoint `step 250`), outcome-only `A` reaches `56.70%` (`seed 0`) / `56.03%` (`seed 1`, mean `56.36%`), closely reproducing Cornell's public `step 212` checkpoint (`56.5%`).
   - All three labeled shaping conditions fall below `A`: `D` (`cpmi_offset`, signed `±0.35·clip(Δ/2)`) averages `55.34%` (`−1.33%p` on `s0`, `−0.75%p` on `s1`), `B` (`penalize_all`) scores `53.65%` (`−3.01%p`), and `C` (`penalize_bad`, `−0.35` on `Δ ≤ 0.25`) drops to `51.30%` (`−5.37%p`).
   - **Matched controls:**
     - `D-shuffle` (`56.00%`, `−0.73%p [−1.86, +0.28]` vs `A(s0)`) — identical offset multiset with shuffled `Δ` — differs from `D(s0)` by `+0.60%p [−0.45, +1.68]` (non-significant). **No accuracy gain from signed `Δ` label information was detected**; `D`'s smaller drop relative to `B`/`C` is consistent with its much weaker net offset (`−5.0` vs `−41.6` / `−65.8`) and lower KL (`0.65–0.77`).
     - `C-random` (`53.97%`) significantly outperforms `C` (`51.30%`, paired diff `+2.68%p [+1.50, +3.76]`) at identical per-batch penalty count (`−42`/rollout). Rollout-level confounding was minimal (`C` penalized `56.0%` of spans in correct rollouts vs `65.6%` in incorrect rollouts; `C-random` `62.0%` vs `63.3%`), meaning `C` did worse despite penalizing correct rollouts *less* often.
     - `C-nomarker` (`45.00%`, `−6.29%p [−7.67, −4.99]` vs `C`) — skipping leading markers (`"Wait, "`, `"No, "`, `"But wait, maybe it's "`) and penalizing only body tokens — collapsed on its single seed (`KL = 1.99`, format OK `83.4%`, uncapped retractions `10.48`/rollout, `2.20`/100 tok). Because marker-only sentences were completely exempted from penalty (allowing free-marker exploitation) and the run collapsed, `C-nomarker` does not cleanly adjudicate the surface-marker spillover hypothesis by itself; the cleaner evidence that marker spillover alone does not explain the failure is that **good-retraction share stayed near `~40%` across all 9 RL runs** and **`C-random` outperformed `C`**.
   - **Note on seed variance:** Question-level bootstrap 95% CIs do not include training-seed variance (`A` differs by `0.70%p` between `seed 0` and `seed 1`). Consequently, `~1%p` single-seed differences (`D vs A`, `D-shuffle vs D`) lie within seed-to-seed noise, whereas larger drops (`B −3.0%p`, `C-random −2.7%p`, `C −5.4%p`, `C-nomarker −11.7%p`) clearly exceed it.

2. **Static-negative CPMI inverted on open-ended QA; the gold log-odds shift fix improved judge alignment but remained below our 70% G2 target (`E1`).**
   - Vanilla static-negative CPMI (`gold − mean(static negs)`) gave `43.0%` binary agreement (`κ = −0.14`, `AUROC = 0.387`) against blind `Gemma-4-31B-it` (`n = 100`) because hallucinating an off-pool entity depresses pooled negatives more than gold (see [`results/examples.md`](results/examples.md#4-why-static-negative-cpmi-inverts-on-open-ended-qa)).
   - Replacing sampled negatives with the exact complement `1 − P(A*)` gives a **gold log-odds shift** (`Δ = logit P_ref(A*_pf | ≤r) − logit P_ref(A*_pf | <r)`). Against `Gemma-4-31B-it` (`n = 100` each), binary agreement rose to `56.0%` (`κ = +0.12`) at `τ = 0.25` and `67.0%` (`κ = +0.34`) at `τ = 1.0` (conditional Good-vs-Harmful directional agreement `91.5%` on the `47/100` non-idle episodes; in-sample `AUROC` on the static-CPMI 100-item tuning set rose `0.387 → 0.726`).
   - **Gate G2 status:** Both `56%` (`τ = 0.25`) and `67%` (`τ = 1.0`) fell below our planned `70%` binary agreement gate. Because the fallback greedy-answer-transition rule showed no change on `94%` of episodes, we proceeded below threshold; the 30-case blind human sheet ([`results/human_check_30_blind.md`](results/human_check_30_blind.md)) has not yet been annotated.

3. **Fully out-of-sample `E2` continuation ablation did not reproduce an accuracy effect (`0.00%p`, `p = 0.53`, `78.7%` unchanged).**
   - Removing an episode and continuing `8×` from the same `Qwen3-4B` model (same-model self-consistency check) on **`300` completely fresh out-of-sample episodes** (`seed = 101`, zero overlap with either formula selection or `τ` selection) yields `Good − Bad = 0.00%p [−2.99, +3.27]`, `p = 0.532`, with `78.7%` (`236/300`) having `Δacc = 0` and `Spearman ρ = 0.013`. Combining these `300` episodes with the `298` episodes sampled after formula lock (which were inspected during `τ` selection, excluding the `300` formula-tuning episodes; `n = 598`) gives `+0.79%p [−1.32, +2.84]`, `p = 0.214` (`80.1%` unchanged).
   - Because the fresh-300 confidence interval `[−3.0, +3.3]%p` is wide enough to include the earlier mixed-sample estimate (`+1.98%p`), the accurate conclusion is that **the E2 accuracy separation was not reproduced out-of-sample and is indistinguishable from zero** (plan E2 criterion not met). *Interpretation:* On factual-recall QA (TriviaQA), retractions rarely create missing knowledge and behave largely as a symptom of uncertainty rather than a strong causal lever on final accuracy.

4. **Cornell's public checkpoints (`E1b`) show late compulsive retraction loops after accuracy plateaus (`1.96×` uncapped density).**
   - On `500` test questions × `4`, accuracy rises from `53.6%` (`base`) to `56.5%` (`step 212`) and plateaus at `56.6%` (`step 424`), while response length drops `517 → 406 → 318` tokens.
   - Without the 12-episode scoring cap (which `26.0%` of base and `35.6%` of `step 424` rollouts exceeded), uncapped retractions follow a U-shape: `9.65` (`1.86`/100 tok) → `6.29` (`1.55`/100 tok at `step 212`) → **`11.62` (`3.65`/100 tok at `step 424`, `1.96×` base)**. Our 2,000-question `A` run is shorter than Cornell `step 212`, so we do not attribute the absence of inflation in `A` to KL regularization.

5. **Hallucination memorization (`295` 4-option MCQ probes): not detected at this scale and statistical power.**
   - Across `A–D` (`step 250`), `P_post(hallu) − P_base(hallu)` stayed within `[−1.47, +1.40]%p` (`27–40` probes/bucket, no positive control).

---

## Method

- **Retraction episodes (`sfr/retraction.py`):** Rule-based detector matching self-revision markers (`Wait`, `Actually`, `No,`, `Hold on`, `Or maybe`, `Let me think again`, `Let me double-check`, etc.) inside `<think>...</think>`, grouping up to 3 sentences until the next marker (capped at 12 scored episodes/rollout during scoring and training; uncapped counts reported alongside capped counts for both E1b and E3).
- **Gold log-odds shift (`sfr/cpmi.py`, exact-complement variant of CPMI):** Motivated by Lee et al. (2026) when replacing explicit negative sampling with the exact complement `1 − P(A*)`. Using frozen `Qwen3-4B`, we force-close the trace immediately before (`<r`) and after (`≤r`) each episode with `</think>\n\n<answer>` and sum probabilities over a prefix-free set of canonical gold aliases (prioritizing TriviaQA's primary `value` forms):
  $$\Delta(r) = \operatorname{logit} P_{\text{ref}}(A^*_{\text{pf}} \mid \le r) - \operatorname{logit} P_{\text{ref}}(A^*_{\text{pf}} \mid < r)$$
  At `τ = 0.25`: **Good** (`Δ > 0.25`), **Idle** (`|Δ| ≤ 0.25`), **Harmful** (`Δ < −0.25`), **Bad** (`Δ ≤ 0.25`).
- **Decoupled token-level advantage (`sfr/advantage.py`, following SRaR):** Given Cornell outcome rewards `r ∈ {1.0, 0.2, 0.0}` and group-normalized `A_out = (r − μ) / (σ + ε)`, each scored retraction span receives a token-level offset (`λ = 0.35`, `τ = 0.25`, `s = 2.0`, Schulman k3 `kl_coef = 0.04`):
  - **Primary conditions:** `outcome` (`0`), `penalize_all` (`−λ`), `penalize_bad` (`−λ` if `Δ ≤ τ`), `cpmi_offset` (`λ · clip(Δ/s, −1, 1)`).
  - **Diagnostic controls:** `penalize_random` (within-batch random permutation of the `Δ ≤ τ` mask, exact matched penalty count), `cpmi_shuffle` (within-batch random permutation of `Δ` values, exact matched offset multiset), `penalize_bad_nomarker` (`penalize_bad` applied only after stripping leading retraction marker chains).

---

## Detailed Results

### E1: Retraction Anatomy & Cross-Family Judge Validation

![E1 Overview](results/figures/fig1_e1_overview.png)

*Note on Panel B:* Accuracy by bad-retraction count (`0 bad → 91.6%`, `3+ → 28.0%`) is purely **descriptive**, not validation evidence — because `Δ` sums roughly telescope to the total log-odds shift over the trace and harder questions produce longer traces with more retractions.

| Scorer / Threshold | Gemma-4 Blind Judge Binary Agr. (`κ`) | 3-Way Agr. | Conditional Good vs. Harmful Agr. (subset `n`) | Judge `GOOD` Rate (G / I / H) | G2 Gate (`≥70%` bin) |
|---|---:|---:|---:|---|---|
| Static-negative CPMI (`τ = 0.05`, n=100) | `43.0%` (`−0.14`) | `29.0%` | `41.3%` (`19/46`) | `28% / 36% / 48%` (inverted) | Failed |
| Gold log-odds shift (`τ = 0.25`, n=100) | `56.0%` (`+0.12`) | `40.0%` | `73.7%` (`28/38`) | `38% / 36% / 16%` | Below target |
| Gold log-odds shift (`τ = 1.00`, n=100) | `67.0%` (`+0.34`) | `55.0%` | `91.5%` (`43/47`) | `58% / 40% / 8%` | Below target |

### E2: Out-of-Sample Continuation Ablation (`τ = 0.25`, `k = 8` continuations each)

![E2 Fresh OOS Ablation](results/figures/fig2_e2_ablation.png)

**Primary result — Fully out-of-sample fresh 300 episodes (`results/e2_fresh300_summary.json`, `seed = 101`, zero overlap with formula or `τ` selection):**

| Category (`τ = 0.25`) | Episodes (`n_q`) | `Δ Acc` (`after − before`, 95% CI) | `Δ Length` (tokens, 95% CI) | `Δacc = 0` Rate |
|---|---:|---:|---:|---:|
| Good (`Δ > +0.25`) | `150` (`137`) | `+0.92%p` `[−1.32, +3.32]` | `+8.5` `[−7.3, +24.5]` | — |
| Idle\* (`\|Δ\| ≤ 0.25`) | `50` (`49`) | `+3.00%p` `[+0.51, +5.75]` | — | — |
| Harmful (`Δ < −0.25`) | `100` (`97`) | `−0.12%p` `[−2.68, +2.35]` | — | — |
| All Bad (`Δ ≤ +0.25`) | `150` (`139`) | `+0.92%p` `[−1.10, +2.68]` | `+9.9` `[−4.8, +24.5]` | — |
| **Good − Bad (fresh `n=300`)** | `300` | **`0.00%p`** `[−2.99, +3.27]`, **`p = 0.532`** | `−1.5` | **`78.7%`** (`236/300`) |

**Secondary — Formula-selection-excluded combined (`results/e2_oos598_summary.json`, `n = 598`, combining fresh 300 with 298 episodes used during `τ` selection):**
`Good +0.67%p [−0.76, +2.19]`, `Idle* +1.90%p [+0.41, +3.71]`, `Harmful −1.03%p [−2.94, +0.66]`, `All Bad −0.13%p [−1.54, +1.20]` → `Good − Bad = +0.79%p [−1.32, +2.84], p = 0.214` (`80.1%` unchanged; Bad `Δ Length = +12.1 tok [+0.3, +23.2]`).
*\*Multiple-comparison note: Across 5 unadjusted subgroup/contrast tests (Good, Idle, Harmful, All Bad, Good−Bad), the positive Idle shift (`+3.00%p` fresh / `+1.90%p` combined) runs opposite to the "idle retractions are bad" hypothesis and can arise by chance under multiple testing.*
*(Archived mixed run `results/e2_summary.json`, which included 300 episodes inspected during formula selection: `+1.98%p, p = 0.0175`.)*

### E1b: Cornell Public Checkpoints (`500` test questions × `4` rollouts, `τ = 0.25`)

![E1b Cornell Checkpoints](results/figures/fig3_e1b_cornell.png)

| Checkpoint | Test Acc (95% CI) | Format OK | Tokens | **Uncapped Ep** (`>12` %) | **Uncapped Density** (ep/100 tok) | Capped Ep (First 12: Good / Bad) |
|---|---:|---:|---:|---:|---:|---|
| `Qwen3-4B` Base (step 0) | `53.6%` `[49.5, 57.6]` | `83.8%` | `517.4` | `9.65` (`26.0%`) | `1.86` | `6.32` (`2.35` / `3.97`) |
| Cornell `step212` | `56.5%` `[52.3, 60.5]` | `96.0%` | `405.5` | `6.29` (`13.2%`) | `1.55` | `5.40` (`2.04` / `3.36`) |
| Cornell `step424` | `56.6%` `[52.2, 60.5]` | `98.4%` | `317.9` | **`11.62`** (`35.6%`) | **`3.65` (`1.96×`)** | `8.61` (`3.28` / `5.33`) |

### E3: Primary Toy GRPO (`A–D`) and Matched Diagnostic Controls (fixed endpoint `step 250`, `1,000` test questions × `4`)

![E3 Primary Conditions](results/figures/fig4_e3_results.png)

![E3 Diagnostic Controls](results/figures/fig5_e3_diagnostics.png)

| Condition | Seed | Test Acc (95% CI\*) | Paired `Δ` vs `A(s0)` | Fmt OK | Tokens | Capped Ep (G / B) | **Uncapped Ep (dens/100 tok)** | Good Share | Last-20 KL | Step 1–60 Offset |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `Base` (`Qwen3-4B`) | — | `53.52%` `[50.6, 56.6]` | `−3.21%p` `[−4.44, −2.11]` | `83.8%` | `511.4` | `6.24` (`2.34`/`3.91`) | `9.20` (`1.80`, `24.7%` >12) | `37.4%` | `0.00` | `0.0` |
| **A: Outcome only** | 0 | **`56.70%`** `[53.8, 59.7]` | `—` | `96.1%` | `405.1` | `4.22` (`1.67`/`2.55`) | `4.56` (`1.12`) | `39.6%` | `0.47` | `0.0` |
| **A: Outcome only** | 1 | **`56.03%`** `[53.2, 59.0]` | `−0.70%p` `[−1.65, +0.28]` | `95.9%` | `401.5` | `4.31` (`1.73`/`2.57`) | `4.72` (`1.18`) | `40.3%` | `0.45` | `0.0` |
| **D-shuffle** *(ctrl)* | 0 | **`56.00%`** `[53.2, 58.9]` | `−0.73%p` `[−1.86, +0.28]` | `97.4%` | `394.2` | `4.03` (`1.63`/`2.40`) | `4.26` (`1.08`) | `40.4%` | `0.57` | `−3.0` |
| **D: Signed Δ offset** | 0 | `55.38%` `[52.5, 58.3]` | `−1.33%p` `[−2.48, −0.25]` | `96.3%` | `392.2` | `4.49` (`1.87`/`2.62`) | `4.63` (`1.18`) | `41.6%` | `0.77` | `−5.0` |
| **D: Signed Δ offset** | 1 | `55.30%` `[52.4, 58.4]` | `−1.45%p` `[−2.51, −0.38]` | `96.0%` | `409.1` | `4.16` (`1.72`/`2.45`) | `4.33` (`1.06`) | `41.2%` | `0.65` | `−5.4` |
| **C-random** *(ctrl)* | 0 | `53.97%` `[51.1, 56.9]` | `−2.68%p` `[−3.94, −1.45]` | `97.9%` | `317.8` | `2.17` (`0.86`/`1.31`) | `2.17` (`0.68`) | `39.7%` | `1.27` | `−42.0` |
| **B: Penalize all** | 0 | `53.65%` `[50.8, 56.5]` | `−3.01%p` `[−4.26, −1.81]` | `98.4%` | `344.9` | `1.34` (`0.54`/`0.80`) | `1.34` (`0.39`) | `40.1%` | `1.04` | `−65.8` |
| **C: Penalize bad** | 0 | `51.30%` `[48.5, 54.1]` | `−5.37%p` `[−6.70, −4.11]` | `92.8%` | `341.7` | `2.65` (`1.07`/`1.58`) | `2.66` (`0.78`) | `40.4%` | `1.13` | `−41.6` |
| **C-nomarker** *(ctrl)* | 0 | `45.00%` `[42.4, 47.8]` | `−11.66%p` `[−13.29, −10.16]` | `83.4%` | `476.6` | `8.00` (`3.20`/`4.80`) | **`10.48` (`2.20`, `33.7%` >12)** | `40.0%` | `1.99` | `−39.3` |

*\*CIs reflect question-level cluster bootstrap only and do not include training-seed variance (`A s0 vs s1` = `0.70%p`). Uncapped counts are stored in `results/e3_uncapped_summary.json`.*

**Key paired diagnostic contrasts (`results/e3_diagnostics_summary.json`):**
- `C-random − C`: **`+2.68%p`** `[+1.50, +3.76]` (random masking beats `Δ ≤ 0.25` targeting despite penalizing correct rollouts slightly *more*: `62.0%` vs `56.0%`)
- `C-nomarker − C`: **`−6.29%p`** `[−7.67, −4.99]`, capped episodes `+5.35`/rollout (uncapped `10.48`, `2.20`/100 tok — single-seed collapse with free-marker inflation)
- `D-shuffle − D(s0)`: **`+0.60%p`** `[−0.45, +1.68]` (non-significant; no accuracy benefit from signed `Δ` labels detected)
- `D(s1) − A(s1)`: **`−0.75%p`** `[−1.81, +0.28]` (2-seed averages: `A 56.36%` vs `D 55.34%`)

*Training-curve note:* `step 200` snapshots for `A–D` are archived in `results/e3_eval_step200_summary.json` (`A 56.05%`, `B 54.15%`, `C 53.92%`, `D 55.17%`); `step 250` is the fixed evaluation endpoint.

**Cornell 4-Option MCQ Memorization Probe (`295` probes, `step 250`, `P_post(hallu) − P_base(hallu)`):**

| Condition | Own Bad Retractions (`n`) | Own Good Retractions (`n`) | Unseen Control (`n=32`) |
|---|---:|---:|---:|
| A (`outcome`) | `−0.89%p` `[−1.80, −0.13]` (`40`) | `−0.17%p` `[−0.80, +0.35]` (`27`) | `−0.11%p` `[−1.21, +0.93]` |
| B (`penalize_all`) | `−1.47%p` `[−4.32, +0.76]` (`31`) | `+1.40%p` `[−0.73, +3.43]` (`35`) | `+0.15%p` `[−1.33, +2.02]` |
| C (`penalize_bad`) | `+0.55%p` `[−0.92, +2.34]` (`37`) | `+0.65%p` `[−0.43, +2.10]` (`30`) | `+0.07%p` `[−1.60, +2.05]` |
| D (`cpmi_offset`) | `+0.26%p` `[−1.67, +2.89]` (`33`) | `−0.37%p` `[−1.39, +0.47]` (`30`) | `+0.04%p` `[−0.88, +1.02]` |

---

## Discussion (Interpretations Distinguished From Data)

Combining E1/E2 and the four diagnostic controls suggests the following interpretations (all inferences beyond the raw numbers above):
1. **Weak, hindsight-only signal and within-trace targeting:** At the training threshold (`τ = 0.25`), the scorer only agrees with `Gemma-4` `56%` of the time, E2 separation was not reproduced out-of-sample (`78.7%` unchanged), and whether a retraction raises `P(gold)` depends on the unobserved ground-truth answer. In `C` vs `C-random`, `C` actually penalized correct rollouts *less* often (`56.0%` vs `62.0%`), yet lost `−2.68%p` more accuracy — consistent with the hypothesis that targeting `Δ ≤ 0.25` penalizes exploratory/uncertain reasoning spans within traces.
2. **Where penalties land matters more than total magnitude alone; KL drift co-occurs with accuracy drop:** Across the 9 RL runs, final 20-step KL co-occurs tightly with test accuracy (`r = −0.94`), but both are joint outcomes of training rather than a proven causal chain. Total early offset correlates more weakly (`r = +0.57`), and three conditions with nearly identical total offset (`~−40`/rollout) diverge sharply (`C-random 54.0%`, `C 51.3%`, `C-nomarker 45.0%`). Meanwhile, `D-shuffle` (`56.00%`) matches `D` (`55.34%`), so no accuracy benefit from signed `Δ` labels was detected beyond `D`'s smaller net offset (`−5`/rollout).
3. **Why surface-marker spillover is not needed as the primary explanation:** Although `C-nomarker` collapsed (`45.00%`, `KL = 1.99`, single seed) and cannot cleanly test spillover because marker-only sentences were penalty-exempt, the invariance of good-retraction share (`~40%`) across all 9 runs and `C-random > C` already indicate that the policy could not separate good from bad retractions regardless of marker tokens.
4. **Task structure (untested speculation):** On factual-recall QA (TriviaQA), self-retraction rarely synthesizes missing parametric knowledge and may mainly reflect epistemic uncertainty. Whether verifier-free retraction shaping behaves differently on multi-step mathematical or deductive reasoning remains untested here.

---

## Repository Structure

```text
stable-flexible-revision/
├── sfr/                       # Core library
│   ├── data.py                # TriviaQA split (3,609 train / 1,000 test)
│   ├── prompts.py             # Cornell Figure-9 prompt template
│   ├── reward.py              # Answer extraction & outcome reward (1.0 / 0.2 / 0.0)
│   ├── retraction.py          # Rule-based retraction detector + marker-chain stripping
│   ├── cpmi.py                # Gold log-odds shift (exact_complement) & static_cpmi scorer
│   └── advantage.py           # SRaR-style decoupled offsets + matched random/shuffle controls
├── scripts/                   # End-to-end reproducible CLI scripts
│   ├── generate.py            # vLLM rollout generation (supports --lora)
│   ├── sample_negatives.py    # Static negative pool sampling (static_cpmi ablation)
│   ├── label_episodes.py      # Batched KV-cache episode scoring (cap=12)
│   ├── judge_episodes.py      # Cross-family Gemma-4 blind judge & 30-case human sheet
│   ├── e1_stats.py            # E1 anatomy summary & example dumps
│   ├── e1b_stats.py           # Paired cluster-bootstrap comparison across runs
│   ├── e2_ablation.py         # Before/after continuation sampling (supports --exclude)
│   ├── e2_stats.py            # Question-cluster bootstrap for E2
│   ├── train_grpo.py          # Single-GPU LoRA GRPO (vLLM + PEFT + Schulman k3 KL)
│   ├── memorization_probe.py  # Cornell Eq. 1 4-option MCQ builder & evaluator
│   └── make_figures.py        # Reproduces all 5 figures in results/figures/
├── results/                   # Committed JSON summaries, 5 figures, and example cards
│   ├── figures/               # fig1_e1_overview.png .. fig5_e3_diagnostics.png
│   ├── examples.md            # Verbatim example cards (incl. static inversion & C-nomarker)
│   ├── human_check_30_blind.md# Blind 30-case human annotation sheet (pending annotation)
│   └── *.json                 # Exact summaries (E1, E2 fresh/combined, E1b/E3 uncapped, diag)
├── NOTICE  LICENSE  CITATION.cff
```

---

## Reproduction

```bash
source env.sh
# Exact TriviaQA split (3,609 train / 1,000 test, seed 0) is tracked in data/
# To regenerate from raw parquet: python -m sfr.data data/raw/triviaqa_rc_nocontext_train.parquet data

# E1 generation & scoring
python scripts/generate.py --model Qwen/Qwen3-4B --data data/triviaqa_train.jsonl \
  --limit 1000 --n 8 --out runs/e1/qwen3-4b_train1000_n8.jsonl
python scripts/label_episodes.py --model Qwen/Qwen3-4B --rollouts runs/e1/qwen3-4b_train1000_n8.jsonl \
  --mode exact_complement --out runs/e1/ec_labeled_shard0.jsonl

# Fresh out-of-sample E2 (excluding all prior formula/tau-tuning episodes)
python scripts/e2_ablation.py --model Qwen/Qwen3-4B --rollouts runs/e1/qwen3-4b_train1000_n8.jsonl \
  --labeled runs/e1/ec_labeled_shard*.jsonl --tau 0.25 --per_kind 150 --k 8 --seed 101 \
  --exclude runs/e2/ablation_300_k8.jsonl runs/e2/ec_ablation_300_k8.jsonl \
  --out runs/e2/ec_ablation_fresh300_s101.jsonl

# E3 & diagnostic controls
# Conditions: outcome | penalize_all | penalize_bad | cpmi_offset | penalize_random | cpmi_shuffle | penalize_bad_nomarker
python scripts/train_grpo.py \
  --model Qwen/Qwen3-4B --train_data data/triviaqa_train.jsonl \
  --condition penalize_random --out_dir runs/e3/c_random \
  --limit 2000 --batch_q 8 --n 8 --temperature 0.7 --max_tokens 1024 \
  --lr 3e-6 --lora_r 32 --lora_alpha 64 --kl_coef 0.04 \
  --lam 0.35 --tau 0.25 --scale 2.0 --score_mode exact_complement --seed 0

# Reproduce all 5 figures
python scripts/make_figures.py --results results --runs runs --fig_dir results/figures --tau 0.25
```

---

## Limitations

- **Unregularized RL instability (`KL = 0, lr = 1e-5`):** Initial E3 runs without KL collapsed across all 4 conditions after steps 90–130 (`grad_norm` spiking `0.09 → 1.40`, `C` collapsing to 16-token `<think> Okay</think>`). All reported results use Schulman k3 `kl_coef = 0.04` and `lr = 3e-6`.
- **Scoring cap (`12` episodes/rollout):** Both episode scoring and RL offset assignment capped scored episodes at the first 12 per rollout; episodes 13+ received no offset during training. Uncapped retraction counts are reported separately for E1b and E3.
- **Toy scale & seed variance:** LoRA (`r = 32, α = 64`), `2,000` training questions (`250` steps), single model family (`Qwen3-4B`), single open-ended factual QA dataset (`TriviaQA`), 2 seeds on `A` and `D` and 1 seed on `B`, `C`, and the three diagnostic controls.
- **Memorization probe power & human audit:** Memorization probes have `27–40` items/bucket without a positive control; the 30-case blind human check ([`results/human_check_30_blind.md`](results/human_check_30_blind.md)) has not yet been annotated.

---

## References & Attribution

See [`NOTICE`](NOTICE) for full attributions:
- Atmakuru & Goyal (2026), *LLMs Memorize Their Own Hallucinations During Post-Training*, [arXiv:2611.26863](https://arxiv.org/abs/2611.26863) & checkpoints [`6Anirudh/triviaQA-4B-steps`](https://huggingface.co/6Anirudh/triviaQA-4B-steps).
- Lee et al. (2026), *Efficient Process Reward Modeling via Contrastive Mutual Information (CPMI)*, [ACL 2026](https://aclanthology.org/2026.acl-long.1744/).
- *Step-wise Rubric Rewards for LLM Reasoning (SRaR)*, [arXiv:2605.17291](https://arxiv.org/abs/2605.17291) (Apache-2.0 decoupled advantage design).
- Lightman et al. (2023), *Let's Verify Step by Step*.
