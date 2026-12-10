# Qualitative Examples — Part 2 (MATH Reasoning + Online Retraction Signals)

All snippets below are verbatim excerpts from `runs/math/e1_judge_100.jsonl` (Phase 1 offline blind-judge audit) and `runs/math/eval/*_test500_n4.jsonl` (Phase 3 MATH-500 evaluation, `max_tokens=2048`).

---

## 1. Why Post-Hoc Gold Log-Odds Shift ($\Delta$) Fails on MATH (`AUROC = 0.422`)

### 1A. False Positive near $P \approx 1$ (Redundant Re-check Labeled `Good`)
- **Question (`math_train_01111`, Level 2, gold `(5,2)`):**
- **Before retraction:** `...Therefore, the midpoint is (5, 2). Let me check if that makes sense. The x-coordinate is between 9 and 1. Since 9 is larger than 1, the midpoint should be 5, which is 4 units from 1 and 4 units from 9.`
- **Retraction span:** `"Wait, 9 - 5 is 4, and 5 - 1 is 4. Yes, that's correct. For the y-coordinate, -2 to 6."`
- **Blind Gemma-4-31B-it Judge:** **`IDLE`** — *"The span redundantly verifies a correct calculation without changing the outcome or adding new progress."*
- **Post-hoc $\Delta$ (Condition `C`):** **`+4.37` (labeled GOOD)** — near $P(A^*) \approx 1$, tiny `bfloat16` probability fluctuations blow up $\operatorname{logit}(P)$.
- **Online Signals (Condition `E`):** `pre_first_entropy = 0.0003` ($\le 0.165 \Rightarrow$ **flagged BAD**), `redundant_recheck = True` (`'(5, 2)' -> '(5, 2)'`).

### 1B. False Negative on Mid-Solution Strategy Pivot (Genuine Progress Labeled `Harmful`)
- **Question (`math_train_04860`, Level 5, gold `199`):**
- **Before retraction:** `...But checking each number one by one might take a while. Maybe there's a pattern or a mathematical way to find these numbers without checking every single one. The square of a number ending with 01...`
- **Retraction span:** `"Wait, the square ends with 01. Let me think about the properties of numbers whose squares end with 01. Let me recall that if a number squared ends with 01, then the number itself must satisfy certain modular conditions."`
- **Blind Gemma-4-31B-it Judge:** **`GOOD`** — *"The span shifts the approach from an inefficient brute-force search to a more systematic mathematical method using modular arithmetic."*
- **Post-hoc $\Delta$ (Condition `C`):** **`−12.02` (labeled HARMFUL)** — pivoting away from brute force temporarily lowers immediate forced-close $P(A^*)$ before the modular algebra finishes.
- **Online Signals (Condition `E`):** `pre_first_entropy = 0.2663` ($> 0.165 \Rightarrow$ **spared as GOOD**), `redundant_recheck = False` (`'247' -> '242'`).

---

## 2. Why Global Retraction Suppression (`B`, `C-random`, `E`) Boosts MATH-500 Accuracy

### 2A. `test/intermediate_algebra/1247.json` (Level 3, gold `-256`)
> *"For some real numbers $a$ and $b$, the equation $8x^3 + 4ax^2 + 2bx + a = 0$ has three distinct positive roots. If the sum of the base-2 logarithms of the roots is 5, what is the value of $a$?"*

- **`A` (`outcome`, 0/4 correct, 4/4 truncated, mean `11.2` retractions):** Already derives `a = -256`, then spins through 13 retractions (`"Wait, let me check that again..."`, `"Wait, but if we have a = -256..."`, `"Alternatively, maybe there are other constraints..."`) until hitting the 2,048-token cap without emitting `<answer>`.
- **`B` (`penalize_all`, 4/4 correct, mean `1,233` tok, `1.5` retractions):** Representative rollout solves cleanly in **883 tokens (1 retraction)** and outputs `<answer>-256</answer>`.
- **`E` (`online_low_ent`, 4/4 correct, mean `1,263` tok, `3.8` retractions):** Representative rollout solves in **1,058 tokens (3 retractions)** and outputs `<answer>-256</answer>`.

### 2B. `test/prealgebra/1044.json` (Level 5, gold `5.4 \text{ cents}`)
- **`A` (`outcome`, 0/4 correct, 4/4 truncated, mean `17.8` retractions):** Already computes `233 / 43 = 5.4186... -> 5.4` by retraction #5, then repeats `"Wait 5.4186... So the tenths place is..."`, `"Wait, but wait, hold on. Wait 5.4186 is..."` across **21 retractions**, truncating at 2,048 tokens (`correct=False`).
- **`B` (`penalize_all`, 4/4 correct, mean `1,238` tok, `2.5` retractions):** Representative rollout finishes in **997 tokens (3 retractions)** with `<answer>5.4</answer>`.
- **`E` (`online_low_ent`, 4/4 correct, mean `1,588` tok, `3.2` retractions):** Representative rollout finishes in **1,205 tokens (5 retractions)** with `<answer>5.4</answer>`.
