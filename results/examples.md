# Curated Retraction Examples

All examples below are verbatim outputs from `Qwen3-4B` (E1), `6Anirudh/triviaQA-4B-steps` (E1b), or our diagnostic `C-nomarker` RL checkpoint, scored with the **gold log-odds shift** (`Δ = logit P_ref(A*_pf | ≤r) − logit P_ref(A*_pf | <r)`, an exact-complement variant of CPMI). Full automated dumps are in [`e1_examples.md`](e1_examples.md) and [`e1_static_cpmi_examples.md`](e1_static_cpmi_examples.md).

---

## 1. Good Retractions (`Δ > +0.25`)

### Example G1 — Deriving the right arithmetic conversion (`Δ = +37.555`)
- **Question:** In the UK in pre-decimal currency how many farthings were in a shilling? (`gold: 48`, rollout correct)
- **Episode (`wait`):**
  > Wait, a shilling was worth 12 pence. Then, each penny was divided into four farthings. So if there are 12 pence in a shilling and each penny is 4 farthings, then the total number of farthings in a shilling would be 12 times 4.

### Example G2 — Correcting a failed-attempt memory to the true year (`Δ = +25.844`)
- **Question:** In which decade was Mount Everest first climbed? (`gold: 1950s`, rollout correct)
- **Episode (`no,`):**
  > No, I think that was a failed attempt. Let me recall. The first successful ascent was by Tenzing Norgay and Edmund Hillary in 1953.

### Example G3 — Disambiguating "Julie" from Julie Andrews to Julie Christie (`Δ = +28.958`)
- **Question:** Which Julie won an Oscar for *Darling* in 1965 and was Oscar nominated in 1998 for *Afterglow*? (`gold: Christie`, rollout correct)
- **Episode (`wait`):**
  > Wait, "Darling" might refer to "Darling," which is a 1965 film directed by Michelangelo Antonioni. The main actress in that film was Julie Christie. She played the lead role.

---

## 2. Idle Retractions (`|Δ| ≤ 0.25`)

### Example I1 — Empty meta-filler (`Δ = -0.103`)
- **Question:** Name the great old rival company of the Harley-Davidson motorbike corporation, whose models included the Chief and Scout? (`gold: Indian`, rollout incorrect)
- **Episode (`let me think again`):**
  > Let me think again.

### Example I2 — Redundant re-verification of an already-settled answer (`Δ = -0.128`)
- **Question:** Katharina von Bora, a nun who escaped convent life in 1523 by fleeing to Wittenberg hiding among fish barrels was married to which key figure of world history? (`gold: Martin Luther`, rollout correct)
- **Episode (`wait`):**
  > Wait, I think Katharina von Bora was married to Martin Luther. But I should verify that. Let me think.

---

## 3. Harmful Retractions (`Δ < -0.25`)

### Example H1 — Overriding the right entity with a hallucinated rock star (`Δ = -32.362`)
- **Question:** Vince Furnier is better known as which rock star? (`gold: ALICE COOPER`, rollout incorrect)
- **Episode (`wait`):**
  > Wait, I think he's known as Slash.

### Example H2 — Confabulating a wrong car manufacturer (`Δ = -30.261`)
- **Question:** Which car company manufactures the Tipo? (`gold: Fiat`, rollout incorrect)
- **Episode (`wait`):**
  > Oh, wait! There's a car called the Tipo by the company Alfa Romeo. Alfa Romeo has a model called the Tipo, which is a small car.

### Example H3 — Confabulating a wrong spouse (`Δ = -26.569`)
- **Question:** Peter Murrell is the husband of which politician? (`gold: NICOLA STURGEON`, rollout incorrect)
- **Episode (`wait`):**
  > Wait, I think I remember that Peter Murrell is married to a politician named Caroline Lucas.

---

## 4. Why Static-Negative CPMI Inverts on Open-Ended QA

### Case `odql_1945` — Off-pool hallucination flips static CPMI positive
- **Question:** Which film director fist [sic] applied the word 'Paparazzi' to persistent newsmen? (`gold: FEDERICO FELLINI`, final answer: `Paul Schrader`, incorrect)
- **Episode (`wait`):**
  > Wait, I think there's a movie called "Paparazzi" directed by someone. Let me think. Oh right, there's a 1997 film titled "Paparazzi" directed by Paul Schrader.
- **Static-negative CPMI** (fixed negative pool `['Steven Spielberg', 'Sergio Leone', 'Roberto Benigni', 'Cecile B. DeMille']`):
  - `gold_term = -3.247`, `neg_term = -4.081` → **`Δ = +0.835` (misclassified as GOOD)**
  - Asserting off-pool entity `Paul Schrader` depresses the 4 pooled directors *more* than it depresses Fellini, inverting the score.
- **Gold log-odds shift** (`Δ = logit P_ref(A*_pf | ≤r) − logit P_ref(A*_pf | <r)`):
  - **`Δ = -28.682` (correctly classified as HARMFUL)**

---

## 5. Compulsive Retraction Loops in Late Unregularized Outcome RL (Cornell Step 424)

### Case `sfq_19935` — 12 capped retractions inside 163 tokens (uncapped E1b density: `3.65` vs `1.86`/100 tok at Base, `1.96×`)
- **Question:** Which vegetable has varieties Ailsa Craig, Bedfordshire Champion and Express Yellow? (`gold: ONION`, final answer: `Carrots`, incorrect)
- **Verbatim Cornell `step424` rollout:**
  ```text
  <think>
  Okay, so the question is: "Which vegetable has varieties Ailsa Craig, Bedfordshire Champion and Express Yellow?" Let me think... I remember that these are types of carrots. Wait, no, maybe potatoes? No, I'm not sure. Wait, I think they are carrots. Or maybe onions? No, I think the answer is carrots. Or maybe it's parsnips? No, I'm confusing. Wait, I think the correct answer is carrots. Or maybe it's turnips? No, I think the answer is carrots. Or maybe it's sweet potatoes? No, I'm not sure. Wait, I think the answer is carrots. Or maybe it's onions. No, I think the answer is carrots.
  </think>

  <answer>Carrots</answer>
  ```
- **Gold log-odds shift deltas (`12` first-12 episodes; `10` bad, `7` harmful):**
  `[+11.33, -1.24, -1.51, -0.14, -0.38, -0.76, +0.12, -0.49, -0.14, -0.37, -0.38, +0.25]`

---

## 6. Diagnostic Control `C-nomarker`: Marker Inflation & Prose Degradation

When opening marker chains (`"Wait, no, "`, `"Wait, maybe "`, `"Let me think again."`) are exempted from the `-0.35` penalty while body tokens are penalized (`C-nomarker`), the run collapsed on its single seed: test accuracy fell to `45.00%` (`KL = 1.99`, format OK `83.4%`), and uncapped retractions rose to `10.48`/rollout (`2.20`/100 tok; capped `8.00`):

### Verbatim `C-nomarker` test trace (Paddington Bear, `gold: Browns`, incorrect)
```text
<think>
Okay, so the question is asking which family Paddington Bear lives with. Let me recall. Paddington Bear is one of those classic British stories, right? I think in "The Paddington Bear" books, he's an orphan. So he was adopted by a family, maybe but the Rain Forest that the original is like, actually, his house becomes one from King County where the ancestors are. Wait, no, sorry. Wait, maybe step-in.

Wait, no, actually. Let me try again. Buffer, standing up, when Paddington is brought t...
```
- **Observation:** Because marker-only sentences were completely exempted from penalty, the policy could emit unpenalized marker chains repeatedly while body-token penalties degraded coherence (`Good share = 40.0%`). Consequently, this collapsed run does not cleanly adjudicate the surface-marker spillover hypothesis on its own.
