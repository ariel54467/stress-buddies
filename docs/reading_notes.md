# Reading notes: HLR, BKT, DKT (+ FSRS)

Phase 0's "done when" is *"you can explain HLR, BKT and DKT in your own words"*. These notes are a
cheat-sheet to check yourself against. Each section ends with where the idea lives in this repo.

---

## 1. Half-life regression (HLR): *when will I forget this?*

**Paper:** Settles & Meeder, *A Trainable Spaced Repetition Model for Language Learning*, ACL 2016 (Duolingo).

**Idea in one sentence:** every word in your head has a *half-life*: the time after which you have a
50% chance of still remembering it. Each review that goes well makes the half-life longer.

```
p = 2^(-Δ / h)        Δ = days since you last saw the word, h = half-life (days)
h = 2^(θ · x)         x = features: √(1+times right), √(1+times wrong), which word it is
```

- At Δ = 0 you remember it (p = 1); at Δ = h, p = 0.5; at Δ = 2h, p = 0.25.
- "Regression" = learn the weights θ from millions of real reviews. A positive weight on
  "times right" means each correct answer stretches the half-life; the word weights capture
  "this word is just hard".
- Loss: squared error on p, plus a small squared error on h, plus L2 regularisation.
- **Scheduling falls out for free:** review when p drops to 90%, i.e. after Δ = −h·log₂(0.9) ≈ 0.15·h.

**Weak spot (we see it in our results too):** the formula forces p → 1 for short gaps, so the model can
never say "you'll probably get this wrong even if you just saw it". That makes it over-confident
(bad log-loss), even though its MAE looks good.

**In this repo:** `src/stressbuddies/forgetting/hlr.py` (written from scratch, ~100 lines of NumPy).

---

## 2. Bayesian Knowledge Tracing (BKT): *do I actually know this?*

**Paper:** Corbett & Anderson, *Knowledge tracing: Modeling the acquisition of procedural knowledge*, 1995.

**Idea:** for each (student, skill) there is one hidden yes/no fact: *knows it* or *not yet*. You
never see it directly; you only see right/wrong answers, which are noisy because people **guess** and
**slip**. Four numbers per skill:

| | meaning |
|---|---|
| P(L₀) | already knew it before the first try |
| P(T)  | learns it during a practice opportunity |
| P(G)  | answers right without knowing (guess) |
| P(S)  | answers wrong despite knowing (slip) |

After every answer, update with Bayes' rule, then add the chance of learning:

```
right:  P(L|obs) = P(L)(1−S) / [P(L)(1−S) + (1−P(L))·G]
wrong:  P(L|obs) = P(L)·S    / [P(L)·S + (1−P(L))(1−G)]
next:   P(L) = P(L|obs) + (1 − P(L|obs))·T
```

"Mastered" traditionally means P(L) ≥ 0.95. The four numbers are fitted per skill with EM
(the Baum-Welch algorithm for hidden Markov models).

**Strengths:** tiny, explainable ("you've got a 97% chance of knowing Laplace transforms").
**Weaknesses:** skills are independent (practising algebra never helps fractions); no forgetting;
EM can find silly solutions (e.g. guess = 0.6) unless guess/slip are capped (we cap at 0.3).

**In this repo:** `src/stressbuddies/tracing/bkt.py`; served by the API's `/mastery` endpoint.

---

## 3. Deep Knowledge Tracing (DKT): *a neural net that reads your whole history*

**Paper:** Piech et al., *Deep Knowledge Tracing*, NeurIPS 2015.

**Idea:** replace BKT's hand-made model with an LSTM. At every step the input is *"skill s, right/wrong"*;
the output is a vector with, for **every** skill, the probability that your next answer on it is right.
Train it to predict the next answer (binary cross-entropy).

- It learns links between skills on its own (doing well on "equations" raises "word problems").
- The output vector is a live mastery estimate for the whole course at once.

**The famous catch:** the paper reported AUC 0.86 vs 0.67 for BKT on ASSISTments 2009. Later work
(Xiong et al., EDM 2016; Khajah et al., EDM 2016) showed part of that gap came from the dataset:
problems tagged with several skills appear several times with the *same* answer, so the model could
"predict" the copy. With that fixed, DKT is still good but the gap shrinks. Our results table shows
both settings side by side.

**In this repo:** `src/stressbuddies/tracing/dkt.py` (PyTorch, runs on your RTX 5050).

---

## 4. FSRS (skim): the modern Anki scheduler

**Write-up:** the open-spaced-repetition/fsrs4anki wiki ("The Algorithm"), by Jarrett Ye et al.

FSRS tracks three numbers per card, the "DSR" model:

- **Retrievability R**: chance you recall it now (what HLR calls p)
- **Stability S**: days until R falls to 90% (a cousin of HLR's half-life)
- **Difficulty D**: how hard the card is for *you*

Since FSRS-4.5 the forgetting curve is a power law, `R(t) = (1 + 19/81 · t/S)^(−0.5)`, so R = 90% exactly
when t = S (newer versions make the curve's shape trainable too). After each review, S grows by an
amount that depends on D, the current S, R at review time (reviewing when nearly forgotten helps
more) and your rating. About 20 weights, trained on Anki review logs.

**Why it matters for us:** FSRS is the strongest public baseline for *flashcard* scheduling, and its
"next review = when R hits 90%" rule is the same rule our scheduler uses. A good Phase 4 experiment:
fit FSRS on our own logs and compare with our forgetting model.

---

## How the pieces fit together in Stress Buddies

| Question the buddy asks | Model | Endpoint |
|---|---|---|
| "Will you still remember op-amps on Friday?" | forgetting model (HLR / LightGBM) | `/predict_recall`, `/next_reviews` |
| "Do you really *know* op-amps?" | knowledge tracing (BKT; DKT offline) | `/mastery` |
| "What should you study first for the exam?" | both + exam weights | `/weak_spots` |
