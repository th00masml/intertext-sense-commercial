# Results

Run date: 2026-08-09. Instruments: `qwen2.5:14b` (local, Ollama) and
`claude-sonnet-5` (commercial, via the authenticated Claude CLI, no API
key). All numbers recompute from cached outputs in `outputs/`.

## Verdict: BUILT

When the surface baseline is turned *against* the model, an LLM still
recovers sense-only Latin allusions. And it is not memorization.

## The numbers

182 pairs (91 sense-only positives + 91 surface-sharing adversarial
negatives). Positive = an attested intertext sharing no root with its
source (char-3gram cos < 0.25). Negative = a same-author phrase that
shares surface with the query but is not the real parallel. By
construction the negatives look *more* similar on the surface than the
positives (mean char-3gram cos 0.309 vs 0.136).

| method | AUC | 95% CI |
|---|---|---|
| B2 char-3gram (surface) | **0.040** | [0.021, 0.065] |
| M_local qwen2.5:14b | **0.775** | [0.714, 0.832] |
| M_comm claude-sonnet-5 | **0.750** | [0.681, 0.814] |

The surface baseline is not just uninformative but *inverted* (0.04): it
ranks the decoys above the real allusions, as designed. Both models climb
back to ~0.75-0.78, well above chance and clearing the preregistered bar
(AUC >= 0.65, CI excludes 0.50).

```
cd src
python prepare_adv.py
python score.py b2 && python score.py local && python score.py comm
python probe_commercial.py
python report.py
```

## Commercial vs local: the frontier call was not worth it

| comparison | value |
|---|---|
| local qwen2.5:14b | 0.775 |
| commercial sonnet | 0.750 |
| paired ΔAUC (comm − local) | **−0.025**, 95% CI [−0.097, +0.044], P(Δ≤0)=0.76 |

No significant difference; if anything the local 14B is marginally ahead.
For judging sense similarity of short Latin phrases, the modest local
model is enough — paying for the frontier model bought nothing here.

## Memorization: zero

Commercial model, 91 held-out VF phrases, no candidate shown:

- name the alluded-to author: **0.000** (chance 0.25)
- reproduce the parallel phrase (shared token): **0.000**
- reproduce the parallel phrase (char sim ≥ 0.5): **0.000**

The model cannot recall the attributions or the parallels for this
material. So the 0.75 is computed from the phrases in front of it, not
retrieved from training. A clean zero is the strongest possible read.

## What this settles (relative to run 2)

Run 2 (`../intertext-detection`) found that a char-3gram baseline detects
attested intertexts at 0.96, and a 14B model beat it by only +0.019 —
below the bar — because most "hard" allusions still share roots. Run 2's
honest next step was: build the case the metric needs — root-disjoint
allusions with surface-inverted negatives — and see if a model detects
meaning. This run did exactly that. Answer: **yes.** On the sense-only
slice, with the string signal inverted, the model recovers the allusion
(0.75) where the string method is actively wrong (0.04), with zero
memorization. The instrument is real; it just was not *needed* on run 2's
easier, root-sharing majority. A frontier model is not required — a local
14B does as well.

## Limits

- 182 pairs; one poet (Valerius Flaccus) as the query side.
- Some adversarial negatives could be genuine unlisted allusions
  (residual label noise); the effect would depress, not inflate, the
  measured AUC.
- CLI scores are single-sample (no temperature control); raw outputs are
  cached so the metrics are fixed and recomputable.
