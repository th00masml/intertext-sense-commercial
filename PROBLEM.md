# Sense-only allusion, with the surface baseline turned against the model

## Where this comes from

Run 2 (`../intertext-detection`) found that a dumb character-3gram
baseline detects commentary-attested Latin intertexts at AUC 0.96, even
for pairs sharing no whole word, because those pairs still share sub-word
*roots*. A local 14B model beat it only by +0.019 — a KILL under the
preregistered bar. That run's honest next step: build the case the metric
actually needs — allusions that share **no root, only sense**, with
**negatives that share surface but not sense** — and see whether a
stronger model detects meaning where strings cannot. This run does that,
with a commercial frontier model (`claude-sonnet-5`) as the instrument,
driven through the authenticated CLI (no API key).

## Original problem statement (public domain)

Henry Nettleship, *Suggestions Introductory to a Study of the Aeneid*
(Clarendon Press, 1875), pp. 27-28, on the pervasiveness of poetic reuse
and the impossibility of accounting for it exhaustively (full quotation
in `../intertext-detection/PROBLEM.md`). Public domain; see
DATA-LICENSES.md.

## The bound and why a stronger instrument might remove it

Labor, as before. The specific unsolved slice: allusions that a
string-matcher cannot see — no shared word, no shared root — only a
shared sense or motif (`prima sequi` "to follow first" ~ `primus init`
"enters first"). Finding these by hand means a scholar recognizing the
echo from memory of all prior poetry. The named capability is
**semantic judgment of short Latin phrases robust to surface form** —
exactly what surface tools lack and what a strong multilingual model
might supply.

## Still open

Automatic intertext detection is unsolved; the sense-only case is the
hardest part and the least served by existing (lexical) tools. See
`../intertext-detection` and its cited benchmark (JOHD 10.5334/johd.153).

## Data

Same CC0 benchmark: Neels & Forstall, Valerius Flaccus *Argonautica* 1
intertexts (Harvard Dataverse doi:10.7910/DVN/S6RD4M). 945 attested
intertexts. See DATA-LICENSES.md.

## The adversarial design (fixed before running)

Task: given a Valerius Flaccus phrase and a candidate phrase, score how
likely Valerius alludes to it **by sense**.

Pairs (deterministic):
- **Positive** = an attested intertext whose char-3gram cosine with its
  source phrase is **< 0.25** (root-disjoint: the allusion is not visible
  on the surface). 108 exist.
- **Adversarial negative** = for the same VF query, a phrase by the
  **same author**, attested for a *different* VF line, whose char-3gram
  cosine with the query is **>= 0.20** (it shares surface with the query
  but is not the real parallel). Chosen as the highest-surface-similarity
  such phrase, `random.Random(0)` to break ties. Positives with no such
  negative are dropped (~91 remain).

The point: the negative looks **more** similar on the surface than the
positive. So the character baseline is not just uninformative, it is
**inverted** — it should score negatives above positives.

Scorers:
- **B2** char-3gram cosine (surface). Expected AUC well below 0.50.
- **M_local** = `qwen2.5:14b` sense-score (the run-2 instrument).
- **M_comm** = `claude-sonnet-5` sense-score (the commercial instrument).

Same prompt text for both models. Latin only, no English glosses, no
attestation hints.

## Primary metric, kill criterion (fixed now)

Primary metric: **ROC-AUC with positive = the true sense-allusion**,
chance = 0.50, 95% CI by bootstrap (1000 resamples, seed 0).

**Kill criterion (fixed now):** the commercial instrument must reach
**AUC >= 0.65 with a 95% CI that excludes 0.50**. Below that, even a
frontier model cannot recover sense-only Latin allusion against an
adversarial surface, and the verdict is KILLED-AT-4. Secondary question
(not part of the kill test): does the commercial model beat the local
14B model on this set — i.e., is the commercial call worth it?

No threshold moves after seeing numbers.

## Memorization probe (critical for a frontier model)

Frontier models have read far more, including commentaries, so recall is
a real risk here. Two probes on `claude-sonnet-5`, both before trusting
M_comm:
1. **Attribution recall:** given only a VF phrase, name the alluded-to
   author. Chance 0.25 over four authors.
2. **Phrase recall (stronger):** given only a VF phrase, produce the
   earlier parallel phrase. Count exact/near matches to the attested
   parallel. Any substantial hit rate means the model can recall the
   answer key, and M_comm must be read as possibly recall-driven.

Interpretation fixed now: if phrase-recall is non-trivial (> 0.15), flag
contamination prominently; the AUC still measures discrimination but may
be inflated by recall, and that caveat goes in the headline.
