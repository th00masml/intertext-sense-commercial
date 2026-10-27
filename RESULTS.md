# Results

Run date: 2026-08-09. Instruments: `qwen2.5:14b` (local, Ollama) and
`claude-sonnet-5` (commercial, via the authenticated Claude CLI, no API
key). All numbers recompute from cached outputs in `outputs/`.

## Verdict: BUILT, with the contamination flag PROBLEM.md prescribes

When the surface baseline is turned *against* the model, an LLM still
recovers sense-only Latin allusions. The memorization probe, run on
2026-10-27 after the 2026-08-09 run turned out to be empty, puts phrase
recall at 0.160, above the 0.15 line PROBLEM.md fixed for flagging
contamination: the AUC measures discrimination but may be inflated by
recall. The 0.160 is 12 of 75 replies sharing any word with the attested
parallel, of which 2 reproduce it; details under "Memorization".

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

## Memorization: the 2026-08-09 run was empty; the 2026-10-27 rerun flags recall

The probe file from 2026-08-09 (`outputs/probe_results_2026-08-09_empty.jsonl`)
holds 91 records whose two replies are all empty strings and whose
`pred_author` is null. That probe did not run: `common.generate_cli` passed
the prompt as a positional argument after `--allowedTools ""`, which is a
variadic option, and with no other option in between the CLI read the
prompt as a tool name, received no input, and returned nothing. The
scoring calls put `--append-system-prompt` in between and were unaffected
(182 of 182 replies parsed). The three zeros this section used to report
(author-match 0.000, phrase recall 0.000 and 0.000) were 0 hits out of 0
answers, and "zero memorization" is withdrawn.

Rerun on 2026-10-27 through the fixed call (`generate_cli_meta`, prompt on
stdin, `claude-sonnet-5` as the CLI resolves it, 75 distinct VF query
phrases of the 91 positives, every reply non-empty; `outputs/probe_results.jsonl`,
`outputs/probe_summary.json`). One change from the 2026-08-09 design: a
system line "Answer from memory only. Do not use any tools. Reply with the
answer and nothing else." was added, because without it the CLI spends a
minute per call explaining that it has no web search, and some calls
exceeded the timeout. The two questions are unchanged.

| probe | result | reading |
|---|---|---|
| name the alluded-to author (no candidate shown) | 41/75 = 0.547 (chance 0.25) | not recall: the model answered "Vergil" on 72 of 75 phrases; always answering Vergil scores 42/75 = 0.560. 0 of 33 non-Vergil attributions hit. |
| reproduce the parallel phrase, any shared word | 12/75 = 0.160 | above the 0.15 flag line in PROBLEM.md. Most hits share one common word with the query or the parallel (`longa`, `mihi`, `da`, `imis`, `fixum`) rather than the parallel itself. |
| reproduce the parallel phrase, char-3gram cosine >= 0.5 | 2/75 = 0.027 | `tum genitor` -> "tum pater Aeneas" (attested: `tum pater`); `nimbi domos` -> "nimborum in patriam domos" (attested: `nimborum in`). These two are recall. |

PROBLEM.md fixed the interpretation in advance: phrase recall above 0.15
flags contamination, and the caveat goes in the headline. It is there. The
honest reading is narrower than the flag: the attribution number is a
Vergil prior, and the recall that is actually visible is 2 phrases in 75,
both Vergil. The AUC of 0.750 may be inflated by recall on a handful of
items; it is not explained by it, since the 2 recalled phrases are 2 of 84
scored positives. Whether the model recalls the parallel *when shown it*
(the scoring setting) is a different question this probe does not reach.

## Before/after: the same positives under both negative designs

84 of the 91 positives here also occur in run 1's pair set
(`src/before_after.py`, `outputs/before_after.json`; run 1's cached scores
are read from `../intertext-detection`). The other 7 were dropped there
for lack of a same-author, no-shared-word negative. Scored with each run's
cached outputs:

| negatives | B2 char-3gram | qwen2.5:14b | claude-sonnet-5 |
|---|---|---|---|
| run 1: random same-author, no shared word | 0.840 | 0.937 | not run |
| run 2: surface decoy, highest char-3gram cosine (this repo) | 0.041 | 0.758 | 0.744 |

Same 84 allusions, same local model. Replacing the random negative with a
surface decoy moves the string baseline from 0.84 to 0.04 and the 14B
model from 0.94 to 0.76. The 0.76 is what survives when the surface
signal is turned against the model; the rest of run 1's 0.94 was the
negatives.

The order of events, since PROBLEM.md says the design was "fixed before
running": run 1's numbers, including its post hoc root-disjoint split
(0.93 vs 0.72 on 42 positives), were known before this run was designed,
and the kill bar here (AUC >= 0.65, CI excluding 0.50) was chosen with
them in hand. It was fixed before this run's model calls, not before any
number on these positives existed.

## What this settles (relative to run 2)

Run 2 ([`intertext-detection`](https://github.com/th00masml/intertext-detection)) found that a char-3gram baseline detects
attested intertexts at 0.96, and a 14B model beat it by only +0.019 —
below the bar — because most "hard" allusions still share roots. Run 2's
honest next step was: build the case the metric needs — root-disjoint
allusions with surface-inverted negatives — and see if a model detects
meaning. This run did exactly that. Answer: **yes.** On the sense-only
slice, with the string signal inverted, the model recovers the allusion
(0.75) where the string method is actively wrong (0.04). The probe flags
recall (phrase recall 0.160, 2 of 75 verbatim), so the 0.75 carries the
contamination caveat PROBLEM.md prescribes. The instrument is real; it just was not *needed* on run 2's
easier, root-sharing majority. A frontier model is not required — a local
14B does as well.

## Limits

- 182 pairs; one poet (Valerius Flaccus) as the query side.
- Some adversarial negatives could be genuine unlisted allusions
  (residual label noise); the effect would depress, not inflate, the
  measured AUC.
- CLI scores are single-sample (no temperature control); raw outputs are
  cached so the metrics are fixed and recomputable.
- `claude-sonnet-5` is the alias the CLI resolves; the dated snapshot is
  not exposed, so the 2026-08-09 scores and the 2026-10-27 probe may have
  hit different snapshots.

## Corrections (2026-10-27)

- "Memorization: zero" (author-match 0.000, phrase recall 0.000 / 0.000)
  withdrawn: the 2026-08-09 probe file holds 91 empty replies, the CLI
  never received the prompt. Rerun: 0.547 (a Vergil prior; always-Vergil
  scores 0.560), 0.160, 0.027; contamination flag raised per PROBLEM.md.
- The headline no longer says "it is not memorization".
- Added the before/after against run 1 and the note that the kill bar was
  chosen after run 1's numbers were known.
- `tests/test_results.py` recomputes every number here from the cached
  outputs; `before_after.py` needs `../intertext-detection` checked out.
