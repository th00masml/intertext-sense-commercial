# intertext-sense-commercial

Run 2 ([`intertext-detection`](https://github.com/th00masml/intertext-detection)) killed the LLM instrument: a dumb
character-3gram baseline detected attested Latin intertexts at AUC 0.96,
and the model beat it by only +0.019. The reason was that "word-disjoint"
allusions still share sub-word roots. Run 2's honest next step: build the
case the metric actually needs — allusions with **no shared root, only
sense**, and negatives that **share surface but not sense** — and see if a
model detects meaning where strings cannot. This repo does that, with a
commercial frontier model (`claude-sonnet-5`) via the authenticated CLI
(no API key), and a local `qwen2.5:14b` for comparison.

## Outcome: BUILT

With the surface baseline inverted (it scores the decoys above the real
allusions, AUC 0.04), both models recover the sense-only allusion at
~0.75–0.78 AUC. The commercial model is **not** better than the local 14B
here. The "zero memorization" this README used to claim had no run behind
it: the 2026-08-09 probe produced 91 empty replies (the CLI never received
the prompt). The 2026-10-27 rerun gives phrase recall 0.160 (12 of 75
replies share a word with the attested parallel, 2 reproduce it), above
the 0.15 line PROBLEM.md set for flagging contamination, so the 0.75
carries that flag; the attribution probe's 0.547 is a Vergil prior
(always-Vergil scores 0.560). See RESULTS.md, "Memorization".

- Problem, source (Nettleship 1875, PD), preregistration: `PROBLEM.md`
- Licenses (source PD; benchmark CC0): `DATA-LICENSES.md`
- Numbers and verdict: `RESULTS.md`

## Run it

```
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
# data: vf_intertext_dataset_2_0.tab (CC0) from Harvard Dataverse
#   doi:10.7910/DVN/S6RD4M into data/raw/
ollama pull qwen2.5:14b   # local instrument
# commercial instrument uses the authenticated `claude` CLI (claude -p)

cd src
python prepare_adv.py
python score.py b2 && python score.py local && python score.py comm
python probe_commercial.py        # memorization probe (--rescore: re-derive from cached replies)
python before_after.py            # the same positives under run 1's and this run's negatives
python report.py
python -m pytest ../tests         # every number in RESULTS.md, recomputed from outputs/
```

Model outputs cached under `outputs/`. `before_after.py` reads run 1's cached
outputs from `../intertext-detection`; the result is committed as
`outputs/before_after.json`.

## Before/after against run 1

Same 84 attested, root-disjoint positives, same local model; only the
negatives change ([`intertext-detection`](https://github.com/th00masml/intertext-detection)
RESULTS.md has the same table):

| negatives | B2 char-3gram | qwen2.5:14b | claude-sonnet-5 |
|---|---|---|---|
| run 1: random same-author, no shared word | 0.840 | 0.937 | not run |
| run 2: surface decoy, highest char-3gram cosine (this repo) | 0.041 | 0.758 | 0.744 |

Run 1's numbers were known before this run was designed, and the kill bar
here (AUC >= 0.65) was chosen with them in hand.
