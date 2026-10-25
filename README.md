# intertext-sense-commercial

Run 2 (`../intertext-detection`) killed the LLM instrument: a dumb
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
~0.75–0.78 AUC. Zero memorization (the model cannot name the source or
reproduce the parallel for these phrases). The commercial model is **not**
better than the local 14B here.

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
python probe_commercial.py
python report.py
```

Model outputs cached under `outputs/`.
