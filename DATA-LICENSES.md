# Data licenses

## 1. Source article (public domain)

Henry Nettleship, *Suggestions Introductory to a Study of the Aeneid*
(Oxford: Clarendon Press, 1875). Public domain (pub. 1875; author d.
1893). https://archive.org/details/suggestionsintr01nettgoog

## 2. Benchmark dataset (CC0)

Neels & Forstall, "A Database of Intertexts in Valerius Flaccus'
*Argonautica* 1." Harvard Dataverse, doi:10.7910/DVN/S6RD4M, **CC0 1.0**.
Underlying Latin texts are ancient / public domain; only short phrases
are used.

## 3. Models

- `qwen2.5:14b` via Ollama (local).
- `claude-sonnet-5` via the authenticated Claude CLI (`claude -p`), OAuth
  session, **no API key**. Used as a scoring instrument; raw outputs
  cached under `outputs/`. Note: the CLI does not expose temperature, so
  scores are single-sample and not bit-reproducible; raw outputs are
  saved so the metrics recompute without re-querying.
