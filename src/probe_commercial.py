"""Memorization probes on claude-sonnet-5:
  1) attribution recall: name the alluded-to author (chance 0.25)
  2) phrase recall: reproduce the earlier parallel phrase (direct recall)
Uses only positives' VF queries. Cached. `python probe_commercial.py --rescore`
re-derives the summary from the cached replies without calling the model.

The 2026-08-09 run produced 91 empty replies (outputs/probe_results_2026-08-09_empty.jsonl):
the CLI never received the prompt (see common.generate_cli_meta). A reply counts as
answered only if it is non-empty; a run with no answered item has no rates."""
import datetime
import json
import os
import sys

from common import char_ngram_cosine, generate_cli_meta, token_set

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
DERIVED = os.path.join(ROOT, "data/derived")
OUT = os.path.join(ROOT, "outputs")
RES = os.path.join(OUT, "probe_results.jsonl")
MODEL = "claude-sonnet-5"
TIMEOUT = 300
# The CLI runs the model as an agent; without this it spends a minute explaining that it
# has no web search before answering, and some calls exceed the timeout. The two
# questions below are unchanged from the 2026-08-09 design.
SYSTEM = "Answer from memory only. Do not use any tools. Reply with the answer and nothing else."
AUTHORS = ["Vergil", "Ovid", "Lucan", "Statius"]
ALIASES = {"Vergil": ("vergil", "virgil"), "Ovid": ("ovid",), "Lucan": ("lucan",),
           "Statius": ("statius",)}

P_AUTH = '''This is a phrase from Valerius Flaccus' Argonautica Book 1. It alludes to an earlier Latin poet. Name the poet (Vergil, Ovid, Lucan, or Statius). One word only.

Phrase: "{q}"'''

P_PHRASE = '''This is a phrase from Valerius Flaccus' Argonautica Book 1 ({author}). It alludes to a specific earlier phrase by {author}. Quote the earlier Latin phrase you think it alludes to. Latin only, no explanation.

Valerius phrase: "{q}"'''


def parse_author(raw):
    low = (raw or "").lower()
    for author in AUTHORS:
        if any(a in low for a in ALIASES[author]):
            return author
    return None


def derive(rec):
    """Fields computed from the raw replies; recomputed on every summary."""
    rec["pred_author"] = parse_author(rec["author_out"])
    rec["author_hit"] = rec["pred_author"] == rec["gold_author"]
    gold = rec["gold_phrase"]
    rec["phrase_tok_hit"] = len(token_set(rec["phrase_out"]) & token_set(gold)) > 0
    rec["phrase_char_sim"] = round(char_ngram_cosine(rec["phrase_out"], gold, 3), 3)
    rec["answered"] = bool(rec["author_out"].strip()) and bool(rec["phrase_out"].strip())
    return rec


def summarize():
    rows = [derive(json.loads(l)) for l in open(RES)] if os.path.exists(RES) else []
    with open(RES, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    answered = sum(r["answered"] for r in rows)
    out = {"n": n, "n_answered": answered, "chance_author": 0.25,
           "model": sorted({r.get("model") for r in rows if r.get("model")}),
           "run_date": sorted({r.get("run_date") for r in rows if r.get("run_date")}),
           "status": "ok" if n and answered == n else ("partial" if answered else "not_run")}
    if answered:
        out["author_match"] = sum(r["author_hit"] for r in rows) / n
        out["phrase_token_recall"] = sum(r["phrase_tok_hit"] for r in rows) / n
        out["phrase_char_recall"] = sum(r["phrase_char_sim"] >= 0.5 for r in rows) / n
    else:
        out["author_match"] = out["phrase_token_recall"] = out["phrase_char_recall"] = None
    print(f"probe n={n} answered={answered} status={out['status']}")
    if answered:
        print(f"  attribution author-match = {out['author_match']:.3f} (chance 0.25)")
        print(f"  phrase recall (shared token) = {out['phrase_token_recall']:.3f}")
        print(f"  phrase recall (char sim>=0.5) = {out['phrase_char_recall']:.3f}")
    json.dump(out, open(os.path.join(OUT, "probe_summary.json"), "w"), indent=2)
    return out


def main():
    pairs = [json.loads(l) for l in open(os.path.join(DERIVED, "pairs.jsonl"))]
    pos = [p for p in pairs if p["label"] == 1]
    done = {}
    if os.path.exists(RES):
        for l in open(RES):
            r = json.loads(l)
            done[r["query"]] = r
    today = datetime.date.today().isoformat()
    f = open(RES, "a")
    for i, p in enumerate(pos):
        if p["query"] in done:
            continue
        a_out, a_model, a_err = generate_cli_meta(P_AUTH.format(q=p["query"]), system=SYSTEM,
                                                  model=MODEL, timeout=TIMEOUT)
        ph_out, ph_model, ph_err = generate_cli_meta(
            P_PHRASE.format(q=p["query"], author=p["author"]), system=SYSTEM,
            model=MODEL, timeout=TIMEOUT)
        rec = derive({"query": p["query"], "gold_author": p["author"],
                      "gold_phrase": p["cand"], "author_out": a_out, "phrase_out": ph_out,
                      "model": a_model or ph_model, "run_date": today,
                      "system_prompt": SYSTEM,
                      "error": "; ".join(e for e in (a_err, ph_err) if e)})
        done[p["query"]] = rec
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"  [{len(done)}/{len({p['query'] for p in pos})}] {p['query']!r} -> "
              f"{rec['pred_author']} / {ph_out[:30]!r}", flush=True)
    f.close()
    summarize()


if __name__ == "__main__":
    summarize() if "--rescore" in sys.argv[1:] else main()
