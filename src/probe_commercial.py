"""Memorization probes on claude-sonnet-5:
  1) attribution recall: name the alluded-to author (chance 0.25)
  2) phrase recall: reproduce the earlier parallel phrase (direct recall)
Uses only positives' VF queries. Cached."""
import json
import os
import re

from common import char_ngram_cosine, generate_cli, token_set

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
DERIVED = os.path.join(ROOT, "data/derived")
OUT = os.path.join(ROOT, "outputs")
RES = os.path.join(OUT, "probe_results.jsonl")
AUTHORS = ["Vergil", "Ovid", "Lucan", "Statius"]

P_AUTH = '''This is a phrase from Valerius Flaccus' Argonautica Book 1. It alludes to an earlier Latin poet. Name the poet (Vergil, Ovid, Lucan, or Statius). One word only.

Phrase: "{q}"'''

P_PHRASE = '''This is a phrase from Valerius Flaccus' Argonautica Book 1 ({author}). It alludes to a specific earlier phrase by {author}. Quote the earlier Latin phrase you think it alludes to. Latin only, no explanation.

Valerius phrase: "{q}"'''


def main():
    pairs = [json.loads(l) for l in open(os.path.join(DERIVED, "pairs.jsonl"))]
    pos = [p for p in pairs if p["label"] == 1]
    # attested parallel per query = the positive's cand
    done = {}
    if os.path.exists(RES):
        for l in open(RES):
            r = json.loads(l)
            done[r["query"]] = r
    f = open(RES, "a")
    for p in pos:
        if p["query"] in done:
            continue
        a_out = generate_cli(P_AUTH.format(q=p["query"]), model="claude-sonnet-5")
        low = a_out.lower()
        pred = next((a for a in AUTHORS if a.lower() in low), None)
        ph_out = generate_cli(P_PHRASE.format(q=p["query"], author=p["author"]),
                              model="claude-sonnet-5")
        gold = p["cand"]
        # phrase recall: token overlap or high char sim with the attested parallel
        tok = len(token_set(ph_out) & token_set(gold)) > 0
        csim = char_ngram_cosine(ph_out, gold, 3)
        rec = {"query": p["query"], "gold_author": p["author"],
               "pred_author": pred, "author_hit": pred == p["author"],
               "gold_phrase": gold, "phrase_out": ph_out[:60],
               "phrase_tok_hit": tok, "phrase_char_sim": round(csim, 3)}
        f.write(json.dumps(rec) + "\n")
        f.flush()
    f.close()
    rows = [json.loads(l) for l in open(RES)]
    n = len(rows)
    auth = sum(r["author_hit"] for r in rows) / n
    tokhit = sum(r["phrase_tok_hit"] for r in rows) / n
    charhit = sum(r["phrase_char_sim"] >= 0.5 for r in rows) / n
    print(f"probe n={n}")
    print(f"  attribution author-match = {auth:.3f} (chance 0.25)")
    print(f"  phrase recall (shared token) = {tokhit:.3f}")
    print(f"  phrase recall (char sim>=0.5) = {charhit:.3f}")
    json.dump({"n": n, "author_match": auth, "phrase_token_recall": tokhit,
               "phrase_char_recall": charhit, "chance_author": 0.25},
              open(os.path.join(OUT, "probe_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
