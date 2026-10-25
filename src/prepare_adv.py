"""Build the adversarial pair set: sense-only positives + surface-sharing
(but wrong) same-author negatives. Deterministic."""
import csv
import json
import os
import random

from common import char_ngram_cosine, token_set

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
TSV = os.path.join(ROOT, "data/raw/vf_intertext_dataset_2_0.tab")
DERIVED = os.path.join(ROOT, "data/derived")
POS_MAX_COS = 0.25   # positive: root-disjoint (low surface overlap)
NEG_MIN_COS = 0.20   # negative: shares surface with the query


def q(s):
    return (s or "").strip().strip('"').strip()


def main():
    os.makedirs(DERIVED, exist_ok=True)
    rows = list(csv.DictReader(open(TSV, encoding="utf-8"), delimiter="\t"))
    recs = []
    for r in rows:
        qp, rp = q(r["Query Phrase"]), q(r["Result Phrase"])
        if qp and rp and token_set(qp) and token_set(rp):
            recs.append({"vf": (q(r["VF: Line Start"]), q(r["VF: Line End"])),
                         "q": qp, "r": rp, "author": q(r["Intertext: Author"]),
                         "work": q(r["Intertext: Work"]),
                         "c": char_ngram_cosine(qp, rp, 3)})
    pool = {}
    for x in recs:
        pool.setdefault(x["author"], []).append(x)

    rng = random.Random(0)
    pairs = []
    pid = 0
    for x in sorted([r for r in recs if r["c"] < POS_MAX_COS],
                    key=lambda r: (r["vf"], r["q"], r["r"])):
        cands = [c for c in pool[x["author"]]
                 if c["vf"] != x["vf"] and c["r"] != x["r"]
                 and char_ngram_cosine(x["q"], c["r"], 3) >= NEG_MIN_COS]
        if not cands:
            continue
        # highest surface similarity to the query = hardest adversarial neg
        best = max(char_ngram_cosine(x["q"], c["r"], 3) for c in cands)
        top = sorted([c for c in cands
                      if char_ngram_cosine(x["q"], c["r"], 3) == best],
                     key=lambda c: (c["r"], c["vf"]))
        neg = top[0]
        pairs.append({"pid": pid, "query": x["q"], "cand": x["r"],
                      "author": x["author"], "work": x["work"], "label": 1,
                      "surf_cos": round(x["c"], 4)}); pid += 1
        pairs.append({"pid": pid, "query": x["q"], "cand": neg["r"],
                      "author": x["author"], "work": neg["work"], "label": 0,
                      "surf_cos": round(char_ngram_cosine(x["q"], neg["r"], 3), 4)}); pid += 1

    with open(os.path.join(DERIVED, "pairs.jsonl"), "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    pos = sum(1 for p in pairs if p["label"] == 1)
    print(f"pairs: {len(pairs)}  positives: {pos}  negatives: {len(pairs)-pos}")
    import statistics
    ps = [p["surf_cos"] for p in pairs if p["label"] == 1]
    ns = [p["surf_cos"] for p in pairs if p["label"] == 0]
    print(f"mean surface cos  positive={statistics.mean(ps):.3f}  negative={statistics.mean(ns):.3f}")
    print("(negatives share MORE surface than positives => char baseline is inverted)")


if __name__ == "__main__":
    main()
