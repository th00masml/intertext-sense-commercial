"""The same attested, root-disjoint positives under the two negative designs.

Run 1 (intertext-detection) paired each positive with a random same-author parallel that
shares no whole word with the query. Run 2 (this repo) paired it with the same-author
parallel that shares the MOST surface with the query. The positives that occur in both
pair sets (matched on query + candidate) are scored here under both designs, with the
cached scores of each run. Nothing is re-queried.

Run:  python before_after.py [--run1 ../intertext-detection] [--out ../outputs/before_after.json]
"""
import argparse
import json
import os

from common import roc_auc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_pairs(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def scores(path):
    return json.load(open(path, encoding="utf-8"))["scores"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run1", default=os.path.join(ROOT, "..", "intertext-detection"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "before_after.json"))
    a = ap.parse_args(argv)
    p1 = load_pairs(os.path.join(a.run1, "data/derived/pairs.jsonl"))
    p2 = load_pairs(os.path.join(ROOT, "data/derived/pairs.jsonl"))
    s1 = {"B2": scores(os.path.join(a.run1, "outputs/scores_B2_char3gram_cos.json")),
          "qwen": scores(os.path.join(a.run1, "outputs/scores_M1.json"))}
    s2 = {"B2": scores(os.path.join(ROOT, "outputs/scores_B2_char3gram.json")),
          "qwen": scores(os.path.join(ROOT, "outputs/scores_M_local_qwen14b.json")),
          "sonnet": scores(os.path.join(ROOT, "outputs/scores_M_comm_sonnet5.json"))}
    i1 = {p["pid"]: i for i, p in enumerate(p1)}
    i2 = {p["pid"]: i for i, p in enumerate(p2)}
    first1 = {}
    for p in p1:
        if p["label"] == 1:
            first1.setdefault((p["query"], p["cand"]), p["pid"])
    idx1, idx2, matched = [], [], []
    for p in p2:
        if p["label"] != 1 or (p["query"], p["cand"]) not in first1:
            continue
        pid1 = first1[(p["query"], p["cand"])]
        assert p1[i1[pid1 + 1]]["label"] == 0 and p2[i2[p["pid"] + 1]]["label"] == 0
        idx1 += [i1[pid1], i1[pid1 + 1]]
        idx2 += [i2[p["pid"]], i2[p["pid"] + 1]]
        matched.append({"query": p["query"], "cand": p["cand"], "author": p["author"],
                        "run1_negative": p1[i1[pid1 + 1]]["cand"],
                        "run2_negative": p2[i2[p["pid"] + 1]]["cand"]})
    lb1 = [p1[i]["label"] for i in idx1]
    lb2 = [p2[i]["label"] for i in idx2]
    out = {
        "positives_common": len(matched),
        "positives_run2": sum(p["label"] == 1 for p in p2),
        "positives_run2_not_in_run1": sum(p["label"] == 1 for p in p2) - len(matched),
        "pairs_each_side": len(idx1),
        "run1_random_same_author_negatives": {k: roc_auc(lb1, [s1[k][i] for i in idx1]) for k in s1},
        "run2_surface_decoy_negatives": {k: roc_auc(lb2, [s2[k][i] for i in idx2]) for k in s2},
        "run1_strata_of_common_positives": {s: sum(p1[idx1[2 * j]]["stratum"] == s for j in range(len(matched)))
                                            for s in ("hard", "easy")},
        "matched": matched,
    }
    print(f"positives common to both runs: {len(matched)} ({out['pairs_each_side']} pairs each side)")
    print("AUC, run 1 negatives (random same-author):", {k: round(v, 3) for k, v in out["run1_random_same_author_negatives"].items()})
    print("AUC, run 2 negatives (surface decoys):    ", {k: round(v, 3) for k, v in out["run2_surface_decoy_negatives"].items()})
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
