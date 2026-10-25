"""Score the adversarial pairs with three methods:
  B2      char-3gram cosine (surface; expected inverted, AUC<0.5)
  local   qwen2.5:14b sense-score (Ollama)
  comm    claude-sonnet-5 sense-score (authenticated CLI)
Model calls cached / resume-safe. Usage: python score.py [b2|local|comm]
"""
import json
import os
import sys
import time

from common import (bootstrap_auc_ci, char_ngram_cosine, generate,
                    generate_cli, parse_score, roc_auc)

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
DERIVED = os.path.join(ROOT, "data/derived")
OUT = os.path.join(ROOT, "outputs")

SYSTEM = "You are a Latin philologist judging poetic allusion. Reply with only a single number between 0.00 and 1.00, nothing else."
USER = '''A short phrase from Valerius Flaccus' Argonautica, and a candidate phrase from an earlier Latin poet. Score 0.00 to 1.00 how likely Valerius is alluding to this candidate by shared MEANING or poetic motif. Judge the sense, not mere shared letters, roots, or endings.

Valerius Flaccus: "{query}"
Candidate ({author}): "{cand}"

Number only.'''


def score_pairs(method):
    pairs = [json.loads(l) for l in open(os.path.join(DERIVED, "pairs.jsonl"))]
    if method == "b2":
        scores = [char_ngram_cosine(p["query"], p["cand"], 3) for p in pairs]
        save_metrics("B2_char3gram", pairs, scores)
        return
    raw_path = os.path.join(OUT, f"raw_{method}.jsonl")
    done = {}
    if os.path.exists(raw_path):
        for l in open(raw_path):
            r = json.loads(l)
            done[r["pid"]] = r
    f = open(raw_path, "a")
    t0 = time.time()
    todo = [p for p in pairs if p["pid"] not in done]
    print(f"{method}: {len(pairs)} pairs, {len(done)} cached, {len(todo)} to do")
    for i, p in enumerate(todo):
        prompt = USER.format(query=p["query"], author=p["author"], cand=p["cand"])
        if method == "local":
            out = generate(SYSTEM + "\n\n" + prompt, num_predict=8)
        else:  # comm
            out = generate_cli(prompt, system=SYSTEM, model="claude-sonnet-5")
        f.write(json.dumps({"pid": p["pid"], "raw": out[:24],
                            "score": parse_score(out)}) + "\n")
        f.flush()
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(todo)}] {time.time()-t0:.0f}s", flush=True)
    f.close()
    sc = {r["pid"]: r["score"] for r in (json.loads(l) for l in open(raw_path))}
    unparsed = sum(1 for p in pairs if sc.get(p["pid"]) is None)
    scores = [sc[p["pid"]] if sc.get(p["pid"]) is not None else 0.5 for p in pairs]
    name = {"local": "M_local_qwen14b", "comm": "M_comm_sonnet5"}[method]
    save_metrics(name, pairs, scores, unparsed)


def save_metrics(name, pairs, scores, unparsed=0):
    labels = [p["label"] for p in pairs]
    auc = roc_auc(labels, scores)
    lo, hi = bootstrap_auc_ci(labels, scores)
    res = {"method": name, "n": len(pairs), "auc": auc, "ci95": [lo, hi],
           "unparsed": unparsed, "pid": [p["pid"] for p in pairs],
           "labels": labels, "scores": scores}
    json.dump(res, open(os.path.join(OUT, f"scores_{name}.json"), "w"))
    print(f"{name}: AUC={auc:.4f} [{lo:.4f},{hi:.4f}] n={len(pairs)} unparsed={unparsed}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    score_pairs(sys.argv[1] if len(sys.argv) > 1 else "b2")
