"""Every number RESULTS.md quotes, recomputed from data/derived and outputs/."""
import json
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from common import char_ngram_cosine, roc_auc  # noqa: E402


def pairs():
    return [json.loads(l) for l in open(os.path.join(ROOT, "data/derived/pairs.jsonl"))]


def scores(name):
    return json.load(open(os.path.join(ROOT, "outputs", f"scores_{name}.json")))


def test_pair_set_shape():
    ps = pairs()
    assert len(ps) == 182 and sum(p["label"] for p in ps) == 91
    pos = [p["surf_cos"] for p in ps if p["label"] == 1]
    neg = [p["surf_cos"] for p in ps if p["label"] == 0]
    # surf_cos is stored rounded to 4 dp (one positive rounds up to 0.2500); the cut
    # in prepare_adv.py is applied to the unrounded cosine.
    assert all(char_ngram_cosine(p["query"], p["cand"], 3) < 0.25 for p in ps if p["label"] == 1)
    assert all(char_ngram_cosine(p["query"], p["cand"], 3) >= 0.20 for p in ps if p["label"] == 0)
    assert round(sum(pos) / len(pos), 3) == 0.136 and round(sum(neg) / len(neg), 3) == 0.309


def test_surface_baseline_recomputes_and_is_inverted():
    ps = pairs()
    b2 = [char_ngram_cosine(p["query"], p["cand"], 3) for p in ps]
    assert b2 == pytest.approx(scores("B2_char3gram")["scores"])
    assert round(roc_auc([p["label"] for p in ps], b2), 3) == 0.040


def test_model_aucs_and_verdict():
    ps = pairs()
    lb = [p["label"] for p in ps]
    loc, com = scores("M_local_qwen14b"), scores("M_comm_sonnet5")
    assert loc["unparsed"] == 0 and com["unparsed"] == 0
    assert round(roc_auc(lb, loc["scores"]), 3) == 0.775
    assert round(roc_auc(lb, com["scores"]), 3) == 0.750
    raw = [json.loads(l) for l in open(os.path.join(ROOT, "outputs/raw_comm.jsonl"))]
    assert [r["score"] for r in sorted(raw, key=lambda r: r["pid"])] == pytest.approx(com["scores"])
    assert com["ci95"][0] > 0.5 and com["auc"] >= 0.65
    summary = json.load(open(os.path.join(ROOT, "outputs/summary.json")))
    assert summary["verdict"] == "BUILT"


def test_before_after_matches_results_md():
    d = json.load(open(os.path.join(ROOT, "outputs/before_after.json")))
    assert d["positives_common"] == 84 and d["positives_run2"] == 91
    r1, r2 = d["run1_random_same_author_negatives"], d["run2_surface_decoy_negatives"]
    assert (round(r1["B2"], 3), round(r1["qwen"], 3)) == (0.840, 0.937)
    assert (round(r2["B2"], 3), round(r2["qwen"], 3), round(r2["sonnet"], 3)) == (0.041, 0.758, 0.744)


def test_before_after_reproduces_when_run1_is_checked_out_alongside():
    run1 = os.path.join(ROOT, "..", "intertext-detection")
    if not os.path.exists(os.path.join(run1, "outputs", "scores_M1.json")):
        pytest.skip("intertext-detection is not checked out next to this repo")
    import before_after  # noqa: E402
    out = os.path.join(ROOT, "outputs", "before_after.test.json")
    before_after.main(["--run1", run1, "--out", out])
    a = json.load(open(out)); os.remove(out)
    b = json.load(open(os.path.join(ROOT, "outputs/before_after.json")))
    assert a == b


def test_probe_summary_is_consistent_with_its_records():
    summary = json.load(open(os.path.join(ROOT, "outputs/probe_summary.json")))
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "outputs/probe_results.jsonl"))]
    assert summary["n"] == len(rows) == 75 == len({r["query"] for r in rows})
    answered = sum(bool(r["author_out"].strip()) and bool(r["phrase_out"].strip()) for r in rows)
    assert summary["n_answered"] == answered == 75 and summary["status"] == "ok"
    assert summary["author_match"] == pytest.approx(sum(r["author_hit"] for r in rows) / 75)
    assert sum(r["author_hit"] for r in rows) == 41
    assert sum(r["pred_author"] == "Vergil" for r in rows) == 72
    assert sum(r["gold_author"] == "Vergil" for r in rows) == 42  # the always-Vergil baseline
    assert sum(r["phrase_tok_hit"] for r in rows) == 12
    assert sum(r["phrase_char_sim"] >= 0.5 for r in rows) == 2
    assert {r["model"] for r in rows} == {"claude-sonnet-5"} and {r["run_date"] for r in rows} == {"2026-10-27"}
    old = [json.loads(l) for l in open(os.path.join(ROOT, "outputs/probe_results_2026-08-09_empty.jsonl"))]
    assert len(old) == 91 and all(r["phrase_out"] == "" and r["pred_author"] is None for r in old)
