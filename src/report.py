"""Aggregate B2 / local / commercial, apply the preregistered kill criterion."""
import json
import os

from common import paired_delta_ci, roc_auc

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs")


def load(n):
    p = os.path.join(OUT, f"scores_{n}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    B2 = load("B2_char3gram")
    LOC = load("M_local_qwen14b")
    COM = load("M_comm_sonnet5")
    probe = (json.load(open(os.path.join(OUT, "probe_summary.json")))
             if os.path.exists(os.path.join(OUT, "probe_summary.json")) else None)

    print(f"{'method':22} {'AUC':>7}   {'95% CI':>18}")
    for r in (B2, LOC, COM):
        if r:
            print(f"{r['method']:22} {r['auc']:7.4f}   [{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}]")

    if not COM:
        print("\n(commercial scores not present yet)")
        return

    ci = COM["ci95"]
    passed = COM["auc"] >= 0.65 and ci[0] > 0.50
    verdict = "BUILT" if passed else "KILLED-AT-4-sense-not-recovered"
    print("\n--- PRIMARY (commercial instrument) ---")
    print(f"M_comm AUC = {COM['auc']:.4f}  CI [{ci[0]:.4f},{ci[1]:.4f}]")
    print(f"need AUC>=0.65 and CI excludes 0.50 -> {'PASS' if passed else 'FAIL'}")
    print(f"VERDICT: {verdict}")

    if LOC:
        labels = COM["labels"]
        obs, lo, hi, p_le0 = paired_delta_ci(labels, LOC["scores"], COM["scores"])
        print(f"\ncommercial vs local (is the frontier call worth it?):")
        print(f"  local qwen AUC   = {LOC['auc']:.4f}")
        print(f"  commercial AUC   = {COM['auc']:.4f}")
        print(f"  paired dAUC(comm-local) = {obs:+.4f}  95% CI [{lo:+.4f},{hi:+.4f}]  P(<=0)={p_le0:.3f}")
    if B2:
        print(f"\nsurface baseline (adversarial) AUC = {B2['auc']:.4f}  (expected < 0.5)")
    if probe and probe.get("status", "ok") == "ok":
        print(f"\nmemorization probe: author-match={probe['author_match']:.3f} "
              f"(chance 0.25); phrase-recall token={probe['phrase_token_recall']:.3f} "
              f"char={probe['phrase_char_recall']:.3f}  (n={probe['n']}, "
              f"model={probe.get('model')}, run={probe.get('run_date')})")
    elif probe:
        print(f"\nmemorization probe: {probe.get('status')} "
              f"({probe.get('n_answered', 0)} of {probe.get('n')} replies non-empty); no rates")

    json.dump({"verdict": verdict, "B2_auc": B2["auc"] if B2 else None,
               "local_auc": LOC["auc"] if LOC else None,
               "comm_auc": COM["auc"], "comm_ci": ci, "probe": probe},
              open(os.path.join(OUT, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
