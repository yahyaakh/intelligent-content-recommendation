'''
Evaluation of the pre-registered final test (output/news/final_test/preregistration.md, frozen 2026-11-28).

Reads the dev scores written once by dev_scoring.py (output/news/final_test/dev_scores/M*.npy) and the dev labels,
and runs exactly what the pre-registration fixes:

    metrics      AUC (primary), MRR, nDCG@5, nDCG@10, mean over impressions, all impressions and history groups
                 0 / 1-3 / 4-10 / >10 (mind_eval.evaluate; results under output/news/results/final/<M>/)
    tests        H1-H9 on AUC, paired over impressions: mean difference, two-sided Wilcoxon signed-rank test,
                 Bonferroni over 9 hypotheses (alpha = 0.05 / 9), so the decision interval is the 99.44% normal
                 interval of the mean difference; the 95% interval is reported too
                 H3, H9  non-inferiority: the lower bound of the 99.44% interval is above -0.005
                 H6      one hypothesis, both groups (4-10 and >10) must pass at alpha = 0.05 / 9
    reported     every method in every group on all four metrics, without a test

Run once (repository root):
    python news/final_evaluate.py

Output: output/news/final_test/results/ (hypotheses.csv, metrics_<metric>.csv, summary.json); refuses to overwrite.
'''
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

import mind_eval as me
import news_protocol as npr

FT = me.ROOT / "output" / "news" / "final_test"
SCORES = FT / "dev_scores"
OUT = FT / "results"
SPLIT = "final"                                           # results/final/<M>/: kept apart from development dev runs
METHODS = {"M1": "popularity (cum_ctr)", "M2": "content alone", "M3": "Hybrid E", "M4": "LightGBM, 15 features",
           "M5": "per-group switch", "M6": "LightGBM, 5 MiniLM + monotone cum_ctr", "M8": "neural seed average",
           "M9": "no-article stack"}
N_HYP = 9
ALPHA = 0.05 / N_HYP
Z_BONF = norm.ppf(1 - ALPHA / 2)
MARGIN = 0.005
# number, a, b, groups, kind ("greater", "less" or "noninferior"), as pre-registration section 4
HYPOTHESES = [("H1", "M3", "M1", ["all"], "greater"),
              ("H2", "M6", "M4", ["all"], "greater"),
              ("H3", "M6", "M1", ["0"], "noninferior"),
              ("H4", "M4", "M1", ["0"], "less"),
              ("H5", "M6", "M5", ["all"], "greater"),
              ("H6", "M2", "M1", ["4-10", ">10"], "greater"),
              ("H7", "M8", "M6", ["all"], "greater"),
              ("H8", "M9", "M8", ["all"], "greater"),
              ("H9", "M8", "M1", ["0"], "noninferior")]


def paired(a, b, group, metric="AUC"):
    fa, fb = npr.per_impression(SPLIT, a), npr.per_impression(SPLIT, b)
    both = fa[["impression_id", "group", metric]].merge(fb[["impression_id", metric]], on="impression_id",
                                                         suffixes=("_a", "_b"))
    assert len(both) == len(fa) == len(fb)
    part = both if group == "all" else both[both["group"] == group]
    d = (part[f"{metric}_a"] - part[f"{metric}_b"]).to_numpy()
    se = d.std(ddof=1) / np.sqrt(len(d))
    p = float(wilcoxon(d[d != 0]).pvalue) if (d != 0).any() else 1.0
    return {"n": int(len(d)), "mean_a": float(part[f"{metric}_a"].mean()), "mean_b": float(part[f"{metric}_b"].mean()),
            "diff": float(d.mean()), "ci95_low": float(d.mean() - 1.96 * se), "ci95_high": float(d.mean() + 1.96 * se),
            "ci_bonf_low": float(d.mean() - Z_BONF * se), "ci_bonf_high": float(d.mean() + Z_BONF * se),
            "p_wilcoxon": p}


def decide(kind, r):
    if kind == "greater":
        return r["diff"] > 0 and r["p_wilcoxon"] < ALPHA
    if kind == "less":
        return r["diff"] < 0 and r["p_wilcoxon"] < ALPHA
    return r["ci_bonf_low"] > -MARGIN


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; the final evaluation is run once")
    for m in METHODS:
        if (me.RESULTS / SPLIT / m).exists():
            sys.exit(f"{me.RESULTS / SPLIT / m} exists; the final evaluation is run once")
    info = json.loads((SCORES / "info.json").read_text(encoding="utf-8"))
    start = time.time()
    dev = me.load_impressions("dev")
    data = npr.subset(dev, np.ones(dev.n_impressions, dtype=bool), SPLIT)
    del dev
    assert data.n_impressions == info["impressions"] and data.n_candidates == info["slots"]

    summary = {}
    for m, label in METHODS.items():
        scores = np.load(SCORES / f"{m}.npy")
        summary[m] = me.evaluate(data, scores, name=m, notes=f"final test (dev, Nov 15): {m} {label}")
    OUT.mkdir(parents=True)
    for metric in me.METRICS:
        table = pd.DataFrame({m: npr.by_group(SPLIT, m, metric) for m in METHODS}).T
        table.to_csv(OUT / f"metrics_{metric.replace('@', '')}.csv", float_format="%.5f")
        print(f"\n{metric} by history group:\n{table.to_string(float_format=lambda x: f'{x:.4f}')}", flush=True)
    counts = npr.per_impression(SPLIT, "M1")["group"].value_counts().reindex(npr.GROUPS)

    rows = []
    for h, a, b, groups, kind in HYPOTHESES:
        parts = []
        for g in groups:
            r = paired(a, b, g)
            r.update({"hypothesis": h, "a": a, "b": b, "group": g, "kind": kind, "passes": decide(kind, r)})
            parts.append(r)
        confirmed = all(r["passes"] for r in parts)
        for r in parts:
            r["confirmed"] = confirmed
        rows += parts
    hyp = pd.DataFrame(rows)[["hypothesis", "a", "b", "group", "kind", "n", "mean_a", "mean_b", "diff", "ci95_low",
                              "ci95_high", "ci_bonf_low", "ci_bonf_high", "p_wilcoxon", "passes", "confirmed"]]
    hyp.to_csv(OUT / "hypotheses.csv", index=False, float_format="%.6g")
    print(f"\nHypotheses (AUC; alpha {ALPHA:.5f}, {100 * (1 - ALPHA):.2f}% interval):\n"
          + hyp.to_string(index=False, float_format=lambda x: f"{x:.4g}"), flush=True)
    out = {"split": "dev (Nov 15), evaluated as results/final/", "impressions_evaluated": summary["M1"]["n_impressions"],
           "impressions_per_group": {g: int(counts[g]) for g in npr.GROUPS}, "alpha": ALPHA, "z_bonferroni": Z_BONF,
           "margin": MARGIN, "methods": summary,
           "hypotheses": {h: bool(hyp.loc[hyp["hypothesis"] == h, "confirmed"].iloc[0]) for h, *_ in HYPOTHESES},
           "minutes": round((time.time() - start) / 60, 1)}
    (OUT / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["hypotheses"], indent=2), flush=True)


if __name__ == "__main__":
    main()
