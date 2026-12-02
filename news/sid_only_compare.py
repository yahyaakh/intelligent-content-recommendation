"""
News doc 23, plan A (section 13): semantic IDs as the only article input of the neural model, against the MiniLM
vector, the MIND categories and random tokens, three model seeds each (42, 1, 2; ID seeds 42, 43, 44).

    (f) pop_pos_neg8_cscale_fresh           MiniLM vector only
    (g) pop_pos_neg8_cscale_sidonly_fresh   residual ID tokens only
    (h) pop_pos_neg8_cscale_flatonly_fresh  flat k-means tokens only
    (i) pop_pos_neg8_cscale_catonly_fresh   MIND category and subcategory tokens only
    (j) pop_pos_neg8_cscale_rndonly_fresh   random tokens only (control)
    (a) pop_pos_neg8_cscale_cat_fresh       MiniLM + category (the S2 reference; shown, not compared)

Reading rule (fixed in doc 23 section 13 before the runs): a difference counts only if the seed-mean AUC difference
is at least 0.003 in size, has the same sign for every seed, and the Wilcoxon p of the seed-mean per-impression AUC
difference is < 0.05; otherwise "no clear difference".

Outputs: output/news/nrms_user/sid_only_compare/. Usage (repository root): python news/sid_only_compare.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_eval as me                       # noqa: E402
import news_protocol as npr                  # noqa: E402
from sid_analysis import BANDS, band_of, slot_auc   # noqa: E402
from sid_tokens_compare import SEEDS, folder, per_imp   # noqa: E402

OUT = me.ROOT / "output" / "news" / "nrms_user" / "sid_only_compare"
V = {"f": "pop_pos_neg8_cscale_fresh", "g": "pop_pos_neg8_cscale_sidonly_fresh",
     "h": "pop_pos_neg8_cscale_flatonly_fresh", "i": "pop_pos_neg8_cscale_catonly_fresh",
     "j": "pop_pos_neg8_cscale_rndonly_fresh", "a": "pop_pos_neg8_cscale_cat_fresh"}
LABEL = {"f": "MiniLM only", "g": "residual IDs only", "h": "flat IDs only", "i": "category only",
         "j": "random tokens only", "a": "MiniLM + category (S2 reference)"}
PAIRS = [("g", "f"), ("h", "f"), ("h", "g"), ("g", "i"), ("h", "i"), ("g", "j"), ("h", "j"), ("i", "j"), ("f", "j")]
MARGIN = 0.003


def compare(a, b, label):
    d = (a["AUC"] - b["AUC"]).dropna()
    per_seed = [a[f"AUC_{s}"].mean() - b[f"AUC_{s}"].mean() for s in SEEDS]
    p = wilcoxon(d).pvalue
    same_sign = all(x > 0 for x in per_seed) or all(x < 0 for x in per_seed)
    counts = abs(d.mean()) >= MARGIN and same_sign and p < 0.05
    dn = (a["nDCG@10"] - b["nDCG@10"]).dropna()
    h = 1.96 * d.std() / np.sqrt(len(d))
    return {"comparison": label, "AUC_diff_seed_mean": d.mean(), "ci_low": d.mean() - h, "ci_high": d.mean() + h,
            "p_wilcoxon": p, **{f"AUC_diff_seed{s}": v for s, v in zip(SEEDS, per_seed)},
            "nDCG10_diff_seed_mean": dn.mean(), "p_wilcoxon_nDCG10": wilcoxon(dn).pvalue,
            "reading": ("higher" if d.mean() > 0 else "lower") if counts else "no clear difference"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {k: per_imp(v) for k, v in V.items()}
    rows = [{"key": k, "variant": V[k], "article input": LABEL[k],
             **{f"AUC_seed{s}": f[f"AUC_{s}"].mean() for s in SEEDS}, "AUC_mean": f["AUC"].mean(),
             "nDCG10_mean": f["nDCG@10"].mean()} for k, f in frames.items()]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "runs.csv", index=False)
    pd.set_option("display.width", 250)
    print("val (Nov 14), per seed and mean:\n" + t.to_string(index=False, float_format="%.4f"))

    tests = pd.DataFrame([compare(frames[x], frames[y], f"({x}) {LABEL[x]} - ({y}) {LABEL[y]}") for x, y in PAIRS])
    tests.to_csv(OUT / "comparisons.csv", index=False)
    print("\ncomparisons (counts if |seed-mean diff| >= 0.003, same sign every seed, Wilcoxon p < 0.05):\n"
          + tests.to_string(index=False, float_format="%.4f"))

    g = pd.DataFrame({f"({k}) {LABEL[k]}": frames[k]["AUC"].groupby(frames["f"]["group"]).mean() for k in V})
    g.to_csv(OUT / "auc_by_history_group.csv")
    print("\nAUC by history group, seed mean:\n" + g.to_string(float_format="%.4f"))

    train = me.load_impressions("train")
    vmask = npr.val_mask(train)
    vslot = np.repeat(vmask, train.sizes)
    shows = np.load(me.ROOT / "output" / "news" / "features" / "cum_shows_train.npy")[vslot]
    clicks = np.load(me.ROOT / "output" / "news" / "features" / "cum_clicks_train.npy")[vslot]
    val = npr.subset(train, vmask, "val")
    del train, vslot
    band = band_of(shows, clicks)
    lab = val.labels.astype(np.int8)
    imp = np.repeat(np.arange(val.n_impressions), val.sizes)
    clicked_band = band[lab == 1]
    rows = []
    for k, v in V.items():
        per_seed = []
        for s in SEEDS:
            sa = slot_auc(imp, np.load(folder(v, s) / "scores_val.npy").astype(np.float64), lab,
                          np.ones(len(lab), bool))
            per_seed.append([float(np.nanmean(sa[clicked_band == b])) for b in range(len(BANDS))])
        rows.append({"variant": f"({k}) {LABEL[k]}", **dict(zip(BANDS, np.mean(per_seed, axis=0)))})
    b = pd.DataFrame(rows).set_index("variant")
    b.loc["share of clicks"] = [float((clicked_band == k).mean()) for k in range(len(BANDS))]
    b.to_csv(OUT / "slot_auc_by_band.csv")
    print("\nslot AUC of clicked articles by band, seed mean:\n" + b.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
