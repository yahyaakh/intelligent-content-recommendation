"""
News doc 23, section 16: the "both" design. Per-article vectors and semantic-ID prefix vectors in the neural model,
on top of the S2 reference (category + freshness), three model seeds each (42, 1, 2; ID seeds 42, 43, 44).

    (a) pop_pos_neg8_cscale_cat_fresh              reference (doc 16 runs)
    (k) pop_pos_neg8_cscale_cat_art_fresh          + article vector
    (l) pop_pos_neg8_cscale_cat_art_pref_fresh     + article vector + residual-code prefix vectors
    (m) pop_pos_neg8_cscale_cat_art_rndpref_fresh  + article vector + random-code prefix vectors (control)
    (n) pop_pos_neg8_cscale_cat_pref_fresh         + residual-code prefix vectors only
    (o) pop_pos_neg8_cscale_cat_art_flatsum_fresh  + article vector + flat k-means vectors

Rules (fixed in doc 23 section 16 before the runs). "Passes": seed-mean AUC difference >= +0.003, higher for every
seed, Wilcoxon p < 0.05 on the seed-mean per-impression AUC.
    1. main     (l) passes against (k) and against (m); the same for (o)
    2. kept     a variant that answers 1 with yes and also passes against (a)
    3. secondary  slot AUC of clicked never-trained articles (not in any Nov 9-13 impression): (l) or (o) beats (k)
                by >= +0.02 (seed mean), higher for every seed, Wilcoxon p < 0.05 over the clicked slots, and beats
                (m) by the same rule
    4. descriptive (plan A reading rule): (k) - (a), (n) - (k), (n) - (a)

Outputs: output/news/nrms_user/sid_both_compare/. Usage (repository root): python news/sid_both_compare.py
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
from sid_only_compare import compare as reading     # noqa: E402
from sid_tokens_compare import SEEDS, folder, per_imp, rule   # noqa: E402

OUT = me.ROOT / "output" / "news" / "nrms_user" / "sid_both_compare"
V = {"a": "pop_pos_neg8_cscale_cat_fresh", "k": "pop_pos_neg8_cscale_cat_art_fresh",
     "l": "pop_pos_neg8_cscale_cat_art_pref_fresh", "m": "pop_pos_neg8_cscale_cat_art_rndpref_fresh",
     "n": "pop_pos_neg8_cscale_cat_pref_fresh", "o": "pop_pos_neg8_cscale_cat_art_flatsum_fresh"}
LABEL = {"a": "reference (cat + fresh)", "k": "+ article vector", "l": "+ article + residual prefixes",
         "m": "+ article + random prefixes", "n": "+ residual prefixes only", "o": "+ article + flat clusters"}
MAIN = [("l", "k"), ("l", "m"), ("o", "k"), ("o", "m")]
KEPT = [("l", "a"), ("o", "a")]
DESCRIPTIVE = [("k", "a"), ("n", "k"), ("n", "a")]
SECONDARY_MARGIN = 0.02


def lab(x, y):
    return f"({x}) {LABEL[x]} - ({y}) {LABEL[y]}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "rules.csv").exists():
        sys.exit("outputs exist; not overwritten")
    pd.set_option("display.width", 250)
    frames = {k: per_imp(v) for k, v in V.items()}
    t = pd.DataFrame([{"key": k, "variant": V[k], "added": LABEL[k],
                       **{f"AUC_seed{s}": f[f"AUC_{s}"].mean() for s in SEEDS}, "AUC_mean": f["AUC"].mean(),
                       "nDCG10_mean": f["nDCG@10"].mean()} for k, f in frames.items()])
    t.to_csv(OUT / "runs.csv", index=False)
    print("val (Nov 14), per seed and mean:\n" + t.to_string(index=False, float_format="%.4f"))

    rows = [{"question": "main", **rule(frames[x], frames[y], lab(x, y))} for x, y in MAIN]
    rows += [{"question": "kept (only counts if main is yes)", **rule(frames[x], frames[y], lab(x, y))} for x, y in KEPT]
    r = pd.DataFrame(rows)
    main_yes = {x: bool(r.loc[r["comparison"].isin([lab(x, "k"), lab(x, "m")]), "passes_rule"].all()) for x in ("l", "o")}
    kept = {x: main_yes[x] and bool(r.loc[r["comparison"] == lab(x, "a"), "passes_rule"].item()) for x in ("l", "o")}
    r.to_csv(OUT / "rules.csv", index=False)
    print("\nrules 1-2 (passes: seed-mean AUC diff >= +0.003, every seed higher, Wilcoxon p < 0.05):\n"
          + r.to_string(index=False, float_format="%.4f"))
    print(f"\nmain question answered yes: {main_yes}; kept: {kept}")

    d = pd.DataFrame([reading(frames[x], frames[y], lab(x, y)) for x, y in DESCRIPTIVE])
    d.to_csv(OUT / "descriptive.csv", index=False)
    print("\nrule 4, descriptive (plan A reading rule):\n" + d.to_string(index=False, float_format="%.4f"))

    g = pd.DataFrame({f"({k}) {LABEL[k]}": frames[k]["AUC"].groupby(frames["a"]["group"]).mean() for k in V})
    g.to_csv(OUT / "auc_by_history_group.csv")
    print("\nAUC by history group, seed mean:\n" + g.to_string(float_format="%.4f"))

    train = me.load_impressions("train")
    vmask = npr.val_mask(train)
    fit, val = npr.subset(train, ~vmask, "fit"), npr.subset(train, vmask, "val")
    vslot = np.repeat(vmask, train.sizes)
    shows = np.load(me.ROOT / "output" / "news" / "features" / "cum_shows_train.npy")[vslot]
    clicks = np.load(me.ROOT / "output" / "news" / "features" / "cum_clicks_train.npy")[vslot]
    size = int(max(train.candidates.max(), train.history.max())) + 1
    seen = np.zeros(size, bool)
    seen[fit.candidates] = True
    seen[fit.history] = True
    del train, vslot, fit
    y = val.labels.astype(np.int8)
    imp = np.repeat(np.arange(val.n_impressions), val.sizes)
    clicked_band = band_of(shows, clicks)[y == 1]
    new = (~seen[val.candidates])[y == 1]
    print(f"\nclicked never-trained slots: {int(new.sum())} of {int((y == 1).sum())}")
    sa = {k: np.stack([slot_auc(imp, np.load(folder(v, s) / "scores_val.npy").astype(np.float64), y,
                                np.ones(len(y), bool)) for s in SEEDS]) for k, v in V.items()}   # (seeds, clicks)

    rows_b = []
    for k in V:
        m = sa[k].mean(axis=0)
        rows_b.append({"variant": f"({k}) {LABEL[k]}", **{b: float(np.nanmean(m[clicked_band == i]))
                                                           for i, b in enumerate(BANDS)},
                       "never trained": float(np.nanmean(m[new]))})
    b = pd.DataFrame(rows_b).set_index("variant")
    b.loc["share of clicks"] = [float((clicked_band == i).mean()) for i in range(len(BANDS))] + [float(new.mean())]
    b.to_csv(OUT / "slot_auc_by_band.csv")
    print("\nslot AUC of clicked articles by band, seed mean:\n" + b.to_string(float_format="%.4f"))

    rows_s = []
    for x, z in [("l", "k"), ("l", "m"), ("o", "k"), ("o", "m")]:
        per_seed = [float(np.nanmean(sa[x][i][new]) - np.nanmean(sa[z][i][new])) for i in range(len(SEEDS))]
        diff = (sa[x].mean(axis=0) - sa[z].mean(axis=0))[new]
        diff = diff[~np.isnan(diff)]
        p = float(wilcoxon(diff).pvalue)
        rows_s.append({"comparison": lab(x, z), "slots": len(diff), "slot_AUC_diff_seed_mean": diff.mean(),
                       **{f"diff_seed{s}": v for s, v in zip(SEEDS, per_seed)}, "p_wilcoxon": p,
                       "passes": bool(diff.mean() >= SECONDARY_MARGIN and min(per_seed) > 0 and p < 0.05)})
    s = pd.DataFrame(rows_s)
    s.to_csv(OUT / "secondary_never_trained.csv", index=False)
    sec = {x: bool(s.loc[s["comparison"].isin([lab(x, "k"), lab(x, "m")]), "passes"].all()) for x in ("l", "o")}
    print("\nrule 3, secondary: slot AUC of clicked never-trained articles (passes: seed-mean diff >= +0.02, every seed "
          "higher, Wilcoxon p < 0.05):\n" + s.to_string(index=False, float_format="%.4f"))
    print(f"\nsecondary answered yes (beats k and m): {sec}")


if __name__ == "__main__":
    main()
