"""
News doc 23, step S2: semantic-ID tokens in the neural model, against the reference (category vectors + freshness
inputs, doc 16) with the same three model seeds (42, 1, 2). Applies the decision rule written in doc 23 before the
runs:
    a variant is kept only if, against the reference, its mean val AUC over the three seeds is at least +0.003
    higher, it is higher for every seed, and the paired test of the seed-mean per-impression AUC has p < 0.05;
    it must also beat the random-ID control by the same rule.
Also: results by history group, and the slot AUC of clicked articles by how much the article had been seen
(doc 23 section 3C bands), mean over seeds.

Outputs: output/news/nrms_user/sid_compare/. Usage (repository root): python news/sid_tokens_compare.py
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

NRMS = me.ROOT / "output" / "news" / "nrms_user"
OUT = NRMS / "sid_compare"
SEEDS = (42, 1, 2)
REF = "pop_pos_neg8_cscale_cat_fresh"
CONTROL = "pop_pos_neg8_cscale_cat_rnd_fresh"
VARIANTS = ["pop_pos_neg8_cscale_cat_sid_fresh", "pop_pos_neg8_cscale_sid_fresh", CONTROL,
            "pop_pos_neg8_cscale_cat_flat_fresh"]
MARGIN = 0.003


def name(variant, seed):
    return f"nrms_user_{variant}" + ("" if seed == 42 else f"_seed{seed}")


def folder(variant, seed):
    return NRMS / variant if seed == 42 else NRMS / variant / f"seed{seed}"


def per_imp(variant):
    """Per-impression AUC and nDCG@10 for each seed, and their seed means."""
    frames = [npr.per_impression("val", name(variant, s)).set_index("impression_id") for s in SEEDS]
    out = pd.DataFrame({f"{m}_{s}": f[m] for s, f in zip(SEEDS, frames) for m in ("AUC", "nDCG@10")})
    out["AUC"] = out[[f"AUC_{s}" for s in SEEDS]].mean(axis=1)
    out["nDCG@10"] = out[[f"nDCG@10_{s}" for s in SEEDS]].mean(axis=1)
    out["group"] = frames[0]["group"]
    return out


def rule(a, b, label):
    """The doc 23 rule for variant frame a against frame b."""
    d = (a["AUC"] - b["AUC"]).dropna()
    per_seed = [a[f"AUC_{s}"].mean() - b[f"AUC_{s}"].mean() for s in SEEDS]
    p = wilcoxon(d).pvalue
    ok = d.mean() >= MARGIN and min(per_seed) > 0 and p < 0.05
    dn = (a["nDCG@10"] - b["nDCG@10"]).dropna()
    return {"comparison": label, "AUC_diff_seed_mean": d.mean(), "ci_low": d.mean() - 1.96 * d.std() / np.sqrt(len(d)),
            "ci_high": d.mean() + 1.96 * d.std() / np.sqrt(len(d)), "p_wilcoxon": p,
            **{f"AUC_diff_seed{s}": v for s, v in zip(SEEDS, per_seed)}, "nDCG10_diff_seed_mean": dn.mean(),
            "p_wilcoxon_nDCG10": wilcoxon(dn).pvalue, "passes_rule": ok}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {v: per_imp(v) for v in [REF] + VARIANTS}
    rows = []
    for v, f in frames.items():
        rows.append({"variant": v, **{f"AUC_seed{s}": f[f"AUC_{s}"].mean() for s in SEEDS}, "AUC_mean": f["AUC"].mean(),
                     **{f"nDCG10_seed{s}": f[f"nDCG@10_{s}"].mean() for s in SEEDS}, "nDCG10_mean": f["nDCG@10"].mean()})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "runs.csv", index=False)
    print("val (Nov 14), per seed and mean:\n" + t.to_string(index=False, float_format="%.4f"))

    tests = [rule(frames[v], frames[REF], f"{v} - reference") for v in VARIANTS]
    tests += [rule(frames[v], frames[CONTROL], f"{v} - random-ID control") for v in VARIANTS if v != CONTROL]
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "decision_rule.csv", index=False)
    print("\ndecision rule (seed-mean AUC diff >= +0.003, every seed higher, Wilcoxon p < 0.05):\n"
          + tests.to_string(index=False, float_format="%.4f"))

    g = pd.DataFrame({v: (frames[v]["AUC"] - frames[REF]["AUC"]).groupby(frames[REF]["group"]).mean()
                      for v in VARIANTS})
    g.to_csv(OUT / "by_history_group.csv")
    print("\nAUC minus the reference, seed mean, by history group:\n" + g.to_string(float_format="%.4f"))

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
    for v in [REF] + VARIANTS:
        per_seed = []
        for s in SEEDS:
            sa = slot_auc(imp, np.load(folder(v, s) / "scores_val.npy").astype(np.float64), lab, np.ones(len(lab), bool))
            per_seed.append([float(np.nanmean(sa[clicked_band == b])) for b in range(len(BANDS))])
        rows.append({"variant": v, **dict(zip(BANDS, np.mean(per_seed, axis=0)))})
    b = pd.DataFrame(rows).set_index("variant")
    b.loc["share of clicks"] = [float((clicked_band == k).mean()) for k in range(len(BANDS))]
    b.to_csv(OUT / "slot_auc_by_band.csv")
    print("\nslot AUC of clicked articles by band, seed mean:\n" + b.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
