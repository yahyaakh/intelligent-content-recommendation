"""
News doc 23, step S4: a group's click rate as the prior of a new article, for readers with no history, with the
article-age confound removed (doc 23 section 10, written before this was run).

    score  (cum_clicks + 10 * p_cum * lift) / (cum_shows + 10); lift = 1 gives cum_ctr itself.
    lift   (group clicks + 100 p) / (group expected clicks + 100 p), the article itself left out. Expected clicks:
           every fit-day showing counts the overall click rate of its age bucket (0-1 h, 1-6 h, 6-24 h, 1-2 d, > 2 d,
           older than the log; doc 07), so a group is not marked down for holding old articles.
    days   all = Nov 9-13; prev = Nov 13 only.
    groups MIND category, subcategory; flat k-means 64 and 256 (output/news/semantic_ids/flat_seed{42,43,44}.npz,
           the S1 IDs); the 20 nearest fit-day vectors (each neighbour's own age-adjusted lift, similarity-weighted).

Decision rule (doc 23 section 10): kept if the AUC on Nov 14 impressions with an empty history beats cum_ctr by at
least +0.005 with paired Wilcoxon p < 0.05; a flat k-means score must pass with ID seeds 42, 43 and 44.

Outputs: output/news/analysis/sid/S4_metrics.csv, S4_slot_auc_group0.csv. Usage (repository root):
    python news/sid_group_prior.py
"""
import json
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_eval as me                       # noqa: E402
import news_protocol as npr                  # noqa: E402
from llm_labels import read_articles         # noqa: E402
from sid_analysis import (BANDS, M9_SCORES, M_ARTICLE, M_GROUP, MIN_SHOWS_NEIGHBOUR, N_NEIGHBOURS, VEC,  # noqa: E402
                          band_of, log, slot_auc)

OUT = me.ROOT / "output" / "news" / "analysis" / "sid"
FEAT = me.ROOT / "output" / "news" / "features"
SID_DIR = me.ROOT / "output" / "news" / "semantic_ids"
REF_NRMS = me.ROOT / "output" / "news" / "nrms_user" / "pop_pos_neg8_cscale_cat_fresh" / "scores_val.npy"
AGE_EDGES = [1, 6, 24, 48]                   # hours; coverage_and_age.AGE_BUCKETS, plus "older than the log"
PREV_DAY = np.datetime64("2019-11-13T00:00:00")
MARGIN = 0.005
ID_SEEDS = (42, 43, 44)


def main():
    train = me.load_impressions("train")
    vmask = npr.val_mask(train)
    ids = np.array([int(s[1:]) for s in json.loads((VEC / "article_ids.json").read_text())])
    size = int(max(ids.max(), train.candidates.max(), train.history.max())) + 1

    # groupings: int array over article ids, -1 = no group
    groups = {}
    arts = read_articles({me.news_key(i) for i in ids})
    for field in ("category", "subcategory"):
        g = np.full(size, -1, np.int64)
        g[ids] = pd.factorize(pd.Series([arts.get(me.news_key(i), {}).get(field, "") for i in ids]))[0]
        groups[field] = g
    for seed in ID_SEEDS:
        z = np.load(SID_DIR / f"flat_seed{seed}.npz")
        for level, k in ((0, 64), (1, 256)):
            g = np.full(size, -1, np.int64)
            g[z["ids"]] = z["codes"][:, level]
            groups[f"flat{k}_seed{seed}"] = g
    vec = np.load(VEC / "embeddings.npy").astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    pos_of = np.full(size, -1, np.int64)
    pos_of[ids] = np.arange(len(ids))

    # age bucket of every train slot
    bucket = np.digitize(np.load(FEAT / "age_hours_train.npy"), AGE_EDGES).astype(np.int8)
    bucket[np.load(FEAT / "older_than_log_train.npy").astype(bool)] = len(AGE_EDGES) + 1

    # Nov 14
    vslot = np.repeat(vmask, train.sizes)
    val = npr.subset(train, vmask, "val")
    shows = np.load(FEAT / "cum_shows_train.npy")[vslot].astype(np.float64)
    clicks = np.load(FEAT / "cum_clicks_train.npy")[vslot].astype(np.float64)
    cum_ctr = np.load(FEAT / "cum_ctr_train.npy")[vslot].astype(np.float64)
    p_cum = float(np.nanmedian((cum_ctr * (shows + M_ARTICLE) - clicks) / M_ARTICLE))
    cand, lab = val.candidates, val.labels.astype(np.int8)
    imp = np.repeat(np.arange(val.n_impressions), val.sizes)
    band = band_of(shows, clicks)
    hist_group = npr.history_group(np.diff(val.history_offsets))
    g0 = hist_group == "0"
    g0_slot = np.repeat(g0, val.sizes)
    log(f"Nov 14: {val.n_impressions} impressions, {int(g0.sum())} with an empty history; p_cum {p_cum:.4f}")
    need = np.unique(cand)
    need = need[pos_of[need] >= 0]

    scores = {"cum_ctr": cum_ctr, "M9": np.load(M9_SCORES).astype(np.float64),
              "nrms_cat_fresh_seed42": np.load(REF_NRMS).astype(np.float64)}
    for days in ("all", "prev"):
        keep_imp = ~vmask if days == "all" else (~vmask) & (train.times >= PREV_DAY)
        sm = np.repeat(keep_imp, train.sizes)
        c, lb, b = train.candidates[sm], train.labels[sm].astype(np.float64), bucket[sm]
        rate_b = np.bincount(b, weights=lb, minlength=len(AGE_EDGES) + 2) / np.maximum(
            np.bincount(b, minlength=len(AGE_EDGES) + 2), 1)
        a_shows = np.bincount(c, minlength=size).astype(np.float64)
        a_clicks = np.bincount(c, weights=lb, minlength=size)
        a_exp = np.bincount(c, weights=rate_b[b], minlength=size)
        del c, lb, b
        p = a_clicks.sum() / a_shows.sum()
        log(f"{days}: {int(keep_imp.sum())} impressions, click rate {p:.4f}, rate by age bucket "
            + ", ".join(f"{r:.4f}" for r in rate_b))
        for name, g in groups.items():
            ok = g >= 0
            gi = np.maximum(g, 0)
            gc = np.bincount(gi[ok], weights=a_clicks[ok], minlength=int(g.max()) + 1)
            ge = np.bincount(gi[ok], weights=a_exp[ok], minlength=int(g.max()) + 1)
            lift = (gc[gi] - a_clicks + M_GROUP * p) / (ge[gi] - a_exp + M_GROUP * p)
            lift[~ok] = 1.0
            scores[f"{days}_{name}"] = (clicks + M_ARTICLE * p_cum * lift[cand]) / (shows + M_ARTICLE)
        # the 20 nearest fit-day vectors, each with its own age-adjusted lift
        ref = np.flatnonzero(a_shows >= MIN_SHOWS_NEIGHBOUR)
        ref = ref[pos_of[ref] >= 0]
        index = faiss.IndexFlatIP(vec.shape[1])
        index.add(vec[pos_of[ref]])
        sim, nb = index.search(vec[pos_of[need]], N_NEIGHBOURS + 1)
        nb_id = ref[nb]
        self_hit = nb_id == need[:, None]
        sim = np.where(self_hit, 0.0, np.maximum(sim, 0.0))
        sim[~self_hit.any(axis=1), -1] = 0.0                  # exactly N_NEIGHBOURS non-self neighbours
        nb_lift = (a_clicks[nb_id] + M_ARTICLE * p) / (a_exp[nb_id] + M_ARTICLE * p)
        lift = np.ones(size)
        lift[need] = (sim * nb_lift).sum(1) / np.maximum(sim.sum(1), 1e-9)
        scores[f"{days}_nearest_20_vectors"] = (clicks + M_ARTICLE * p_cum * lift[cand]) / (shows + M_ARTICLE)
        log(f"{days}: nearest-vector lift from {len(ref)} reference articles")
    del train, vslot

    rows, rows_b, auc = [], [], {}
    for name, s in scores.items():
        a = me.per_impression_metrics(val, s)["AUC"]
        auc[name] = np.asarray(a, dtype=np.float64)
        sa = slot_auc(imp, s, lab, g0_slot)
        cb = band[(lab == 1) & g0_slot]
        rows_b.append({"score": name, **{bn: float(np.nanmean(sa[cb == k])) for k, bn in enumerate(BANDS)}})
    base = auc["cum_ctr"]
    for name, a in auc.items():
        d = (a - base)[g0]
        d = d[~np.isnan(d)]
        p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
        flat_seed = name.split("_seed")[-1] if "_flat" in name else None
        rows.append({"score": name, "AUC_group0": np.nanmean(a[g0]), "diff_vs_cum_ctr_group0": d.mean(),
                     "ci_low": d.mean() - 1.96 * d.std() / np.sqrt(len(d)),
                     "ci_high": d.mean() + 1.96 * d.std() / np.sqrt(len(d)), "p_wilcoxon": p,
                     "AUC_all": np.nanmean(a), "ID_seed": flat_seed,
                     "passes_margin_and_p": bool(d.mean() >= MARGIN and p < 0.05)})
    t = pd.DataFrame(rows)
    # the rule: flat scores must pass with all three ID seeds
    t["kept"] = t["passes_margin_and_p"]
    for name in t["score"]:
        if "_flat" in name:
            stem = name.rsplit("_seed", 1)[0]
            t.loc[t["score"] == name, "kept"] = all(t.loc[t["score"] == f"{stem}_seed{s}", "passes_margin_and_p"].item()
                                                    for s in ID_SEEDS)
    t.loc[t["score"].isin(["cum_ctr", "M9", "nrms_cat_fresh_seed42"]), "kept"] = None
    t.to_csv(OUT / "S4_metrics.csv", index=False)
    b = pd.DataFrame(rows_b).set_index("score")
    b.loc["share of group-0 clicks"] = [float((band[(lab == 1) & g0_slot] == k).mean()) for k in range(len(BANDS))]
    b.to_csv(OUT / "S4_slot_auc_group0.csv")
    pd.set_option("display.width", 250)
    log("S4, empty histories (group 0) and all impressions:\n" + t.to_string(index=False, float_format="%.4f"))
    log("S4, slot AUC of clicked articles in group-0 impressions, by band:\n" + b.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
