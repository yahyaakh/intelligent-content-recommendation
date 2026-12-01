"""
Where could semantic IDs help on MIND? A read-only analysis on the validation day (Nov 14), before any semantic-ID
model is built (doc 23 of the news study). Nothing here is trained on Nov 14 labels; group statistics come from
the fit days (Nov 9-13) only, as cum_ctr does.

    Groupings      the article's MIND category and subcategory (human-made two-level IDs), and flat k-means clusters
                   of the MiniLM article vectors (title + abstract + entities; output/minilm_title_abstract_entities_all)
                   with k = 64, 256, 1024, 4096 (faiss, seed 42), fitted on the articles of the train split. A random
                   assignment with k = 1024 is the chance reference. The movie study found flat clusters at least as
                   good as the residual hierarchy (movie doc 33), so this analysis uses flat clusters.
    A  structure   how many groups have click data, and how well a group's click rate (leave the article itself out)
                   predicts an article's own click rate on the fit days (articles with at least 200 showings).
    B  coverage    for Nov 14 candidate slots by how much the article itself has been seen (doc 07 bands), the share
                   whose group has clicks on the fit days: what a new article could inherit.
    C  cold prior  cum_ctr pulls an article's click rate towards the overall rate with 10 fake showings. Here the
                   prior is the group's click rate instead (same formula, same 10 showings), and as a "raw vector"
                   reference the similarity-weighted click rate of the 20 nearest fit-day articles. Scored as
                   single-feature rankers on all Nov 14 impressions (MIND metrics), and per band as the slot AUC of
                   the clicked articles (share of the impression's non-clicked candidates ranked below, ties half).
                   M9 (the three-level stack) is scored the same way, to show where it is weak.
    D  reader      on 50,000 random Nov 14 impressions (seed 42): click rate of candidates whose group matches a group
                   in the reader's MIND history or in the reader's clicks earlier in the logged week, against the rest.

Outputs: output/news/analysis/sid/ (tables as csv, the cluster assignments as npy). Usage (repository root):
    python news/sid_analysis.py
"""
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_eval as me                  # noqa: E402
import news_protocol as npr             # noqa: E402
from llm_labels import read_articles    # noqa: E402

OUT = me.ROOT / "output" / "news" / "analysis" / "sid"
VEC = me.ROOT / "output" / "minilm_title_abstract_entities_all"
M9_SCORES = me.ROOT / "output" / "news" / "stack_day" / "level2_noarticle" / "level3" / "mean_d14.npy"
SEED = 42
KS = (64, 256, 1024, 4096)
M_ARTICLE = 10        # fake showings in cum_ctr (popularity_features.SMOOTHING)
M_GROUP = 100         # fake showings when a group's click rate is pulled towards the overall rate
N_NEIGHBOURS = 20
MIN_SHOWS_NEIGHBOUR = 50
N_READER = 50_000
BANDS = ["never seen", "shown, never clicked", "1-4 clicks", "5-19 clicks", "20+ clicks"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def band_of(shows, clicks):
    """Doc 07 bands from the article's own earlier-day counts."""
    return np.select([shows <= 0, clicks <= 0, clicks <= 4, clicks <= 19], [0, 1, 2, 3], 4).astype(np.int8)


def groupings(train):
    """dict name -> int array indexed by the int article id (-1 = no group)."""
    ids = np.array([int(s[1:]) for s in json.loads((VEC / "article_ids.json").read_text())])
    vec = np.load(VEC / "embeddings.npy").astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    size = int(max(ids.max(), train.candidates.max(), train.history.max())) + 1
    in_train = np.zeros(size, bool)
    in_train[train.candidates] = True
    in_train[train.history] = True
    fit = in_train[ids]
    log(f"vectors: {len(ids)}, of which {int(fit.sum())} articles of the train split (k-means fitted on these)")
    out = {}
    arts = read_articles({me.news_key(i) for i in ids})
    for name, field in (("category", "category"), ("subcategory", "subcategory")):
        labels = pd.Series([arts.get(me.news_key(i), {}).get(field, "") for i in ids])
        codes = pd.factorize(labels)[0]
        g = np.full(size, -1, np.int32)
        g[ids] = codes
        out[name] = g
        log(f"{name}: {labels.nunique()} groups")
    for k in KS:
        km = faiss.Kmeans(vec.shape[1], k, niter=25, nredo=1, seed=SEED, spherical=True, verbose=False)
        km.train(vec[fit])
        _, a = km.index.search(vec, 1)
        g = np.full(size, -1, np.int32)
        g[ids] = a[:, 0]
        out[f"kmeans_{k}"] = g
        np.save(OUT / f"kmeans_{k}_assignment.npy", np.stack([ids, a[:, 0]]))
        log(f"kmeans {k}: done")
    g = np.full(size, -1, np.int32)
    g[ids] = np.random.default_rng(SEED).integers(0, 1024, len(ids))
    out["random_1024"] = g
    return out, ids, vec, size


def slot_auc(imp, score, label, keep):
    """For every clicked slot: share of the same impression's non-clicked slots scored lower (ties count half).
    imp: impression index per slot (non-decreasing). Returns the values for clicked slots with keep True."""
    _, dense = np.unique(score, return_inverse=True)
    r = np.int64(dense.max()) + 2
    key = imp.astype(np.int64) * r + dense.astype(np.int64)
    neg = np.sort(key[label == 0])
    pos = (label == 1) & keep
    k, base = key[pos], imp[pos].astype(np.int64) * r
    below = np.searchsorted(neg, k, "left") - np.searchsorted(neg, base, "left")
    equal = np.searchsorted(neg, k, "right") - np.searchsorted(neg, k, "left")
    n_neg = np.searchsorted(neg, base + r - 1, "right") - np.searchsorted(neg, base, "left")
    with np.errstate(invalid="ignore", divide="ignore"):
        return (below + 0.5 * equal) / n_neg


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = me.load_impressions("train")
    vmask = npr.val_mask(train)
    groups, ids, vec, size = groupings(train)

    # fit-day (Nov 9-13) showings and clicks per article
    fslot = np.repeat(~vmask, train.sizes)
    fc, fl = train.candidates[fslot], train.labels[fslot].astype(np.float64)
    a_shows = np.bincount(fc, minlength=size).astype(np.float64)
    a_clicks = np.bincount(fc, weights=fl, minlength=size)
    del fc, fl
    p = a_clicks.sum() / a_shows.sum()
    log(f"fit days: {int(a_shows.sum())} showings, click rate {p:.4f}")

    # Nov 14 slots
    val = npr.subset(train, vmask, "val")
    vslot = np.repeat(vmask, train.sizes)
    feat = {n: np.load(me.ROOT / "output" / "news" / "features" / f"{n}_train.npy")[vslot]
            for n in ("cum_clicks", "cum_shows", "cum_ctr")}
    del vslot
    cand, lab = val.candidates, val.labels.astype(np.int8)
    imp = np.repeat(np.arange(val.n_impressions), val.sizes)
    band = band_of(feat["cum_shows"], feat["cum_clicks"])
    p_cum = float(np.nanmedian((feat["cum_ctr"] * (feat["cum_shows"] + M_ARTICLE) - feat["cum_clicks"]) / M_ARTICLE))
    log(f"Nov 14: {val.n_impressions} impressions, {len(cand)} slots; prior of cum_ctr {p_cum:.4f}")

    # ---------------- A: structure
    rows_a, priors = [], {}
    strong = a_shows >= 200
    for name, g in groups.items():
        ok = g >= 0
        n_g = int(g.max()) + 1
        gs = np.bincount(g[ok], weights=a_shows[ok], minlength=n_g)
        gc = np.bincount(g[ok], weights=a_clicks[ok], minlength=n_g)
        art = np.flatnonzero(strong & ok)
        loo = (gc[g[art]] - a_clicks[art] + M_GROUP * p) / (gs[g[art]] - a_shows[art] + M_GROUP)
        own = a_clicks[art] / a_shows[art]
        w = a_shows[art]
        mo, ml = np.average(own, weights=w), np.average(loo, weights=w)
        r = np.average((own - mo) * (loo - ml), weights=w) / np.sqrt(
            np.average((own - mo) ** 2, weights=w) * np.average((loo - ml) ** 2, weights=w))
        rows_a.append({"grouping": name, "groups": n_g, "groups_with_clicks": int((gc > 0).sum()),
                       "median_articles_per_group": float(np.median(np.bincount(g[ids][g[ids] >= 0]))),
                       "articles_200plus_shows": len(art), "weighted_r_own_vs_group_ctr": r})
        # the group prior for every article id, the article itself left out
        prior = (gc[np.maximum(g, 0)] - a_clicks + M_GROUP * p) / (gs[np.maximum(g, 0)] - a_shows + M_GROUP)
        prior[~ok] = p
        priors[name] = (prior, gs[np.maximum(g, 0)] - a_shows, gc[np.maximum(g, 0)] - a_clicks)
    pd.DataFrame(rows_a).to_csv(OUT / "A_structure.csv", index=False)
    log("A:\n" + pd.DataFrame(rows_a).to_string(index=False, float_format="%.3f"))

    # nearest fit-day articles: the raw-vector reference
    pos_of = np.full(size, -1, np.int64)
    pos_of[ids] = np.arange(len(ids))
    ref = np.flatnonzero(a_shows >= MIN_SHOWS_NEIGHBOUR)
    ref = ref[pos_of[ref] >= 0]
    index = faiss.IndexFlatIP(vec.shape[1])
    index.add(vec[pos_of[ref]])
    need = np.unique(cand)
    need = need[pos_of[need] >= 0]
    sim, nb = index.search(vec[pos_of[need]], N_NEIGHBOURS + 1)
    nb_id = ref[nb]
    self_hit = nb_id == need[:, None]
    sim = np.where(self_hit, 0.0, np.maximum(sim, 0.0))
    nb_ctr = (a_clicks[nb_id] + M_ARTICLE * p) / (a_shows[nb_id] + M_ARTICLE)
    drop_last = ~self_hit.any(axis=1)                         # keep exactly N_NEIGHBOURS non-self neighbours
    sim[drop_last, -1] = 0.0
    knn = np.full(size, p)
    knn[need] = (sim * nb_ctr).sum(1) / np.maximum(sim.sum(1), 1e-9)
    priors["nearest_20_vectors"] = (knn, None, None)
    log(f"nearest-neighbour prior: {len(need)} Nov 14 articles, {len(ref)} reference articles")

    # ---------------- B: coverage of Nov 14 slots by band
    rows_b = []
    for name, (prior, gshows, gclicks) in priors.items():
        if gshows is None:
            continue
        has = gclicks[cand] > 0
        for b, bn in enumerate(BANDS):
            m = band == b
            rows_b.append({"grouping": name, "band": bn, "share_of_slots": m.mean(), "share_of_clicks": lab[m].sum() / lab.sum(),
                           "group_has_clicks_slots": has[m].mean(), "group_has_clicks_clicked": has[m & (lab == 1)].mean(),
                           "median_group_shows": float(np.median(gshows[cand[m]]))})
    pd.DataFrame(rows_b).to_csv(OUT / "B_coverage.csv", index=False)
    log("B:\n" + pd.DataFrame(rows_b).to_string(index=False, float_format="%.3f"))

    # ---------------- C: the group as the cold prior of cum_ctr
    scores = {"cum_ctr": feat["cum_ctr"].astype(np.float64)}
    for name, (prior, _, _) in priors.items():
        scores[f"prior_{name}"] = (feat["cum_clicks"] + M_ARTICLE * prior[cand]) / (feat["cum_shows"] + M_ARTICLE)
        if name in ("subcategory", "kmeans_1024", "nearest_20_vectors"):
            scores[f"alone_{name}"] = prior[cand]
    m9 = np.load(M9_SCORES).astype(np.float64)
    assert len(m9) == len(cand)
    scores["M9"] = m9
    hist_group = npr.history_group(np.diff(val.history_offsets))
    rows_c, rows_cb = [], []
    for name, s in scores.items():
        per = me.per_impression_metrics(val, s)
        frame = pd.DataFrame({k: per[k] for k in ("AUC", "nDCG@10")})
        frame["group"] = hist_group
        row = {"score": name, "AUC": frame["AUC"].mean(), "nDCG@10": frame["nDCG@10"].mean()}
        row.update({f"AUC_{g}": v for g, v in frame.groupby("group")["AUC"].mean().items()})
        rows_c.append(row)
        sa = slot_auc(imp, s, lab, np.ones(len(lab), bool))
        clicked_band = band[lab == 1]
        rows_cb.append({"score": name, **{bn: float(np.nanmean(sa[clicked_band == b])) for b, bn in enumerate(BANDS)},
                        "all clicks": float(np.nanmean(sa))})
        log(f"C: {name} done")
    pd.DataFrame(rows_c).to_csv(OUT / "C_cold_prior_metrics.csv", index=False)
    pd.DataFrame(rows_cb).to_csv(OUT / "C_cold_prior_slot_auc_by_band.csv", index=False)
    log("C, MIND metrics on all Nov 14 impressions:\n" + pd.DataFrame(rows_c).to_string(index=False, float_format="%.4f"))
    log("C, slot AUC of clicked articles by band:\n" + pd.DataFrame(rows_cb).to_string(index=False, float_format="%.4f"))

    # ---------------- D: the reader's groups
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(val.n_impressions, N_READER, replace=False))
    sub = npr.subset(val, np.isin(np.arange(val.n_impressions), pick), "val_sid_reader")
    hit = train.labels.astype(bool)
    u_all, t_all = np.repeat(train.users, train.sizes)[hit], np.repeat(train.times, train.sizes)[hit]
    n_all = train.candidates[hit]
    o = np.lexsort((t_all, u_all))
    u_all, t_all, n_all = u_all[o], t_all[o], n_all[o]
    week = []
    for u, t in zip(sub.users, sub.times):
        a, b = np.searchsorted(u_all, u, "left"), np.searchsorted(u_all, u, "right")
        week.append(n_all[a:b][t_all[a:b] < t])
    rows_d = []
    for name, g in groups.items():
        m_hist, m_week, has_hist, has_week = [], [], [], []
        for i in range(sub.n_impressions):
            cg = g[sub.candidates_of(i)]
            hg, wg = set(g[sub.history_of(i)].tolist()) - {-1}, set(g[week[i]].tolist()) - {-1}
            m_hist.append(np.isin(cg, list(hg)) & (cg >= 0))
            m_week.append(np.isin(cg, list(wg)) & (cg >= 0))
            has_hist.append(np.full(len(cg), bool(hg)))
            has_week.append(np.full(len(cg), bool(wg)))
        y = sub.labels.astype(bool)
        for src, mm, hh in (("history", m_hist, has_hist), ("in-week clicks", m_week, has_week)):
            mm, hh = np.concatenate(mm), np.concatenate(hh)
            rows_d.append({"grouping": name, "source": src, "slots_with_source": hh.mean(),
                           "match_share_slots": mm[hh].mean(), "match_share_clicks": mm[hh & y].mean(),
                           "ctr_match": y[hh & mm].mean(), "ctr_no_match": y[hh & ~mm].mean(),
                           "lift": y[hh & mm].mean() / y[hh & ~mm].mean()})
        log(f"D: {name} done")
    pd.DataFrame(rows_d).to_csv(OUT / "D_reader_groups.csv", index=False)
    log("D:\n" + pd.DataFrame(rows_d).to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
