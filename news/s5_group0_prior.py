"""
News doc 23, step S5: the pre-registered dev test of the nearest-vector prior P for readers with no history
(output/news/s5_group0_prior/preregistration.md). Three steps, in this order:

    check     recompute P on Nov 14 (val) with this code path and compare it with the S4 run of
              news/sid_group_prior.py (score all_nearest_20_vectors, output/news/analysis/sid/S4_metrics.csv):
              group-0 AUC, all-impression AUC, difference against cum_ctr and its Wilcoxon p must agree to 1e-12.
              Uses no dev data. Writes check.json and val_P.npy.
    score     only once the pre-registration's status is FROZEN and the file is committed unchanged: P for every
              dev slot (Nov 15), with the counts of Nov 9-14. The dev labels are dropped right after the file is
              read and never used. Writes dev_P.npy and score_info.json; refuses to overwrite.
    evaluate  reads the dev labels once: H1 (P - M1) and H2 (P - M9) on the dev impressions with an empty history,
              paired two-sided Wilcoxon, Bonferroni over the two (alpha 0.025, 97.5% intervals); untested extras:
              group-0 metrics, slot AUC by article band, overall metrics of M9 with its group-0 scores replaced.
              M1 and M9 are the final-test dev scores (output/news/final_test/dev_scores/). Refuses to run twice.

P (doc 23 sections 10-11, all settings as on val): (cum_clicks + 10 p_cum lift) / (cum_shows + 10); lift = the
similarity-weighted mean, over the 20 nearest reference articles by MiniLM vector (shown at least 50 times on the
labelled days, the candidate itself excluded), of (clicks + 10 p) / (expected clicks + 10 p), expected clicks from
the overall click rate of each showing's age bucket. Labelled days: Nov 9-13 for val, Nov 9-14 for dev.

Usage (repository root): python news/s5_group0_prior.py check|score|evaluate
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_eval as me                       # noqa: E402
import news_protocol as npr                  # noqa: E402
from sid_analysis import BANDS, M_ARTICLE, MIN_SHOWS_NEIGHBOUR, N_NEIGHBOURS, VEC, band_of, slot_auc  # noqa: E402

OUT = me.ROOT / "output" / "news" / "s5_group0_prior"
PREREG = OUT / "preregistration.md"
FEAT = me.ROOT / "output" / "news" / "features"
S4 = me.ROOT / "output" / "news" / "analysis" / "sid" / "S4_metrics.csv"
DEV_SCORES = me.ROOT / "output" / "news" / "final_test" / "dev_scores"
AGE_EDGES = [1, 6, 24, 48]                   # as news/sid_group_prior.py
ALPHA = 0.05 / 2
SIZE_BAR = 0.005
METRICS = ["AUC", "MRR", "nDCG@5", "nDCG@10"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prior_scores(labelled_imp, target, shows, clicks, cum_ctr, train):
    """P for every slot of `target`. labelled_imp: mask over train impressions whose labels P may use."""
    ids = np.array([int(s[1:]) for s in json.loads((VEC / "article_ids.json").read_text())])
    size = int(max(ids.max(), train.candidates.max(), train.history.max(),
                   target.candidates.max(), target.history.max())) + 1
    vec = np.load(VEC / "embeddings.npy").astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    pos_of = np.full(size, -1, np.int64)
    pos_of[ids] = np.arange(len(ids))

    bucket = np.digitize(np.load(FEAT / "age_hours_train.npy"), AGE_EDGES).astype(np.int8)
    bucket[np.load(FEAT / "older_than_log_train.npy").astype(bool)] = len(AGE_EDGES) + 1
    sm = np.repeat(labelled_imp, train.sizes)
    c, lb, b = train.candidates[sm], train.labels[sm].astype(np.float64), bucket[sm]
    rate_b = np.bincount(b, weights=lb, minlength=len(AGE_EDGES) + 2) / np.maximum(
        np.bincount(b, minlength=len(AGE_EDGES) + 2), 1)
    a_shows = np.bincount(c, minlength=size).astype(np.float64)
    a_clicks = np.bincount(c, weights=lb, minlength=size)
    a_exp = np.bincount(c, weights=rate_b[b], minlength=size)
    del c, lb, b, bucket, sm
    p = a_clicks.sum() / a_shows.sum()
    p_cum = float(np.nanmedian((cum_ctr * (shows + M_ARTICLE) - clicks) / M_ARTICLE))
    log(f"labelled impressions {int(labelled_imp.sum())}, click rate {p:.4f}, p_cum {p_cum:.4f}, rate by age bucket "
        + ", ".join(f"{r:.4f}" for r in rate_b))

    cand = target.candidates
    need = np.unique(cand)
    need = need[pos_of[need] >= 0]
    ref = np.flatnonzero(a_shows >= MIN_SHOWS_NEIGHBOUR)
    ref = ref[pos_of[ref] >= 0]
    index = faiss.IndexFlatIP(vec.shape[1])
    index.add(vec[pos_of[ref]])
    sim, nb = index.search(vec[pos_of[need]], N_NEIGHBOURS + 1)
    nb_id = ref[nb]
    self_hit = nb_id == need[:, None]
    sim = np.where(self_hit, 0.0, np.maximum(sim, 0.0))
    sim[~self_hit.any(axis=1), -1] = 0.0                      # exactly N_NEIGHBOURS non-self neighbours
    nb_lift = (a_clicks[nb_id] + M_ARTICLE * p) / (a_exp[nb_id] + M_ARTICLE * p)
    lift = np.ones(size)
    lift[need] = (sim * nb_lift).sum(1) / np.maximum(sim.sum(1), 1e-9)
    log(f"{len(ref)} reference articles; {len(need)} target articles with a vector")
    info = {"labelled_impressions": int(labelled_imp.sum()), "click_rate": p, "p_cum": p_cum,
            "rate_by_age_bucket": rate_b.tolist(), "reference_articles": int(len(ref)),
            "target_articles_with_vector": int(len(need)),
            "target_slots_without_vector": int((pos_of[cand] < 0).sum())}
    return (clicks + M_ARTICLE * p_cum * lift[cand]) / (shows + M_ARTICLE), info


def split_features(split, slot_mask=None):
    out = []
    for n in ("cum_shows", "cum_clicks", "cum_ctr"):
        v = np.load(FEAT / f"{n}_{split}.npy")
        out.append((v if slot_mask is None else v[slot_mask]).astype(np.float64))
    return out


def ci(d, level):
    z = norm.ppf(1 - (1 - level) / 2)
    h = z * d.std() / np.sqrt(len(d))
    return d.mean() - h, d.mean() + h


def check():
    OUT.mkdir(parents=True, exist_ok=True)
    train = me.load_impressions("train")
    vmask = npr.val_mask(train)
    vslot = np.repeat(vmask, train.sizes)
    val = npr.subset(train, vmask, "val")
    shows, clicks, cum_ctr = split_features("train", vslot)
    del vslot
    P, info = prior_scores(~vmask, val, shows, clicks, cum_ctr, train)
    del train
    np.save(OUT / "val_P.npy", P)
    auc = me.per_impression_metrics(val, P)["AUC"]
    base = me.per_impression_metrics(val, cum_ctr)["AUC"]
    g0 = npr.history_group(np.diff(val.history_offsets)) == "0"
    d = (np.asarray(auc) - np.asarray(base))[g0]
    d = d[~np.isnan(d)]
    now = {"AUC_group0": float(np.nanmean(np.asarray(auc)[g0])), "AUC_all": float(np.nanmean(auc)),
           "diff_vs_cum_ctr_group0": float(d.mean()), "p_wilcoxon": float(wilcoxon(d).pvalue)}
    s4 = pd.read_csv(S4).set_index("score").loc["all_nearest_20_vectors"]
    diffs = {k: abs(v - float(s4[k])) for k, v in now.items()}
    ok = all(v <= 1e-12 for v in diffs.values())
    report = {"passed": ok, "this_run": now, "S4_stored": {k: float(s4[k]) for k in now}, "abs_diff": diffs,
              "prior": info, "val_group0_impressions": int(g0.sum())}
    (OUT / "check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(json.dumps(report, indent=2))
    if not ok:
        sys.exit("check FAILED: P on val does not reproduce S4")


def frozen_or_exit():
    status = [l for l in PREREG.read_text(encoding="utf-8").splitlines() if l.startswith("**Status:")]
    if not status or "FROZEN" not in status[0] or "DRAFT" in status[0]:
        sys.exit(f"pre-registration is not frozen ({status[0] if status else 'no status line'}); dev is not used")
    rel = PREREG.relative_to(me.ROOT).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=me.ROOT, capture_output=True).returncode
    changed = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=me.ROOT).returncode
    if tracked != 0 or changed != 0:
        sys.exit("pre-registration is not committed, or changed since the commit; dev is not used")
    if not json.loads((OUT / "check.json").read_text(encoding="utf-8"))["passed"]:
        sys.exit("the val check has not passed")
    return hashlib.sha256(PREREG.read_bytes()).hexdigest()


def score():
    digest = frozen_or_exit()
    if (OUT / "dev_P.npy").exists():
        sys.exit("dev_P.npy exists; not overwritten")
    start = time.time()
    train = me.load_impressions("train")
    dev = me.load_impressions("dev")
    dev.labels = None                                      # never used by the score step
    shows, clicks, cum_ctr = split_features("dev")
    assert len(shows) == dev.n_candidates
    P, info = prior_scores(np.ones(train.n_impressions, bool), dev, shows, clicks, cum_ctr, train)
    assert np.isfinite(P).all()
    np.save(OUT / "dev_P.npy", P)
    info.update({"split": "dev", "impressions": int(dev.n_impressions), "slots": int(dev.n_candidates),
                 "preregistration_sha256": digest, "minutes": round((time.time() - start) / 60, 1),
                 "note": "scores only; the dev labels were dropped after reading the file and nothing was evaluated"})
    (OUT / "score_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(json.dumps(info, indent=2))


def evaluate():
    frozen_or_exit()
    if (OUT / "hypotheses.csv").exists():
        sys.exit("hypotheses.csv exists; the evaluation is run once")
    dev = me.load_impressions("dev")
    P = np.load(OUT / "dev_P.npy")
    M1 = np.load(DEV_SCORES / "M1.npy").astype(np.float64)
    M9 = np.load(DEV_SCORES / "M9.npy").astype(np.float64)
    shows, clicks, cum_ctr = split_features("dev")
    assert len(P) == len(M1) == len(M9) == dev.n_candidates
    log(f"M1 dev scores against cum_ctr_dev: max |diff| {float(np.nanmax(np.abs(M1 - cum_ctr))):.3g}")
    g0 = npr.history_group(np.diff(dev.history_offsets)) == "0"
    g0_slot = np.repeat(g0, dev.sizes)
    log(f"dev: {dev.n_impressions} impressions, {int(g0.sum())} with an empty history")

    per = {n: pd.DataFrame({m: np.asarray(me.per_impression_metrics(dev, s)[m]) for m in METRICS})
           for n, s in (("P", P), ("M1", M1), ("M9", M9))}
    rows = []
    for h, other in (("H1", "M1"), ("H2", "M9")):
        d = (per["P"]["AUC"] - per[other]["AUC"]).to_numpy()[g0]
        d = d[~np.isnan(d)]
        lo, hi = ci(d, 1 - ALPHA)
        p = float(wilcoxon(d).pvalue)
        rows.append({"hypothesis": h, "comparison": f"P - {other}", "impressions": len(d), "AUC_diff": d.mean(),
                     "interval_97.5_low": lo, "interval_97.5_high": hi, "p_wilcoxon": p,
                     "confirmed": bool(p < ALPHA and lo > 0), "reaches_size_bar_0.005": bool(d.mean() >= SIZE_BAR)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "hypotheses.csv", index=False)

    g = pd.DataFrame({n: f[g0].mean() for n, f in per.items()}).T
    g.to_csv(OUT / "metrics_group0.csv")

    lab = dev.labels.astype(np.int8)
    imp = np.repeat(np.arange(dev.n_impressions), dev.sizes)
    band = band_of(shows, clicks)
    cb = band[(lab == 1) & g0_slot]
    rows_b = []
    for n, s in (("P", P), ("M1", M1), ("M9", M9)):
        sa = slot_auc(imp, s, lab, g0_slot)
        rows_b.append({"score": n, **{bn: float(np.nanmean(sa[cb == k])) for k, bn in enumerate(BANDS)}})
    b = pd.DataFrame(rows_b).set_index("score")
    b.loc["share of group-0 clicks"] = [float((cb == k).mean()) for k in range(len(BANDS))]
    b.to_csv(OUT / "slot_auc_by_band.csv")

    rows_o = []
    for n, s in (("M9", M9), ("M9, group 0 -> M1", np.where(g0_slot, M1, M9)),
                 ("M9, group 0 -> P", np.where(g0_slot, P, M9))):
        f = me.per_impression_metrics(dev, s)
        rows_o.append({"score": n, **{m: float(np.nanmean(f[m])) for m in METRICS}})
    o = pd.DataFrame(rows_o)
    o.to_csv(OUT / "overall_switch.csv", index=False)

    pd.set_option("display.width", 250)
    log("hypotheses (dev, empty histories; Bonferroni alpha 0.025):\n" + t.to_string(index=False, float_format="%.4g"))
    log("group-0 metrics:\n" + g.to_string(float_format="%.4f"))
    log("slot AUC of clicked articles in group-0 impressions, by band:\n" + b.to_string(float_format="%.4f"))
    log("overall (untested):\n" + o.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    {"check": check, "score": score, "evaluate": evaluate}[sys.argv[1]]()
