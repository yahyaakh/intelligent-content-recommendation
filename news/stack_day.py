'''
Stacking by day (doc 18). The user-split stack of doc 17 / stack_level2.py leaked: level 2, trained and tested on
the same day (Nov 14), learned which articles were clicked that day from other users (val AUC 0.746 for the MLP
stacker, +0.058 over popularity for empty histories). Here every level is trained on an earlier day than it is
tested on, as it would be used (level 2 trained on Nov 14, applied to Nov 15):

    level 1   the ten models of doc 17, refit on Nov 9-12 only; each scores Nov 13 and Nov 14
    level 2   trained on Nov 13 (10% of its users held out for early stopping), tested on Nov 14
    level 3   equal mean of the level-2 scores on Nov 14

No Nov 14 label is used to fit or tune anything. All settings are those of doc 17 / stack_level2.py, fixed in
advance. The neural level-1 models are trained by `nrms_user.py stackday` (fixed 3 epochs, the last one used).

Command line (repository root):
    python news/stack_day.py features
    python news/stack_day.py level1 <model>   # pop content lgbm15 lgbm_mono nrms_catfresh nrms_base
                                              # xgb_rank lgbm_binary mlp logreg
    python news/stack_day.py summary1
    python news/stack_day.py level2 <xgb_rank|xgb_over_nn|mlp_list>
    python news/stack_day.py level3

Output: output/news/stack_day/; Nov 14 results via mind_eval (split val) as sd_l1_<model>, sd_l2_<model>,
sd_l3_mean.
'''
import json
import sys
import time

import numpy as np
import pandas as pd

import mind_eval as me
import news_protocol as npr
import lgbm_val as lv
import stack_level1 as s1
from ensemble_val import standardise
from hybrid_e import group_means

SD = me.ROOT / "output" / "news" / "stack_day"
FEATD, L1D, L2D, L3D = SD / "features", SD / "level1", SD / "level2", SD / "level3"
FEATURES = me.ROOT / "output" / "news" / "features"
NRMS_SD = me.ROOT / "output" / "news" / "nrms_user" / "stackday"
FIT_END = np.datetime64("2019-11-13")
DAYS = {"d13": np.datetime64("2019-11-13"), "d14": np.datetime64("2019-11-14")}
SEED = 42
L1_MODELS = s1.MODELS
L2_MODELS = ["xgb_rank", "xgb_over_nn", "mlp_list"]
L2_INPUTS = [f"z_{m}" for m in L1_MODELS] + ["z_mean", "z_sd", "log_history_len", "log_impression_size",
                                              "cum_ctr", "age_hours", "category"]


def load_days():
    """Impressions of Nov 13 (split name d13) and Nov 14 (split name val: the same impressions, in the same order,
    as the val split), and the masks needed to find their rows."""
    train = me.load_impressions("train")
    day = train.times.astype("datetime64[D]")
    m13, m14 = day == DAYS["d13"], day == DAYS["d14"]
    assert np.array_equal(m14, npr.val_mask(train))
    out = {"d13": npr.subset(train, m13, "d13"), "d14": npr.subset(train, m14, "val")}
    fit13 = npr.fit_mask(train)                                     # Nov 9-13: the rows of the doc 04 feature cache
    info = {"sizes": train.sizes, "fit13": fit13, "fit12": train.times < FIT_END, "m13": m13, "m14": m14,
            "users": train.users}
    return train, out, info


def slots(info, mask):
    return np.repeat(mask, info["sizes"])


# ---------------------------------------------------------------------------------------------------- features
def build_features():
    """Doc 17's 17 numeric features + category for: a 20% sample of the Nov 9-12 impressions (10% of it held out
    for early stopping), all of Nov 13 and all of Nov 14."""
    train, days, info = load_days()
    sizes = info["sizes"]
    cat_all = lv.load_categories()[train.candidates] + 1
    labels_all = train.labels
    del train, days
    fit13 = info["fit13"]
    cache_imp = np.flatnonzero(fit13)                                   # impressions of the cache, in order
    cache_sizes = sizes[fit13]
    in12 = info["fit12"][cache_imp]
    rng = np.random.default_rng(SEED)
    cand = np.flatnonzero(in12)
    pick = np.zeros(len(cache_imp), dtype=bool)
    pick[rng.choice(cand, int(s1.SAMPLE_SHARE * len(cand)), replace=False)] = True
    hold_imp = np.zeros(len(cache_imp), dtype=bool)
    picked = np.flatnonzero(pick)
    hold_imp[rng.choice(picked, int(s1.HOLDOUT_SHARE * len(picked)), replace=False)] = True
    cache_slot = np.flatnonzero(slots(info, fit13))                     # global slot of each cache row
    parts = {"fit": np.flatnonzero(np.repeat(pick, cache_sizes)),
             "d13": np.flatnonzero(np.repeat(info["m13"][cache_imp], cache_sizes)),
             "d14": None}
    FEATD.mkdir(parents=True, exist_ok=True)
    minilm = np.load(lv.TRAIN_CACHE / "X_train.npy", mmap_mode="r")
    for part, local in parts.items():
        glob = np.flatnonzero(slots(info, info["m14"])) if part == "d14" else cache_slot[local]
        X = np.empty((len(glob), len(s1.NUMERIC)), dtype=np.float32)
        X[:, :5] = np.load(lv.OUT / "minilm5_val.npy") if part == "d14" else minilm[local]
        for j, name in enumerate(lv.POP_FEATURES + s1.EXTRA, start=5):
            X[:, j] = np.load(FEATURES / f"{name}_train.npy", mmap_mode="r")[glob]
        np.save(FEATD / f"X_{part}.npy", X)
        np.save(FEATD / f"cat_{part}.npy", cat_all[glob].astype(np.int16))
        np.save(FEATD / f"y_{part}.npy", labels_all[glob].astype(np.int8))
        print(f"{part}: {X.shape}", flush=True)
        del X
    np.save(FEATD / "fit_sizes.npy", cache_sizes[pick])
    np.save(FEATD / "fit_holdout_imp.npy", hold_imp[pick])
    np.save(FEATD / "fit_holdout_row.npy", np.repeat(hold_imp, cache_sizes)[parts["fit"]])
    meta = {"fit": "20% of Nov 9-12 impressions", "seed": SEED, "fit_impressions": int(pick.sum()),
            "holdout_impressions": int(hold_imp.sum()), "fit_rows": int(len(parts["fit"])),
            "d13_rows": int(len(parts["d13"]))}
    (FEATD / "info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


# ---------------------------------------------------------------------------------------------------- level 1
def lgbm_full(name):
    """lgbm15 (M4 settings, 15 features) or lgbm_mono (M6: 5 MiniLM + monotone cum_ctr) on ALL Nov 9-12 rows."""
    import lightgbm as lgb
    from lgbm_newuser import PARAMS
    train, days, info = load_days()
    del train
    pop_names = lv.POP_FEATURES if name == "lgbm15" else ["cum_ctr"]
    fit13 = info["fit13"]
    cache_imp = np.flatnonzero(fit13)
    cache_sizes = info["sizes"][fit13]
    in12 = info["fit12"][cache_imp]
    local = np.flatnonzero(np.repeat(in12, cache_sizes))
    glob = np.flatnonzero(slots(info, fit13))[local]
    labels = np.load(lv.TRAIN_CACHE / "y_train.npy")[local]
    minilm = np.load(lv.TRAIN_CACHE / "X_train.npy", mmap_mode="r")
    pops = [np.load(FEATURES / f"{n}_train.npy", mmap_mode="r") for n in pop_names]

    class Rows(lgb.Sequence):
        batch_size = 1_000_000

        def __len__(self):
            return len(local)

        def __getitem__(self, key):
            if isinstance(key, (int, np.integer)):
                key = slice(key, key + 1)
                return self[key][0]
            return np.hstack([np.asarray(minilm[local[key]], dtype=np.float32),
                              np.column_stack([p[glob[key]] for p in pops]).astype(np.float32)]).astype(np.float64)

    params = dict(PARAMS)
    if name == "lgbm_mono":
        params["monotone_constraints"] = [0] * len(lv.MINILM_FEATURES) + [1]
    names = lv.MINILM_FEATURES + pop_names
    data = lgb.Dataset(Rows(), label=labels, group=cache_sizes[in12], feature_name=names, free_raw_data=True)
    booster = lgb.train(params, data)
    del data, labels
    out = {}
    m13_local = np.flatnonzero(np.repeat(info["m13"][cache_imp], cache_sizes))
    g13 = np.flatnonzero(slots(info, fit13))[m13_local]
    X13 = np.hstack([np.asarray(minilm[m13_local], dtype=np.float32),
                     np.column_stack([p[g13] for p in pops]).astype(np.float32)])
    out["d13"] = booster.predict(X13)
    del X13
    g14 = np.flatnonzero(slots(info, info["m14"]))
    X14 = np.hstack([np.load(lv.OUT / "minilm5_val.npy"), np.column_stack([p[g14] for p in pops]).astype(np.float32)])
    out["d14"] = booster.predict(X14)
    (L1D / name).mkdir(parents=True, exist_ok=True)
    booster.save_model(str(L1D / name / "model.txt"))
    return out, {"params": params, "features": names, "rows": int(len(local)), "fit": "all Nov 9-12 impressions"}


def level1(name):
    folder = L1D / name
    if (folder / "info.json").exists():
        sys.exit(f"{name}: {folder / 'info.json'} exists; not overwritten")
    start = time.time()
    _, days, info = load_days()
    if name in ("pop", "content"):
        f = {"pop": "cum_ctr", "content": "content_mean"}[name]
        raw = np.load(FEATURES / f"{f}_train.npy", mmap_mode="r")
        out = {k: raw[slots(info, info["m13" if k == "d13" else "m14"])].astype(np.float64) for k in DAYS}
        meta = {"feature": f, "fit": "no training"}
    elif name in ("lgbm15", "lgbm_mono"):
        out, meta = lgbm_full(name)
    elif name in ("nrms_catfresh", "nrms_base"):
        variant, seeds = ("pop_pos_neg8_cscale_cat_fresh", (42, 1, 2)) if name == "nrms_catfresh" else ("base", (42,))
        out = {}
        for k in DAYS:
            runs = [np.load(NRMS_SD / variant / f"seed{s}" / f"scores_{k}.npy").astype(np.float64) for s in seeds]
            out[k] = np.mean([standardise(days[k], r) for r in runs], axis=0) if len(runs) > 1 else runs[0]
        meta = {"variant": variant, "seeds": list(seeds), "fit": "Nov 9-12, 3 epochs (nrms_user.py stackday)"}
    else:
        trainer = {"xgb_rank": s1.train_xgb_rank, "lgbm_binary": s1.train_lgbm_binary,
                   "mlp": lambda **kw: s1.train_torch([256, 128], feat=kw["feat"], parts=kw["parts"]),
                   "logreg": lambda **kw: s1.train_torch([], feat=kw["feat"], parts=kw["parts"])}[name]
        kwargs = {"feat": FEATD, "parts": tuple(DAYS)}
        if name in ("xgb_rank", "lgbm_binary"):
            kwargs["out_dir"] = folder
        out, meta = trainer(**kwargs)
        meta["fit"] = "20% of Nov 9-12 impressions (10% of them for early stopping)"
    folder.mkdir(parents=True, exist_ok=True)
    for k in DAYS:
        s = np.asarray(out[k], dtype=np.float64)
        assert len(s) == days[k].n_candidates and np.isfinite(s).all(), (name, k)
        np.save(folder / f"scores_{k}.npy", s.astype(np.float32))
        meta[f"{k}_metrics"] = me.evaluate(days[k], s, save=False, verbose=False)
    meta["val_run"] = me.evaluate(days["d14"], np.load(folder / "scores_d14.npy").astype(np.float64),
                                  name=f"sd_l1_{name}", notes=f"stack by day, level 1: {name}, fit {meta['fit']} (doc 18)")
    meta["minutes"] = round((time.time() - start) / 60, 1)
    (folder / "info.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"{name}: Nov 13 AUC {meta['d13_metrics']['AUC']:.4f}, Nov 14 AUC {meta['d14_metrics']['AUC']:.4f} "
          f"nDCG@10 {meta['d14_metrics']['nDCG@10']:.4f} ({meta['minutes']} min)", flush=True)


def summary1():
    _, days, _ = load_days()
    rows, z = [], {}
    for m in L1_MODELS:
        p = L1D / m / "scores_d14.npy"
        if not p.exists():
            continue
        s = np.load(p).astype(np.float64)
        t = group_means(days["d14"], s)
        rows.append({"model": m, **{f"AUC {g}": t.loc[g, "AUC"] for g in t.index}, "nDCG@10 all": t.loc["all", "nDCG@10"]})
        z[m] = standardise(days["d14"], s).astype(np.float32)
    frame = pd.DataFrame(rows)
    frame.to_csv(L1D / "summary_d14.csv", index=False)
    print(frame.round(4).to_string(index=False))
    corr = pd.DataFrame(np.corrcoef(np.vstack(list(z.values()))), index=list(z), columns=list(z))
    corr.to_csv(L1D / "correlation_d14.csv")
    print(corr.round(2).to_string())


# ---------------------------------------------------------------------------------------------------- level 2
def l2_inputs(day, data):
    path = L2D / f"inputs_{day}.npy"
    if path.exists():
        return np.load(path)
    X = np.empty((data.n_candidates, len(L2_INPUTS)), dtype=np.float32)
    for j, m in enumerate(L1_MODELS):
        X[:, j] = standardise(data, np.load(L1D / m / f"scores_{day}.npy").astype(np.float64))
    z = X[:, :len(L1_MODELS)]
    X[:, L2_INPUTS.index("z_mean")] = z.mean(axis=1)
    X[:, L2_INPUTS.index("z_sd")] = z.std(axis=1)
    X[:, L2_INPUTS.index("log_history_len")] = np.repeat(np.log1p(np.diff(data.history_offsets)), data.sizes)
    X[:, L2_INPUTS.index("log_impression_size")] = np.repeat(np.log(data.sizes), data.sizes)
    raw = np.load(FEATD / f"X_{day}.npy", mmap_mode="r")
    X[:, L2_INPUTS.index("cum_ctr")] = raw[:, s1.NUMERIC.index("cum_ctr")]
    X[:, L2_INPUTS.index("age_hours")] = raw[:, s1.NUMERIC.index("age_hours")]
    X[:, L2_INPUTS.index("category")] = np.load(FEATD / f"cat_{day}.npy")
    assert np.isfinite(X).all()
    L2D.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    return X


def es_rows(data):
    """Early-stopping rows of Nov 13: all impressions of a fixed 10% of its users."""
    users = np.unique(data.users)
    es_users = set(users[np.random.default_rng(SEED).random(len(users)) < 0.10])
    imp = np.fromiter((u in es_users for u in data.users), dtype=bool, count=data.n_impressions)
    return np.repeat(imp, data.sizes)


def l2_xgb(over_nn, days, X13, X14):
    import xgboost as xgb
    from stack_level2 import XGB_PARAMS
    d13 = days["d13"]
    y = d13.labels.astype(np.float32)
    qid = np.repeat(np.arange(d13.n_impressions), d13.sizes)
    es = es_rows(d13)
    types = ["q"] * (len(L2_INPUTS) - 1) + ["c"]
    nn_col = L2_INPUTS.index("z_nrms_catfresh")
    mk = lambda rows, ref=None: xgb.QuantileDMatrix(
        X13[rows], label=y[rows], qid=qid[rows], feature_types=types, feature_names=L2_INPUTS,
        enable_categorical=True, base_margin=X13[rows, nn_col] if over_nn else None, ref=ref)
    dtr = mk(~es)
    dst = mk(es, dtr)
    booster = xgb.train(XGB_PARAMS, dtr, num_boost_round=3000, evals=[(dst, "early_stop")],
                        early_stopping_rounds=50, verbose_eval=100)
    del dtr, dst
    out = np.empty(len(X14), dtype=np.float32)
    for a in range(0, len(X14), 2_000_000):
        out[a:a + 2_000_000] = booster.inplace_predict(
            X14[a:a + 2_000_000], iteration_range=(0, booster.best_iteration + 1),
            base_margin=X14[a:a + 2_000_000, nn_col] if over_nn else None)
    gain = pd.Series(booster.get_score(importance_type="total_gain"))
    return out, {"params": XGB_PARAMS, "base_margin": "z_nrms_catfresh" if over_nn else None,
                 "best_iteration": int(booster.best_iteration), "early_stop_ndcg@10": float(booster.best_score),
                 "gain_share": (gain / gain.sum()).sort_values(ascending=False).round(5).to_dict()}


def l2_mlp(days, X13, X14):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    num = [i for i, n in enumerate(L2_INPUTS) if n != "category"]
    ci, ai = L2_INPUTS.index("cum_ctr"), L2_INPUTS.index("age_hours")

    def prep(X):
        Z = X[:, num].copy()
        Z[:, num.index(ci)] = np.log(Z[:, num.index(ci)])
        Z[:, num.index(ai)] = np.log1p(Z[:, num.index(ai)])
        return Z, X[:, L2_INPUTS.index("category")].astype(np.int64)

    d13 = days["d13"]
    Z13, C13 = prep(X13)
    es = es_rows(d13)
    mean, sd = Z13[~es].mean(axis=0), Z13[~es].std(axis=0) + 1e-6
    Zt, Ct = torch.from_numpy((Z13 - mean) / sd), torch.from_numpy(C13)
    del Z13
    n_cat = int(max(C13.max(), X14[:, L2_INPUTS.index("category")].max())) + 1
    labels, starts = d13.labels, d13.offsets[:-1]
    imp_of_row = np.repeat(np.arange(d13.n_impressions), d13.sizes)
    clicks = np.flatnonzero(labels == 1)
    tr_cl, st_cl = clicks[~es[clicks]], clicks[es[clicks]]
    NEG, BATCH = 8, 4096

    def batch(cl, r):
        imp = imp_of_row[cl]
        negs = starts[imp][:, None] + (r.random((len(cl), NEG)) * d13.sizes[imp][:, None]).astype(np.int64)
        mask = np.zeros((len(cl), 1 + NEG), dtype=bool)
        mask[:, 1:] = labels[negs] == 1
        return np.concatenate([cl[:, None], negs], axis=1), mask

    emb = nn.Embedding(n_cat, 8).to(dev)
    body = nn.Sequential(nn.Linear(Zt.shape[1] + 8, 128), nn.ReLU(), nn.Dropout(0.1),
                         nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
    f = lambda z, c: body(torch.cat([z, emb(c)], dim=-1)).squeeze(-1)
    opt = torch.optim.Adam(list(emb.parameters()) + list(body.parameters()), lr=1e-3)

    def loss_of(rows, mask):
        r = torch.from_numpy(rows)
        logits = f(Zt[r].to(dev), Ct[r].to(dev)).masked_fill(torch.from_numpy(mask).to(dev), float("-inf"))
        return F.cross_entropy(logits, torch.zeros(len(rows), dtype=torch.long, device=dev))

    st_rows, st_mask = batch(st_cl, np.random.default_rng(0))
    best, state, bad, history = np.inf, None, 0, []
    for epoch in range(1, 21):
        body.train()
        order = rng.permutation(tr_cl)
        for a in range(0, len(order), BATCH):
            loss = loss_of(*batch(order[a:a + BATCH], rng))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        body.eval()
        with torch.no_grad():
            sl = sum(loss_of(st_rows[a:a + 50_000], st_mask[a:a + 50_000]).item() * len(st_rows[a:a + 50_000])
                     for a in range(0, len(st_rows), 50_000)) / len(st_rows)
        history.append(round(sl, 5))
        print(f"epoch {epoch}: early-stop loss {sl:.5f}", flush=True)
        if sl < best - 1e-5:
            best, bad = sl, 0
            state = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in (emb, body)]
        else:
            bad += 1
            if bad == 2:
                break
    emb.load_state_dict(state[0])
    body.load_state_dict(state[1])
    del Zt, Ct
    Z14, C14 = prep(X14)
    Z14 = (Z14 - mean) / sd
    out = np.empty(len(Z14), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(Z14), 1_000_000):
            out[a:a + 1_000_000] = f(torch.from_numpy(Z14[a:a + 1_000_000]).to(dev),
                                     torch.from_numpy(C14[a:a + 1_000_000]).to(dev)).cpu().numpy()
    return out, {"hidden": [128, 64], "negatives": NEG, "batch": BATCH, "lr": 1e-3, "early_stop_loss": history,
                 "best_epoch": int(np.argmin(history)) + 1}


def compare_all(name, folder, others):
    for other in others:
        for metric in ("AUC", "nDCG@10"):
            npr.compare("val", name, other, metric).to_csv(
                folder / f"compare_vs_{other}_{metric.replace('@', '')}.csv", index=False)


BASELINES = ["sd_l1_nrms_catfresh", "sd_l1_xgb_rank", "nrms_catfresh_seedavg3"]


def level2(model):
    folder = L2D / model
    if (folder / "info.json").exists():
        sys.exit(f"{model}: already trained; not overwritten")
    start = time.time()
    _, days, _ = load_days()
    X13, X14 = l2_inputs("d13", days["d13"]), l2_inputs("d14", days["d14"])
    if model == "mlp_list":
        out, meta = l2_mlp(days, X13, X14)
    else:
        out, meta = l2_xgb(model == "xgb_over_nn", days, X13, X14)
    assert np.isfinite(out).all()
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "scores_d14.npy", out)
    name = f"sd_l2_{model}"
    meta["val"] = me.evaluate(days["d14"], out, name=name,
                              notes=f"stack by day, level 2: {model}, trained on Nov 13, tested on Nov 14 (doc 18)")
    print(group_means(days["d14"], out).round(4))
    meta["minutes"] = round((time.time() - start) / 60, 1)
    (folder / "info.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    compare_all(name, folder, BASELINES)


def level3():
    L3D.mkdir(parents=True, exist_ok=True)
    _, days, _ = load_days()
    d14 = days["d14"]
    z = [standardise(d14, np.load(L2D / m / "scores_d14.npy").astype(np.float64)) for m in L2_MODELS]
    mean = np.mean(z, axis=0)
    np.save(L3D / "mean_d14.npy", mean.astype(np.float32))
    me.evaluate(d14, mean, name="sd_l3_mean", notes="stack by day, level 3: equal mean of the 3 level-2 scores (doc 18)")
    print(group_means(d14, mean).round(4))
    compare_all("sd_l3_mean", L3D, BASELINES + [f"sd_l2_{m}" for m in L2_MODELS] + ["single_cum_ctr"])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else ""
    if mode == "features":
        build_features()
    elif mode == "level1" and arg in L1_MODELS:
        level1(arg)
    elif mode == "summary1":
        summary1()
    elif mode == "level2" and arg in L2_MODELS:
        level2(arg)
    elif mode == "level3":
        level3()
    else:
        sys.exit(__doc__)
