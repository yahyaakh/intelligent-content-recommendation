'''
Stacking, level 1 (doc 17): ten different rankers, all fit on Nov 9-13 only, each scoring every val (Nov 14)
candidate. Their val scores are the inputs of level 2, which is trained on Nov 14 with folds split by user, so no
level-1 model may have seen a Nov 14 label (nothing below is fit or tuned on val).

The ten models (name: what it is; source):
    pop            cum_ctr, smoothed click rate over earlier days                          existing (doc 03)
    content        cosine of candidate with the mean MiniLM history vector               existing (doc 09)
    lgbm15         LightGBM lambdarank, 5 MiniLM + 10 popularity features (M4)           existing (doc 04)
    lgbm_mono      LightGBM lambdarank, 5 MiniLM + monotone cum_ctr (M6)                 existing (doc 13)
    nrms_catfresh  neural user encoder, cat + fresh, mean of seeds 42, 1, 2              existing (doc 16)
    nrms_base      neural user encoder, content only (no popularity)                     existing (doc 14)
    xgb_rank       XGBoost rank:ndcg on the 18 extended features (GPU)                   new
    lgbm_binary    LightGBM binary (pointwise) classifier on the 18 extended features    new
    mlp            MLP (256-128) on the extended features, pointwise log loss (GPU)      new
    logreg         logistic regression on the same inputs as the MLP                     new

Hybrid E (doc 09) is left out: its alpha was chosen on val labels, and it is a fixed mix of pop and content,
which level 2 can learn itself.

Extended features (18): the 5 MiniLM features of doc 04, the 10 popularity features of doc 03, log age in hours,
older_than_log, and the candidate's category (categorical). The four new models are trained on the same random
20% of the Nov 9-13 impressions (seed 42); 10% of those impressions are held out for early stopping. Their
settings are fixed in advance and not tuned on val.

Command line (repository root):
    python news/stack_level1.py existing      # collect the 6 existing models' val scores, check each one
    python news/stack_level1.py features      # build the sampled training matrix and the val matrix
    python news/stack_level1.py train <model> # xgb_rank | lgbm_binary | mlp | logreg
    python news/stack_level1.py summary       # all 10: metrics by group, score correlations

Output: output/news/stack/level1/<model>/scores_val.npy (+ info.json); results via mind_eval as l1_<model>.
'''
import json
import sys
import time

import numpy as np
import pandas as pd

import mind_eval as me
import news_protocol as npr
import lgbm_val as lv
from hybrid_e import group_means

STACK = me.ROOT / "output" / "news" / "stack"
L1 = STACK / "level1"
FEAT = STACK / "features"
FEATURES = me.ROOT / "output" / "news" / "features"
SEED, SAMPLE_SHARE, HOLDOUT_SHARE = 42, 0.20, 0.10
MODELS = ["pop", "content", "lgbm15", "lgbm_mono", "nrms_catfresh", "nrms_base",
          "xgb_rank", "lgbm_binary", "mlp", "logreg"]
NEW = ["xgb_rank", "lgbm_binary", "mlp", "logreg"]
# existing model -> (saved val run it must reproduce, where its scores come from)
EXISTING_RUN = {"pop": "single_cum_ctr", "content": "single_content_mean", "lgbm15": "lgbm_minilm_pop15",
                "lgbm_mono": "lgbm_minilm_cumctr_mono", "nrms_catfresh": "nrms_catfresh_seedavg3",
                "nrms_base": "nrms_user_minilm"}
EXTRA = ["age_hours", "older_than_log"]
NUMERIC = lv.MINILM_FEATURES + lv.POP_FEATURES + EXTRA          # 17 numeric columns; category is column 18
# transform before standardising (MLP and logreg only; the trees get the raw values)
TRANSFORM = {"history_length": "log1p", "shown_1h": "log1p", "shown_6h": "log1p", "shown_24h": "log1p",
             "shown_all": "log1p", "prev_shows": "log1p", "prev_clicks": "log1p", "cum_shows": "log1p",
             "cum_clicks": "log1p", "prev_ctr": "log", "cum_ctr": "log", "age_hours": "log1p"}


def load_val():
    train = me.load_impressions("train")
    mask = npr.val_mask(train)
    slot_val = np.repeat(mask, train.sizes)
    val = npr.subset(train, mask, "val")
    del train
    return val, slot_val


def save_scores(name, scores, info):
    folder = L1 / name
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "scores_val.npy", scores.astype(np.float32))
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")


def same_as_saved(data, scores, saved):
    """Per-impression metrics of these scores equal those of a saved run (nothing is written)."""
    a = me.per_impression_metrics(data, scores)
    a = a[a["AUC"].notna()].set_index("impression_id")
    b = npr.per_impression("val", saved).set_index("impression_id")
    assert a.index.equals(b.index), saved
    for m in me.METRICS:
        assert np.allclose(a[m], b[m], atol=1e-12, equal_nan=True), (saved, m)


# ---------------------------------------------------------------------------------------------------- existing
def run_existing():
    import lightgbm as lgb
    import popularity_features as pf
    val, slot_val = load_val()
    feat = lambda n: np.load(FEATURES / f"{n}_train.npy", mmap_mode="r")[slot_val].astype(np.float64)
    nrms = me.ROOT / "output" / "news" / "nrms_user"
    scores = {
        "pop": feat("cum_ctr"),
        "content": feat("content_mean"),
        "lgbm_mono": np.load(me.ROOT / "output" / "news" / "ensemble" / "m6_scores_val.npy"),
        "nrms_catfresh": np.load(me.ROOT / "output" / "news" / "ensemble" / "cat_fresh" / "seedavg3_scores_val.npy"),
        "nrms_base": np.load(nrms / "scores_val.npy"),
    }
    booster = lgb.Booster(model_file=str(lv.MODEL))
    mask = npr.val_mask()
    X = np.hstack([np.load(lv.OUT / "minilm5_val.npy"), pf.load_feature_matrix("train", lv.POP_FEATURES, mask)])
    scores["lgbm15"] = booster.predict(X)
    del X
    for name in MODELS[:6]:
        s = scores[name].astype(np.float64)
        assert len(s) == val.n_candidates and np.isfinite(s).all(), name
        same_as_saved(val, s, EXISTING_RUN[name])
        save_scores(name, s, {"model": name, "reproduces": EXISTING_RUN[name]})
        print(f"{name}: equals saved run {EXISTING_RUN[name]} for every impression", flush=True)


# ---------------------------------------------------------------------------------------------------- features
def build_features():
    """Sampled Nov 9-13 matrix (train + holdout impressions) and the val matrix, 17 numeric + category code."""
    train = me.load_impressions("train")
    fit_mask = npr.fit_mask(train)
    val_mask = ~fit_mask
    fit_sizes = train.sizes[fit_mask]
    fit_slots = np.flatnonzero(np.repeat(fit_mask, train.sizes))       # global slot of each fit row
    val_slots = np.flatnonzero(np.repeat(val_mask, train.sizes))
    category_of = lv.load_categories()
    cat_all = category_of[train.candidates] + 1                         # 0 = unknown
    labels_all = train.labels
    n_fit = int(fit_mask.sum())
    del train
    assert np.array_equal(np.load(lv.TRAIN_CACHE / "groups.npy"), fit_sizes)

    rng = np.random.default_rng(SEED)
    pick = np.zeros(n_fit, dtype=bool)
    pick[rng.choice(n_fit, int(SAMPLE_SHARE * n_fit), replace=False)] = True
    picked = np.flatnonzero(pick)
    holdout_imp = np.zeros(n_fit, dtype=bool)
    holdout_imp[rng.choice(picked, int(HOLDOUT_SHARE * len(picked)), replace=False)] = True
    local_rows = np.flatnonzero(np.repeat(pick, fit_sizes))             # rows of the fit cache
    holdout_row = np.repeat(holdout_imp, fit_sizes)[local_rows]
    rows = fit_slots[local_rows]

    FEAT.mkdir(parents=True, exist_ok=True)
    minilm = np.load(lv.TRAIN_CACHE / "X_train.npy", mmap_mode="r")
    for part, glob, local in (("fit", rows, local_rows), ("val", val_slots, None)):
        X = np.empty((len(glob), len(NUMERIC)), dtype=np.float32)
        X[:, :5] = minilm[local] if part == "fit" else np.load(lv.OUT / "minilm5_val.npy")
        for j, name in enumerate(lv.POP_FEATURES + EXTRA, start=5):
            X[:, j] = np.load(FEATURES / f"{name}_train.npy", mmap_mode="r")[glob]
        np.save(FEAT / f"X_{part}.npy", X)
        np.save(FEAT / f"cat_{part}.npy", cat_all[glob].astype(np.int16))
        np.save(FEAT / f"y_{part}.npy", labels_all[glob].astype(np.int8))
        print(f"{part}: {X.shape}, NaN share per column "
              + ", ".join(f"{n} {v:.3f}" for n, v in zip(NUMERIC, np.isnan(X).mean(axis=0)) if v > 0), flush=True)
        del X
    np.save(FEAT / "fit_sizes.npy", fit_sizes[pick])                   # impression sizes, in row order
    np.save(FEAT / "fit_holdout_imp.npy", holdout_imp[pick])            # per sampled impression
    np.save(FEAT / "fit_holdout_row.npy", holdout_row)
    info = {"seed": SEED, "sample_share": SAMPLE_SHARE, "holdout_share": HOLDOUT_SHARE,
            "fit_impressions_sampled": int(pick.sum()), "holdout_impressions": int(holdout_imp.sum()),
            "fit_rows": int(len(rows)), "holdout_rows": int(holdout_row.sum()), "val_rows": int(len(val_slots)),
            "numeric": NUMERIC, "categories": int(cat_all.max())}
    (FEAT / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def load_matrix(part, feat=FEAT):
    X = np.load(feat / f"X_{part}.npy")
    cat = np.load(feat / f"cat_{part}.npy").astype(np.int64)
    y = np.load(feat / f"y_{part}.npy").astype(np.float32)
    return X, cat, y


# ---------------------------------------------------------------------------------------------------- trees
def train_xgb_rank(feat=FEAT, out_dir=L1 / "xgb_rank", parts=("val",)):
    import xgboost as xgb
    X, cat, y = load_matrix("fit", feat)
    sizes = np.load(feat / "fit_sizes.npy")
    hold_imp = np.load(feat / "fit_holdout_imp.npy")
    hold = np.load(feat / "fit_holdout_row.npy")
    qid = np.repeat(np.arange(len(sizes)), sizes)
    Xc = np.hstack([X, cat[:, None].astype(np.float32)])
    del X
    types = ["q"] * len(NUMERIC) + ["c"]
    names = NUMERIC + ["category"]
    dtrain = xgb.QuantileDMatrix(Xc[~hold], label=y[~hold], qid=qid[~hold], feature_types=types,
                                 feature_names=names, enable_categorical=True)
    dhold = xgb.QuantileDMatrix(Xc[hold], label=y[hold], qid=qid[hold], feature_types=types,
                                feature_names=names, enable_categorical=True, ref=dtrain)
    del Xc
    params = {"objective": "rank:ndcg", "eval_metric": "ndcg@10", "tree_method": "hist", "device": "cuda",
              "eta": 0.1, "max_depth": 6, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8,
              "max_cat_to_onehot": 1, "seed": SEED}
    booster = xgb.train(params, dtrain, num_boost_round=1000, evals=[(dhold, "holdout")],
                        early_stopping_rounds=30, verbose_eval=50)
    del dtrain, dhold
    out = {}
    for part in parts:
        Xv, cv, _ = load_matrix(part, feat)
        Xv = np.hstack([Xv, cv[:, None].astype(np.float32)])
        out[part] = np.empty(len(Xv), dtype=np.float32)
        for a in range(0, len(Xv), 2_000_000):
            out[part][a:a + 2_000_000] = booster.inplace_predict(Xv[a:a + 2_000_000],
                                                                 iteration_range=(0, booster.best_iteration + 1))
        del Xv
    out_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out_dir / "model.json"))
    return out, {"params": params, "best_iteration": int(booster.best_iteration),
                 "holdout_ndcg@10": float(booster.best_score), "holdout_impressions": int(hold_imp.sum())}


def train_lgbm_binary(feat=FEAT, out_dir=L1 / "lgbm_binary", parts=("val",)):
    import lightgbm as lgb
    X, cat, y = load_matrix("fit", feat)
    hold = np.load(feat / "fit_holdout_row.npy")
    Xc = np.hstack([X, cat[:, None].astype(np.float32)])
    del X
    names = NUMERIC + ["category"]
    params = {"objective": "binary", "metric": "auc", "learning_rate": 0.1, "num_leaves": 63,
              "min_data_in_leaf": 200, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "num_threads": 8, "seed": SEED, "verbosity": -1}
    dtrain = lgb.Dataset(Xc[~hold], label=y[~hold], feature_name=names, categorical_feature=["category"],
                         free_raw_data=True)
    dhold = lgb.Dataset(Xc[hold], label=y[hold], reference=dtrain)
    del Xc
    booster = lgb.train(params, dtrain, num_boost_round=2000, valid_sets=[dhold], valid_names=["holdout"],
                        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)])
    del dtrain, dhold
    out = {}
    for part in parts:
        Xv, cv, _ = load_matrix(part, feat)
        out[part] = booster.predict(np.hstack([Xv, cv[:, None].astype(np.float32)]),
                                    num_iteration=booster.best_iteration)
        del Xv
    out_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out_dir / "model.txt"))
    return out, {"params": params, "best_iteration": int(booster.best_iteration),
                 "holdout_auc_pooled": float(booster.best_score["holdout"]["auc"])}


# ---------------------------------------------------------------------------------------------------- MLP, logreg
def nn_inputs(X, stats=None):
    """Transformed, standardised numeric columns + 2 missing flags (prev_ctr, cum_ctr NaN: Nov 9); NaN -> 0."""
    Z = np.empty((len(X), len(NUMERIC) + 2), dtype=np.float32)
    new_stats = stats is None
    stats = {} if new_stats else stats
    for j, name in enumerate(NUMERIC):
        x = X[:, j].astype(np.float32)
        how = TRANSFORM.get(name)
        x = np.log1p(x) if how == "log1p" else np.log(x) if how == "log" else x
        if new_stats:
            stats[name] = (float(np.nanmean(x)), float(np.nanstd(x)) or 1.0)
        Z[:, j] = np.nan_to_num((x - stats[name][0]) / stats[name][1], nan=0.0)
    Z[:, -2] = np.isnan(X[:, NUMERIC.index("prev_ctr")])
    Z[:, -1] = np.isnan(X[:, NUMERIC.index("cum_ctr")])
    return Z, stats


def torch_net(hidden, n_inputs, n_cat):
    """MLP (hidden = [256, 128]) or logistic regression (hidden = []) on standardised inputs + a category vector."""
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            emb = 8 if hidden else 1                       # logreg: one learned bias per category (= one-hot)
            self.cat = nn.Embedding(n_cat, emb)
            layers, d = [], n_inputs + emb
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1)]
                d = h
            self.body = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, z, c):
            return self.body(torch.cat([z, self.cat(c)], dim=1)).squeeze(1)
    return Net()


def train_torch(hidden, feat=FEAT, parts=("val",), save_path=None):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, cat, y = load_matrix("fit", feat)
    hold = np.load(feat / "fit_holdout_row.npy")
    Z, stats = nn_inputs(X)
    del X
    n_cat = int(max([cat.max()] + [np.load(feat / f"cat_{p}.npy").max() for p in parts])) + 1

    net = torch_net(hidden, Z.shape[1], n_cat).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    tr = np.flatnonzero(~hold)
    Zt, Ct, Yt = (torch.from_numpy(a) for a in (Z, cat, y))         # stay on the CPU; batches go to the GPU
    Zh, Ch, Yh = Zt[hold].to(dev), Ct[hold].to(dev), Yt[hold].to(dev)
    rng = np.random.default_rng(SEED)
    best, best_state, history, bad = np.inf, None, [], 0
    for epoch in range(1, 11):
        net.train()
        start = time.time()
        order = rng.permutation(tr)
        for a in range(0, len(order), 16384):
            b = order[a:a + 16384]
            loss = lossf(net(Zt[b].to(dev), Ct[b].to(dev)), Yt[b].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            hl = sum(lossf(net(Zh[a:a + 500_000], Ch[a:a + 500_000]), Yh[a:a + 500_000]).item()
                     * len(Yh[a:a + 500_000]) for a in range(0, len(Yh), 500_000)) / len(Yh)
        history.append({"epoch": epoch, "holdout_logloss": hl, "seconds": round(time.time() - start)})
        print(f"epoch {epoch}: holdout log loss {hl:.5f} ({history[-1]['seconds']}s)", flush=True)
        if hl < best - 1e-5:
            best, bad = hl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad == 2:
                break
    net.load_state_dict(best_state)
    if save_path is not None:                              # weights + input statistics, to score other splits
        torch.save({"state": best_state, "stats": stats, "n_cat": n_cat, "hidden": hidden,
                    "n_inputs": int(Z.shape[1])}, save_path)
    del Zt, Ct, Yt, Zh, Ch, Yh, Z
    out = {}
    net.eval()
    for part in parts:
        Xv, cv, _ = load_matrix(part, feat)
        Zv, _ = nn_inputs(Xv, stats)
        del Xv
        out[part] = np.empty(len(Zv), dtype=np.float32)
        with torch.no_grad():
            for a in range(0, len(Zv), 1_000_000):
                out[part][a:a + 1_000_000] = net(torch.from_numpy(Zv[a:a + 1_000_000]).to(dev),
                                                 torch.from_numpy(cv[a:a + 1_000_000]).to(dev)).cpu().numpy()
        del Zv
    best_epoch = min(history, key=lambda r: r["holdout_logloss"])["epoch"]
    return out, {"hidden": hidden, "lr": 1e-3, "batch": 16384, "dropout": 0.1 if hidden else 0.0,
                 "history": history, "best_epoch": best_epoch, "input_stats": stats}


def train_model(name):
    if (L1 / name / "info.json").exists():
        sys.exit(f"{name} was already trained ({L1 / name / 'info.json'}); not overwritten")
    start = time.time()
    trainer = {"xgb_rank": train_xgb_rank, "lgbm_binary": train_lgbm_binary,
               "mlp": lambda: train_torch([256, 128]), "logreg": lambda: train_torch([])}[name]
    scores, info = trainer()
    scores = scores["val"]
    val, _ = load_val()
    assert len(scores) == val.n_candidates and np.isfinite(scores).all()
    info.update({"model": name, "features": FEAT.name, "minutes": round((time.time() - start) / 60, 1)})
    info["val"] = me.evaluate(val, scores, name=f"l1_{name}",
                              notes=f"stack level 1: {name}, trained on 20% of Nov 9-13 impressions (doc 17)")
    print(group_means(val, scores).round(4))
    save_scores(name, scores, info)


# ---------------------------------------------------------------------------------------------------- summary
def summary():
    from ensemble_val import standardise
    val, _ = load_val()
    rows, z = [], {}
    for name in MODELS:
        path = L1 / name / "scores_val.npy"
        if not path.exists():
            print(f"{name}: not built yet")
            continue
        s = np.load(path).astype(np.float64)
        table = group_means(val, s)
        rows.append({"model": name, **{f"AUC {g}": table.loc[g, "AUC"] for g in table.index},
                     "nDCG@10 all": table.loc["all", "nDCG@10"]})
        z[name] = standardise(val, s).astype(np.float32)
    frame = pd.DataFrame(rows)
    frame.to_csv(L1 / "summary.csv", index=False)
    print(frame.round(4).to_string(index=False))
    corr = pd.DataFrame(np.corrcoef(np.vstack(list(z.values()))), index=list(z), columns=list(z))
    corr.to_csv(L1 / "correlation_within_impression.csv")
    print("\ncorrelation of within-impression standardised scores:")
    print(corr.round(2).to_string())


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "existing":
        run_existing()
    elif mode == "features":
        build_features()
    elif mode == "train" and len(sys.argv) > 2 and sys.argv[2] in NEW:
        train_model(sys.argv[2])
    elif mode == "summary":
        summary()
    else:
        sys.exit(__doc__)
