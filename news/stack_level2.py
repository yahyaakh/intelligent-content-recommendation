'''
Stacking, levels 2 and 3 (doc 18), on top of the ten level-1 models of doc 17.

Level 2 is trained on Nov 14 (val). The level-1 models were fit on Nov 9-13 only, so their Nov 14 scores are
out-of-sample. Val users are split into 5 folds; each level-2 model is trained on 4 folds and scores the 5th, so
every val impression gets an out-of-fold (OOF) score from a model that never saw that user. Inside the 4 training
folds, 10% of the users are held out for early stopping. All settings are fixed in advance.

Level-2 inputs per candidate (17): the 10 level-1 scores, each standardised within its impression; the mean and the
sd of those 10 per candidate (Deotte's "consensus" and "confidence"); log(1 + history length); log impression size;
cum_ctr; age in hours; the candidate's category.

Level-2 models:
    xgb_rank      XGBoost rank:ndcg (GPU) on the 17 inputs
    xgb_over_nn   the same, but boosting starts from the neural model's score (base_margin = standardised
                  nrms_catfresh), so the trees learn only corrections to it ("GBDT boost over NN")
    mlp_list      MLP 128-64 on the inputs, listwise loss: softmax over each click and 8 non-clicked candidates of
                  its impression (as the neural models of doc 14)
Level 3 (equal):  mean of the three level-2 OOF scores, each standardised within its impression. A hill-climbing
                  weight search is written as a diagnostic only (its weights are chosen on the same val labels).

Command line (repository root):
    python news/stack_level2.py features
    python news/stack_level2.py train <xgb_rank|xgb_over_nn|mlp_list>
    python news/stack_level2.py level3

Output: output/news/stack/level2/ (inputs, folds, <model>/oof_val.npy + info.json), level3/; results via
mind_eval as l2_<model>, l3_mean.
'''
import json
import sys
import time

import numpy as np
import pandas as pd

import mind_eval as me
import news_protocol as npr
from ensemble_val import standardise
from hybrid_e import group_means
from stack_level1 import L1, FEAT, MODELS as L1_MODELS, load_val

L2 = me.ROOT / "output" / "news" / "stack" / "level2"
L3 = me.ROOT / "output" / "news" / "stack" / "level3"
SEED, N_FOLDS, ES_SHARE = 42, 5, 0.10
INPUTS = [f"z_{m}" for m in L1_MODELS] + ["z_mean", "z_sd", "log_history_len", "log_impression_size",
                                           "cum_ctr", "age_hours", "category"]
NEURAL = "z_nrms_catfresh"
L2_MODELS = ["xgb_rank", "xgb_over_nn", "mlp_list"]
BASELINES = ["nrms_catfresh_seedavg3", "l1_xgb_rank", "lgbm_minilm_cumctr_mono"]


# ---------------------------------------------------------------------------------------------------- inputs
def build_inputs():
    val, _ = load_val()
    n = val.n_candidates
    X = np.empty((n, len(INPUTS)), dtype=np.float32)
    for j, m in enumerate(L1_MODELS):
        s = np.load(L1 / m / "scores_val.npy").astype(np.float64)
        assert len(s) == n, m
        X[:, j] = standardise(val, s)
        print(f"  standardised {m}", flush=True)
    z = X[:, :len(L1_MODELS)]
    X[:, INPUTS.index("z_mean")] = z.mean(axis=1)
    X[:, INPUTS.index("z_sd")] = z.std(axis=1)
    hist_len = np.diff(val.history_offsets)
    X[:, INPUTS.index("log_history_len")] = np.repeat(np.log1p(hist_len), val.sizes)
    X[:, INPUTS.index("log_impression_size")] = np.repeat(np.log(val.sizes), val.sizes)
    l1x = np.load(FEAT / "X_val.npy", mmap_mode="r")
    from stack_level1 import NUMERIC
    X[:, INPUTS.index("cum_ctr")] = l1x[:, NUMERIC.index("cum_ctr")]
    X[:, INPUTS.index("age_hours")] = l1x[:, NUMERIC.index("age_hours")]
    X[:, INPUTS.index("category")] = np.load(FEAT / "cat_val.npy")
    assert np.isfinite(X).all()

    # folds by user; inside the training folds a fixed 10% of users stop early
    users, user_idx = np.unique(val.users, return_inverse=True)
    rng = np.random.default_rng(SEED)
    user_fold = rng.integers(0, N_FOLDS, len(users))
    user_es = rng.random(len(users)) < ES_SHARE
    fold = user_fold[user_idx].astype(np.int8)                         # per impression
    es = user_es[user_idx]
    L2.mkdir(parents=True, exist_ok=True)
    np.save(L2 / "inputs_val.npy", X)
    np.save(L2 / "fold_imp.npy", fold)
    np.save(L2 / "es_imp.npy", es)
    info = {"inputs": INPUTS, "folds": N_FOLDS, "seed": SEED, "users": int(len(users)),
            "impressions_per_fold": np.bincount(fold, minlength=N_FOLDS).tolist(),
            "early_stopping_user_share": ES_SHARE}
    (L2 / "inputs_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    # the same user never appears in two folds
    frame = pd.DataFrame({"user": val.users, "fold": fold})
    assert (frame.groupby("user")["fold"].nunique() == 1).all()


def load_inputs():
    val, _ = load_val()
    X = np.load(L2 / "inputs_val.npy")
    fold = np.load(L2 / "fold_imp.npy")
    es = np.load(L2 / "es_imp.npy")
    return val, X, fold, es


# ---------------------------------------------------------------------------------------------------- XGBoost
XGB_PARAMS = {"objective": "rank:ndcg", "eval_metric": "ndcg@10", "tree_method": "hist", "device": "cuda",
              "eta": 0.05, "max_depth": 6, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.8,
              "max_cat_to_onehot": 1, "seed": SEED}


def xgb_oof(over_nn):
    import xgboost as xgb
    val, X, fold, es = load_inputs()
    y = val.labels.astype(np.float32)
    imp_of_row = np.repeat(np.arange(val.n_impressions), val.sizes)
    row_fold, row_es = fold[imp_of_row], es[imp_of_row]
    types = ["q"] * (len(INPUTS) - 1) + ["c"]
    margin = X[:, INPUTS.index(NEURAL)] if over_nn else None
    oof = np.empty(val.n_candidates, dtype=np.float32)
    per_fold, gains = [], []
    for k in range(N_FOLDS):
        start = time.time()
        tr = (row_fold != k) & ~row_es
        st = (row_fold != k) & row_es
        te = row_fold == k
        mk = lambda rows, ref=None: xgb.QuantileDMatrix(
            X[rows], label=y[rows], qid=imp_of_row[rows], feature_types=types, feature_names=INPUTS,
            enable_categorical=True, base_margin=None if margin is None else margin[rows], ref=ref)
        dtr = mk(tr)
        dst = mk(st, dtr)
        booster = xgb.train(XGB_PARAMS, dtr, num_boost_round=3000, evals=[(dst, "early_stop")],
                            early_stopping_rounds=50, verbose_eval=200)
        del dtr, dst
        it = (0, booster.best_iteration + 1)
        rows = np.flatnonzero(te)
        for a in range(0, len(rows), 2_000_000):
            r = rows[a:a + 2_000_000]
            oof[r] = booster.inplace_predict(X[r], iteration_range=it,
                                             base_margin=None if margin is None else margin[r])
        gains.append(pd.Series(booster.get_score(importance_type="total_gain")))
        per_fold.append({"fold": k, "best_iteration": int(booster.best_iteration),
                         "early_stop_ndcg@10": float(booster.best_score), "seconds": round(time.time() - start)})
        print(f"fold {k}: {per_fold[-1]}", flush=True)
    gain = pd.concat(gains, axis=1).fillna(0).sum(axis=1)
    gain = (gain / gain.sum()).sort_values(ascending=False)
    return val, oof, {"params": XGB_PARAMS, "base_margin": NEURAL if over_nn else None, "folds": per_fold,
                      "gain_share": gain.round(5).to_dict()}


# ---------------------------------------------------------------------------------------------------- MLP
def mlp_oof():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    val, X, fold, es = load_inputs()
    num = [i for i, n in enumerate(INPUTS) if n != "category"]
    Z = X[:, num].copy()
    Z[:, num.index(INPUTS.index("cum_ctr"))] = np.log(Z[:, num.index(INPUTS.index("cum_ctr"))])
    Z[:, num.index(INPUTS.index("age_hours"))] = np.log1p(Z[:, num.index(INPUTS.index("age_hours"))])
    cat = X[:, INPUTS.index("category")].astype(np.int64)
    del X
    n_cat = int(cat.max()) + 1
    labels = val.labels
    starts = val.offsets[:-1]
    imp_of_row = np.repeat(np.arange(val.n_impressions), val.sizes)
    clicks = np.flatnonzero(labels == 1)
    click_imp = imp_of_row[clicks]
    NEG, BATCH = 8, 4096
    oof = np.empty(val.n_candidates, dtype=np.float32)
    per_fold = []

    class Net(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.cat = nn.Embedding(n_cat, 8)
            self.body = nn.Sequential(nn.Linear(d + 8, 128), nn.ReLU(), nn.Dropout(0.1),
                                      nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, z, c):
            return self.body(torch.cat([z, self.cat(c)], dim=-1)).squeeze(-1)

    def batch(cl, rng):
        """click rows (B,) -> rows (B, 1 + NEG): the click, then NEG random slots of its impression; a slot that is
        itself clicked is masked out of the softmax."""
        imp = imp_of_row[cl]
        a, size = starts[imp], val.sizes[imp]
        negs = a[:, None] + (rng.random((len(cl), NEG)) * size[:, None]).astype(np.int64)
        rows = np.concatenate([cl[:, None], negs], axis=1)
        mask = np.zeros(rows.shape, dtype=bool)
        mask[:, 1:] = labels[negs] == 1
        return rows, mask

    for k in range(N_FOLDS):
        start = time.time()
        torch.manual_seed(SEED + k)
        rng = np.random.default_rng(SEED + k)
        tr_rows = np.flatnonzero((fold[imp_of_row] != k) & ~es[imp_of_row])
        mean, sd = Z[tr_rows].mean(axis=0), Z[tr_rows].std(axis=0) + 1e-6
        Zs = torch.from_numpy((Z - mean) / sd)
        C = torch.from_numpy(cat)
        tr_cl = clicks[(fold[click_imp] != k) & ~es[click_imp]]
        st_cl = clicks[(fold[click_imp] != k) & es[click_imp]]
        net = Net(Z.shape[1]).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)

        def loss_of(rows, mask):
            r = torch.from_numpy(rows)
            logits = net(Zs[r].to(dev), C[r].to(dev)).masked_fill(torch.from_numpy(mask).to(dev), float("-inf"))
            return F.cross_entropy(logits, torch.zeros(len(rows), dtype=torch.long, device=dev))

        st_rows, st_mask = batch(st_cl, np.random.default_rng(0))
        best, best_state, bad, history = np.inf, None, 0, []
        for epoch in range(1, 21):
            net.train()
            order = rng.permutation(tr_cl)
            for a in range(0, len(order), BATCH):
                rows, mask = batch(order[a:a + BATCH], rng)
                loss = loss_of(rows, mask)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                sl = sum(loss_of(st_rows[a:a + 50_000], st_mask[a:a + 50_000]).item() * len(st_rows[a:a + 50_000])
                         for a in range(0, len(st_rows), 50_000)) / len(st_rows)
            history.append(round(sl, 5))
            if sl < best - 1e-5:
                best, bad = sl, 0
                best_state = {n_: v.detach().clone() for n_, v in net.state_dict().items()}
            else:
                bad += 1
                if bad == 2:
                    break
        net.load_state_dict(best_state)
        net.eval()
        te_rows = np.flatnonzero(fold[imp_of_row] == k)
        with torch.no_grad():
            for a in range(0, len(te_rows), 1_000_000):
                r = torch.from_numpy(te_rows[a:a + 1_000_000])
                oof[te_rows[a:a + 1_000_000]] = net(Zs[r].to(dev), C[r].to(dev)).cpu().numpy()
        per_fold.append({"fold": k, "epochs": len(history), "best_epoch": int(np.argmin(history)) + 1,
                         "early_stop_loss": history, "seconds": round(time.time() - start)})
        print(f"fold {k}: {per_fold[-1]}", flush=True)
        del Zs
    return val, oof, {"hidden": [128, 64], "negatives": NEG, "batch": BATCH, "lr": 1e-3, "dropout": 0.1,
                      "folds": per_fold}


# ---------------------------------------------------------------------------------------------------- runs
def compare_all(name, folder, others):
    for other in others:
        for metric in ("AUC", "nDCG@10"):
            npr.compare("val", name, other, metric).to_csv(
                folder / f"compare_vs_{other}_{metric.replace('@', '')}.csv", index=False)


def train(model):
    folder = L2 / model
    if (folder / "info.json").exists():
        sys.exit(f"{model} was already trained; not overwritten")
    start = time.time()
    val, oof, info = {"xgb_rank": lambda: xgb_oof(False), "xgb_over_nn": lambda: xgb_oof(True),
                      "mlp_list": mlp_oof}[model]()
    assert np.isfinite(oof).all()
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "oof_val.npy", oof)
    name = f"l2_{model}"
    info["val_oof"] = me.evaluate(val, oof, name=name,
                                  notes=f"stack level 2: {model}, out-of-fold on Nov 14 (5 folds by user), "
                                        "inputs = 10 level-1 scores + 7 (doc 18)")
    info["minutes"] = round((time.time() - start) / 60, 1)
    print(group_means(val, oof).round(4))
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    compare_all(name, folder, BASELINES)


def hill_climb(val, z, names, steps=20):
    """Greedy forward selection with replacement (Caruana): start from the best model, add the model that most
    raises mean AUC, stop when nothing helps. Diagnostic only: chosen on the same val labels."""
    auc = lambda s: me.evaluate(val, s, save=False, verbose=False)["AUC"]
    scores = {n: auc(z[n]) for n in names}
    picked = [max(scores, key=scores.get)]
    current, best = z[picked[0]].copy(), scores[picked[0]]
    for _ in range(steps):
        trial = {n: auc((current * len(picked) + z[n]) / (len(picked) + 1)) for n in names}
        n_best = max(trial, key=trial.get)
        if trial[n_best] <= best + 1e-6:
            break
        picked.append(n_best)
        current = (current * (len(picked) - 1) + z[n_best]) / len(picked)
        best = trial[n_best]
        print(f"  hill climbing: + {n_best} -> AUC {best:.4f}", flush=True)
    counts = pd.Series(picked).value_counts()
    return (counts / counts.sum()).to_dict(), best


def level3():
    L3.mkdir(parents=True, exist_ok=True)
    val, _ = load_val()
    z = {m: standardise(val, np.load(L2 / m / "oof_val.npy").astype(np.float64)) for m in L2_MODELS}
    mean = np.mean(list(z.values()), axis=0)
    np.save(L3 / "mean_val.npy", mean.astype(np.float32))
    me.evaluate(val, mean, name="l3_mean", notes="stack level 3: equal mean of the 3 standardised level-2 OOF scores")
    print(group_means(val, mean).round(4))
    compare_all("l3_mean", L3, BASELINES + [f"l2_{m}" for m in L2_MODELS])
    # diagnostic: hill climbing over level-2 OOF scores and the neural model (in-sample)
    z["nrms_catfresh"] = standardise(val, np.load(L1 / "nrms_catfresh" / "scores_val.npy").astype(np.float64))
    weights, best = hill_climb(val, z, list(z))
    (L3 / "hill_climb_in_sample.json").write_text(json.dumps({"weights": weights, "AUC": best}, indent=2),
                                                    encoding="utf-8")
    print("hill-climbing weights (in-sample diagnostic):", weights, f"AUC {best:.4f}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "features":
        build_inputs()
    elif mode == "train" and len(sys.argv) > 2 and sys.argv[2] in L2_MODELS:
        train(sys.argv[2])
    elif mode == "level3":
        level3()
    else:
        sys.exit(__doc__)
