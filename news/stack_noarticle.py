'''
Level 2 without raw article inputs, on the day split (doc 19).

Doc 18 found that the stacker generalises better without cum_ctr, age and category: the MLP stacker trained on Nov 13
gave 0.6988 / 0.4287 on Nov 14 (leak_mlp_noarticle_day, leak_check.py). This script runs a fixed list of further
level-2 models on exactly the same data, inputs and early-stopping users, then an equal level-3 mean. The list and
all settings are fixed before any of them is run; nothing is tuned on Nov 14.

    level 1   the ten models of doc 17, fit on Nov 9-12 (stack_day.py), scoring Nov 13 and Nov 14
    inputs    14 per candidate: the 10 level-1 scores standardised within the impression, their mean and sd,
              log(1 + history length), log impression size (leak_check.SETS["noarticle"])
    level 2   trained on Nov 13 (10% of users for early stopping: stack_day.es_rows), tested on Nov 14
                mlp_list     listwise MLP 128-64 (already run: leak_mlp_noarticle_day; its scores are reused)
                xgb_rank     XGBoost rank:ndcg, GPU, the settings of stack_level2.XGB_PARAMS (eta 0.05, depth 6),
                             at most 3000 rounds, early stopping 50 rounds on nDCG@10
                xgb_over_nn  the same, starting from the neural score (base_margin = z_nrms_catfresh)
                linear       listwise linear stacker: one weight per level-1 z-score and per history group
                             (0 / 1-3 / 4-10 / >10), plus the z sd; trained as mlp_list (8 negatives, Adam 0.001,
                             at most 20 epochs). Inputs that are constant within an impression cannot change a
                             ranking in a linear model and are left out.
                lgbm_rank    LightGBM lambdarank (CPU): learning rate 0.1, 63 leaves, min 100 rows per leaf,
                             feature and row sampling 0.8, at most 1000 rounds, early stopping 50 rounds on nDCG@10
    level 3   equal mean of the five level-2 scores, each standardised within its impression

Command line (repository root):
    python news/stack_noarticle.py <xgb_rank|xgb_over_nn|linear|lgbm_rank>
    python news/stack_noarticle.py level3

Output: output/news/stack_day/level2_noarticle/<model>/; results on Nov 14 (split val) as sd_na_l2_<model>,
sd_na_l3_mean.
'''
import json
import sys
import time

import numpy as np
import pandas as pd

import mind_eval as me
import news_protocol as npr
import stack_level2 as s2
import stack_day as sd
import leak_check as lc
from ensemble_val import standardise
from hybrid_e import group_means

OUT = sd.SD / "level2_noarticle"
NAMES = lc.SETS["noarticle"]
MODELS = ["mlp_list", "xgb_rank", "xgb_over_nn", "linear", "lgbm_rank"]
MLP_SCORES = me.ROOT / "output" / "news" / "leak_check" / "leak_mlp_noarticle_day" / "leak_mlp_noarticle_day.npy"
BASELINES = ["sd_l1_nrms_catfresh", "nrms_catfresh_seedavg3", "leak_mlp_noarticle_day"]
LGBM_PARAMS = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10], "learning_rate": 0.1,
               "num_leaves": 63, "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8,
               "bagging_freq": 1, "seed": 42, "verbose": -1}
SEED = 42


def load():
    _, days, _ = sd.load_days()
    cols = [s2.INPUTS.index(n) for n in NAMES]
    X13 = np.ascontiguousarray(np.load(sd.L2D / "inputs_d13.npy", mmap_mode="r")[:, cols])
    X14 = np.ascontiguousarray(np.load(sd.L2D / "inputs_d14.npy", mmap_mode="r")[:, cols])
    assert np.isfinite(X13).all() and np.isfinite(X14).all()
    return days["d13"], days["d14"], X13, X14


def history_group(data):
    hl = np.diff(data.history_offsets)
    g = np.select([hl == 0, hl <= 3, hl <= 10], [0, 1, 2], 3)
    return np.repeat(g, data.sizes).astype(np.int64)


def run_xgb(over_nn, d13, X13, X14):
    import xgboost as xgb
    y = d13.labels.astype(np.float32)
    qid = np.repeat(np.arange(d13.n_impressions), d13.sizes)
    es = sd.es_rows(d13)
    nn_col = NAMES.index("z_nrms_catfresh")
    mk = lambda rows, ref=None: xgb.QuantileDMatrix(
        X13[rows], label=y[rows], qid=qid[rows], feature_names=NAMES,
        base_margin=X13[rows, nn_col] if over_nn else None, ref=ref)
    dtr = mk(~es)
    dst = mk(es, dtr)
    booster = xgb.train(s2.XGB_PARAMS, dtr, num_boost_round=3000, evals=[(dst, "early_stop")],
                        early_stopping_rounds=50, verbose_eval=100)
    del dtr, dst
    booster.set_param({"device": "cpu"})                   # data is on the CPU: avoid the device-mismatch copy
    out = np.empty(len(X14), dtype=np.float32)
    for a in range(0, len(X14), 2_000_000):
        out[a:a + 2_000_000] = booster.inplace_predict(
            X14[a:a + 2_000_000], iteration_range=(0, booster.best_iteration + 1),
            base_margin=X14[a:a + 2_000_000, nn_col] if over_nn else None)
    gain = pd.Series(booster.get_score(importance_type="total_gain"))
    return out, {"params": s2.XGB_PARAMS, "base_margin": "z_nrms_catfresh" if over_nn else None,
                 "best_iteration": int(booster.best_iteration), "early_stop_ndcg@10": float(booster.best_score),
                 "gain_share": (gain / gain.sum()).sort_values(ascending=False).round(5).to_dict()}


def run_lgbm(d13, X13, X14):
    import lightgbm as lgb
    es = sd.es_rows(d13)
    es_imp = es[d13.offsets[:-1]]
    y = d13.labels.astype(np.int32)
    dtr = lgb.Dataset(X13[~es], y[~es], group=d13.sizes[~es_imp], feature_name=NAMES, free_raw_data=True)
    dst = lgb.Dataset(X13[es], y[es], group=d13.sizes[es_imp], reference=dtr, free_raw_data=True)
    booster = lgb.train(LGBM_PARAMS, dtr, num_boost_round=1000, valid_sets=[dst], valid_names=["early_stop"],
                        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)])
    del dtr, dst
    out = booster.predict(X14, num_iteration=booster.best_iteration)
    gain = pd.Series(booster.feature_importance("gain"), index=NAMES)
    return out, {"params": LGBM_PARAMS, "best_iteration": int(booster.best_iteration),
                 "early_stop_ndcg@10": float(booster.best_score["early_stop"]["ndcg@10"]),
                 "gain_share": (gain / gain.sum()).sort_values(ascending=False).round(5).to_dict()}


def run_linear(d13, d14, X13, X14):
    import torch
    import torch.nn as nn
    cols = [NAMES.index(n) for n in NAMES if n.startswith("z_") and n != "z_mean"]     # 10 z-scores + z_sd
    used = [NAMES[c] for c in cols]
    Z13, Z14 = np.ascontiguousarray(X13[:, cols]), np.ascontiguousarray(X14[:, cols])
    G13, G14 = history_group(d13), history_group(d14)

    class GroupLinear(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.w = nn.Embedding(4, d)                    # one weight vector per history group
            nn.init.constant_(self.w.weight, 1.0 / d)

        def forward(self, z, g):
            return (self.w(g) * z).sum(-1)

    es = sd.es_rows(d13)
    clicks = np.flatnonzero(d13.labels == 1)
    net, mean, sd_, history = lc.fit_listwise(d13, Z13, G13, clicks[~es[clicks]], clicks[es[clicks]], SEED, 4,
                                              make_net=GroupLinear)
    out = lc.predict_listwise(net, mean, sd_, Z14, G14)
    w = net.w.weight.detach().cpu().numpy() / sd_[None, :]            # weight per raw (unstandardised) input
    weights = {grp: dict(zip(used, np.round(w[k], 4).tolist())) for k, grp in enumerate(["0", "1-3", "4-10", ">10"])}
    return out, {"inputs": used, "groups": ["0", "1-3", "4-10", ">10"], "weights_per_group": weights, **history}


def evaluate(name, d14, scores, notes, folder):
    folder.mkdir(parents=True, exist_ok=True)
    res = me.evaluate(d14, scores, name=name, notes=notes)
    print(group_means(d14, scores).round(4), flush=True)
    for other in BASELINES:
        if other == name:
            continue
        for metric in ("AUC", "nDCG@10"):
            npr.compare("val", name, other, metric).to_csv(
                folder / f"compare_vs_{other}_{metric.replace('@', '')}.csv", index=False)
    return res


def level2(model):
    folder = OUT / model
    if (folder / "info.json").exists():
        sys.exit(f"{folder / 'info.json'} exists; not overwritten")
    start = time.time()
    d13, d14, X13, X14 = load()
    if model in ("xgb_rank", "xgb_over_nn"):
        scores, info = run_xgb(model == "xgb_over_nn", d13, X13, X14)
    elif model == "lgbm_rank":
        scores, info = run_lgbm(d13, X13, X14)
    else:
        scores, info = run_linear(d13, d14, X13, X14)
    scores = np.asarray(scores, dtype=np.float64)
    assert len(scores) == d14.n_candidates and np.isfinite(scores).all()
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "scores_d14.npy", scores.astype(np.float32))
    info["inputs_all"] = NAMES
    info["val"] = evaluate(f"sd_na_l2_{model}", d14, scores,
                           f"stack by day, level 2 without article inputs: {model}, trained on Nov 13, tested on "
                           "Nov 14 (doc 19)", folder)
    info["minutes"] = round((time.time() - start) / 60, 1)
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"{model}: done in {info['minutes']} min", flush=True)


def level3():
    folder = OUT / "level3"
    if (folder / "info.json").exists():
        sys.exit(f"{folder / 'info.json'} exists; not overwritten")
    _, days, _ = sd.load_days()
    d14 = days["d14"]
    paths = {m: (MLP_SCORES if m == "mlp_list" else OUT / m / "scores_d14.npy") for m in MODELS}
    z = [standardise(d14, np.load(p).astype(np.float64)) for p in paths.values()]
    mean = np.mean(z, axis=0)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "mean_d14.npy", mean.astype(np.float32))
    corr = pd.DataFrame(np.corrcoef(np.vstack(z)), index=MODELS, columns=MODELS).round(3)
    corr.to_csv(folder / "correlation_d14.csv")
    print(corr, flush=True)
    res = evaluate("sd_na_l3_mean", d14, mean,
                   "stack by day, level 3: equal mean of the 5 level-2 stackers without article inputs (doc 19)",
                   folder)
    for m in MODELS[1:]:
        for metric in ("AUC", "nDCG@10"):
            npr.compare("val", "sd_na_l3_mean", f"sd_na_l2_{m}", metric).to_csv(
                folder / f"compare_vs_sd_na_l2_{m}_{metric.replace('@', '')}.csv", index=False)
    (folder / "info.json").write_text(json.dumps({"models": MODELS, "val": res}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode in MODELS[1:]:
        level2(mode)
    elif mode == "level3":
        level3()
    else:
        sys.exit(__doc__)
