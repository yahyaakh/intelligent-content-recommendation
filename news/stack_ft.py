'''
The doc 19 stack (no article inputs, five stackers, equal level 3) with the fine-tuned neural model of doc 21 as a
level-1 input. Everything else is doc 19: the same ten level-1 models, the same stackers and settings, the same
early-stopping users. The input sets, the stackers and the comparisons are fixed before any of them is run.

    input sets
        add    the ten doc 19 level-1 z-scores + z_nrms_ft (11), their mean and sd, log(1 + history length),
               log impression size: 15 inputs (main set)
        swap   z_nrms_catfresh replaced by z_nrms_ft (10), their mean and sd, the two size inputs: 14 inputs
    stackers   mlp_list, xgb_rank, xgb_over_nn (base margin z_nrms_catfresh when it is an input, else z_nrms_ft),
               linear, lgbm_rank: settings of stack_noarticle.py / leak_check.py
    level 3    equal mean of the five stackers' scores, each standardised within its impression

    day  (fair Nov 14 estimate, as doc 19): level 1 fit on Nov 9-12; the fine-tuned model is run ftday of
         nrms_finetune.py (Nov 9-12, warm start from the stack's Nov 9-12 neural model, last checkpoint);
         level 2 trained on Nov 13 (10% of users for early stopping: stack_day.es_rows), tested on Nov 14.
         Results (split val): sd_l1_nrms_ft, sdft_<set>_l2_<stacker>, sdft_<set>_l3_mean; compared with doc 19
         (sd_na_l3_mean 0.7007 / 0.4292) and the same stacker of doc 19.
    lb   (leaderboard file): level 1 trained on Nov 9-13 (the doc 19 leaderboard inputs, plus run ft2 of doc 21:
         its Nov 14 scores and its test scores from ft_submit.py); level 2 trained on all of Nov 14 (early
         stopping on the users of stack_level2's es_imp); level 3 written as output/news/submissions/
         stack_ft_<set>_l3/prediction.zip. The upload is done by hand.

Command line (repository root):
    python news/stack_ft.py repro                     # this file's stackers give back doc 19's linear, lgbm_rank
    python news/stack_ft.py level1                    # registers ftday's Nov 14 scores as sd_l1_nrms_ft
    python news/stack_ft.py day <add|swap> <stacker|level3>
    python news/stack_ft.py lb <add|swap> <stacker|level3>

Output: output/news/stack_ft/. Development on Nov 13-14 only; dev is not used.
'''
import json
import sys
import time

import numpy as np
import pandas as pd

import mind_eval as me
import news_protocol as npr
import stack_level1 as s1
import stack_level2 as s2
import stack_day as sd
import stack_noarticle as sn
import leak_check as lc
from ensemble_val import standardise
from hybrid_e import group_means

OUT = me.ROOT / "output" / "news" / "stack_ft"
FT = me.ROOT / "output" / "news" / "nrms_ft"
FT_DAY = FT / "ftday"                                        # Nov 9-12 fine-tune (day split)
FT_VAL = FT / "ft2" / "scores_val.npy"                       # Nov 9-13 fine-tune, Nov 14 scores
STACKERS = ["mlp_list", "xgb_rank", "xgb_over_nn", "linear", "lgbm_rank"]
SIZE_INPUTS = ["log_history_len", "log_impression_size"]
SEED = 42


def level1_names(kind):
    if kind == "add":
        return [f"z_{m}" for m in s1.MODELS] + ["z_nrms_ft"]
    return [("z_nrms_ft" if m == "nrms_catfresh" else f"z_{m}") for m in s1.MODELS]


def input_names(kind):
    return level1_names(kind) + ["z_mean", "z_sd"] + SIZE_INPUTS


def assemble(kind, X17, z_ft):
    """The inputs of `kind` from doc 17's 17-column input matrix (its first ten columns are the level-1 z-scores in
    stack_level1.MODELS order) and the fine-tuned model's z-score."""
    z = {f"z_{m}": X17[:, j] for j, m in enumerate(s1.MODELS)}
    z["z_nrms_ft"] = z_ft
    names = input_names(kind)
    l1 = level1_names(kind)
    X = np.empty((len(X17), len(names)), dtype=np.float32)
    for j, n in enumerate(l1):
        X[:, j] = z[n]
    X[:, len(l1)] = X[:, :len(l1)].mean(axis=1)
    X[:, len(l1) + 1] = X[:, :len(l1)].std(axis=1)
    for n in SIZE_INPUTS:
        X[:, names.index(n)] = X17[:, s2.INPUTS.index(n)]
    assert np.isfinite(X).all()
    return X


def history_group(data, a=0, b=None):
    b = data.n_impressions if b is None else b
    hl = np.diff(data.history_offsets[a:b + 1])
    g = np.select([hl == 0, hl <= 3, hl <= 10], [0, 1, 2], 3)
    return np.repeat(g, data.sizes[a:b]).astype(np.int64)


# ---------------------------------------------------------------------------------------------------- stackers
def fit(stacker, data, X, names, es, save_dir):
    """Train one stacker on data (rows X, early-stopping rows es); returns predict(Z, group) and an info dict."""
    y = data.labels
    info = {}
    if stacker in ("xgb_rank", "xgb_over_nn"):
        import xgboost as xgb
        over = stacker == "xgb_over_nn"
        margin = "z_nrms_catfresh" if "z_nrms_catfresh" in names else "z_nrms_ft"
        nn_col = names.index(margin)
        qid = np.repeat(np.arange(data.n_impressions), data.sizes)
        mk = lambda rows, ref=None: xgb.QuantileDMatrix(
            X[rows], label=y[rows].astype(np.float32), qid=qid[rows], feature_names=names,
            base_margin=X[rows, nn_col] if over else None, ref=ref)
        dtr = mk(~es)
        dst = mk(es, dtr)
        booster = xgb.train(s2.XGB_PARAMS, dtr, num_boost_round=3000, evals=[(dst, "early_stop")],
                            early_stopping_rounds=50, verbose_eval=100)
        del dtr, dst
        booster.set_param({"device": "cpu"})
        it = booster.best_iteration
        booster.save_model(str(save_dir / "model.json"))
        gain = pd.Series(booster.get_score(importance_type="total_gain"))
        info.update({"params": s2.XGB_PARAMS, "base_margin": margin if over else None, "best_iteration": int(it),
                     "early_stop_ndcg@10": float(booster.best_score),
                     "gain_share": (gain / gain.sum()).sort_values(ascending=False).round(5).to_dict()})

        def predict(Z, g):
            out = np.empty(len(Z), dtype=np.float32)
            for a in range(0, len(Z), 2_000_000):
                blk = Z[a:a + 2_000_000]
                out[a:a + 2_000_000] = booster.inplace_predict(blk, iteration_range=(0, it + 1),
                                                               base_margin=blk[:, nn_col] if over else None)
            return out
    elif stacker == "lgbm_rank":
        import lightgbm as lgb
        es_imp = es[data.offsets[:-1]]
        dtr = lgb.Dataset(X[~es], y[~es].astype(np.int32), group=data.sizes[~es_imp], feature_name=names)
        dst = lgb.Dataset(X[es], y[es].astype(np.int32), group=data.sizes[es_imp], reference=dtr)
        booster = lgb.train(sn.LGBM_PARAMS, dtr, num_boost_round=1000, valid_sets=[dst], valid_names=["early_stop"],
                            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)])
        del dtr, dst
        it = booster.best_iteration
        booster.save_model(str(save_dir / "model.txt"), num_iteration=it)
        gain = pd.Series(booster.feature_importance("gain", iteration=it), index=names)
        info.update({"params": sn.LGBM_PARAMS, "best_iteration": int(it),
                     "early_stop_ndcg@10": float(booster.best_score["early_stop"]["ndcg@10"]),
                     "gain_share": (gain / gain.sum()).sort_values(ascending=False).round(5).to_dict()})
        predict = lambda Z, g: booster.predict(Z, num_iteration=it)
    else:
        import torch
        import torch.nn as nn
        clicks = np.flatnonzero(y == 1)
        tr, st = clicks[~es[clicks]], clicks[es[clicks]]
        if stacker == "linear":
            cols = [j for j, n in enumerate(names) if n.startswith("z_") and n != "z_mean"]      # z-scores + z_sd

            class GroupLinear(nn.Module):                   # as stack_noarticle.run_linear
                def __init__(self, d):
                    super().__init__()
                    self.w = nn.Embedding(4, d)
                    nn.init.constant_(self.w.weight, 1.0 / d)

                def forward(self, z, g):
                    return (self.w(g) * z).sum(-1)
            Zl = np.ascontiguousarray(X[:, cols])
            net, mean, sd_, history = lc.fit_listwise(data, Zl, history_group(data), tr, st, SEED, 4,
                                                      make_net=GroupLinear)
            w = net.w.weight.detach().cpu().numpy() / sd_[None, :]
            info["weights_per_group"] = {grp: dict(zip([names[c] for c in cols], np.round(w[k], 4).tolist()))
                                         for k, grp in enumerate(["0", "1-3", "4-10", ">10"])}
            predict = lambda Z, g: lc.predict_listwise(net, mean, sd_, np.ascontiguousarray(Z[:, cols]), g)
        else:                                               # mlp_list: leak_check's listwise MLP, no category
            zeros = np.zeros(len(X), dtype=np.int64)
            net, mean, sd_, history = lc.fit_listwise(data, X, zeros, tr, st, SEED, 1)
            predict = lambda Z, g: lc.predict_listwise(net, mean, sd_, Z, np.zeros(len(Z), dtype=np.int64))
        torch.save({"state": net.state_dict(), "mean": mean, "sd": sd_}, save_dir / "model.pt")
        info.update(history)
    return predict, info


# ---------------------------------------------------------------------------------------------------- day split
def day_inputs(kind, days):
    folder = OUT / "day" / kind
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for k in ("d13", "d14"):
        path = folder / f"inputs_{k}.npy"
        if not path.exists():
            z_ft = standardise(days[k], np.load(FT_DAY / f"scores_{k}.npy").astype(np.float64))
            np.save(path, assemble(kind, np.load(sd.L2D / f"inputs_{k}.npy", mmap_mode="r"), z_ft))
        out[k] = np.load(path)
    return out["d13"], out["d14"]


def doc19_name(stacker):
    return "leak_mlp_noarticle_day" if stacker == "mlp_list" else f"sd_na_l2_{stacker}"


def compare_to(name, others, folder):
    for other in others:
        for metric in ("AUC", "nDCG@10"):
            npr.compare("val", name, other, metric).to_csv(
                folder / f"compare_vs_{other}_{metric.replace('@', '')}.csv", index=False)


def repro():
    """The stacker code of this file on doc 19's own 14 inputs must give back doc 19's linear and lgbm_rank Nov 14
    scores (output/news/stack_day/level2_noarticle/<stacker>/scores_d14.npy)."""
    folder = OUT / "day" / "repro"
    folder.mkdir(parents=True, exist_ok=True)
    _, days, _ = sd.load_days()
    d13, d14 = days["d13"], days["d14"]
    _, _, X13, X14 = sn.load()
    report = {}
    for stacker in ("linear", "lgbm_rank"):
        predict, _ = fit(stacker, d13, X13, sn.NAMES, sd.es_rows(d13), folder)
        got = np.asarray(predict(X14, history_group(d14)), dtype=np.float64)
        saved = np.load(sn.OUT / stacker / "scores_d14.npy").astype(np.float64)
        report[stacker] = {"max_abs_diff": float(np.abs(got - saved).max()),
                           "pearson": float(np.corrcoef(got, saved)[0, 1]),
                           "AUC": me.evaluate(d14, got, save=False, verbose=False)["AUC"],
                           "AUC_saved": me.evaluate(d14, saved, save=False, verbose=False)["AUC"]}
        print(stacker, report[stacker], flush=True)
    (folder / "repro_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def level1():
    folder = OUT / "day" / "level1"
    if (folder / "info.json").exists():
        sys.exit(f"{folder / 'info.json'} exists; not overwritten")
    folder.mkdir(parents=True, exist_ok=True)
    _, days, _ = sd.load_days()
    s = np.load(FT_DAY / "scores_d14.npy").astype(np.float64)
    res = me.evaluate(days["d14"], s, name="sd_l1_nrms_ft",
                      notes="stack by day, level 1: neural model with MiniLM fine-tuned (doc 21, run ftday), "
                            "trained on Nov 9-12, scored on Nov 14")
    compare_to("sd_l1_nrms_ft", ["sd_l1_nrms_catfresh"], folder)
    r13 = me.evaluate(days["d13"], np.load(FT_DAY / "scores_d13.npy").astype(np.float64), save=False, verbose=False)
    (folder / "info.json").write_text(json.dumps({"d14": res, "d13": r13}, indent=2), encoding="utf-8")


def day(kind, stacker):
    folder = OUT / "day" / kind / stacker
    if (folder / "info.json").exists():
        sys.exit(f"{folder / 'info.json'} exists; not overwritten")
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    _, days, _ = sd.load_days()
    d13, d14 = days["d13"], days["d14"]
    names = input_names(kind)
    if stacker == "level3":
        z = [standardise(d14, np.load(OUT / "day" / kind / m / "scores_d14.npy").astype(np.float64))
             for m in STACKERS]
        scores = np.mean(z, axis=0)
        pd.DataFrame(np.corrcoef(np.vstack(z)), index=STACKERS, columns=STACKERS).round(3).to_csv(
            folder / "correlation_d14.csv")
        info = {"stackers": STACKERS}
        name, others = f"sdft_{kind}_l3_mean", ["sd_na_l3_mean", "sd_l1_nrms_ft"]
        notes = f"stack by day with the fine-tuned neural model ({kind}), level 3: equal mean of 5 stackers (doc 21)"
    else:
        X13, X14 = day_inputs(kind, days)
        predict, info = fit(stacker, d13, X13, names, sd.es_rows(d13), folder)
        scores = np.asarray(predict(X14, history_group(d14)), dtype=np.float64)
        name, others = f"sdft_{kind}_l2_{stacker}", [doc19_name(stacker), "sd_na_l3_mean"]
        notes = (f"stack by day with the fine-tuned neural model ({kind}): {stacker}, trained on Nov 13, tested on "
                 "Nov 14 (doc 21)")
    assert len(scores) == d14.n_candidates and np.isfinite(scores).all()
    np.save(folder / "scores_d14.npy", scores.astype(np.float32))
    info["inputs"] = names
    info["val"] = me.evaluate(d14, scores, name=name, notes=notes)
    print(group_means(d14, scores).round(4), flush=True)
    compare_to(name, others, folder)
    info["minutes"] = round((time.time() - start) / 60, 1)
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"day {kind} {stacker}: done in {info['minutes']} min", flush=True)


# ---------------------------------------------------------------------------------------------------- leaderboard
def lb(kind, stacker):
    import stack_leaderboard as slb
    from leaderboard_submit import Block, TEST_SCORES, standardise_chunked
    folder = OUT / "lb" / kind / stacker
    names = input_names(kind)
    test = slb.load_test()
    if stacker == "level3":
        total = np.zeros(test.n_candidates, dtype=np.float64)
        for m in STACKERS:
            total += standardise_chunked(test, np.load(OUT / "lb" / kind / m / "scores_test.npy", mmap_mode="r"))
        total /= len(STACKERS)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "mean_test.npy", total.astype(np.float32))
        me.write_submission(test, total, name=f"stack_ft_{kind}_l3",
                            notes=f"doc 19 stack (no article inputs, 5 stackers, level 3) with the fine-tuned neural "
                                  f"model as a level-1 input ({kind}); level 1 Nov 9-13 (ft2), level 2 all of Nov 14")
        return
    if (folder / "info.json").exists():
        sys.exit(f"{folder / 'info.json'} exists; not overwritten")
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    val, X17 = slb.val_inputs()
    X = assemble(kind, X17, standardise(val, np.load(FT_VAL).astype(np.float64)))
    del X17
    es = np.repeat(np.load(s2.L2 / "es_imp.npy"), val.sizes)
    predict, info = fit(stacker, val, X, names, es, folder)
    del X
    cat = slb.test_categories(test)
    raw = {m: np.load(slb.L1T / f"{m}.npy", mmap_mode="r") for m in s1.MODELS}
    ft_raw = np.load(TEST_SCORES / "nrms_ft_ft2_test.npy", mmap_mode="r")
    assert len(ft_raw) == test.n_candidates
    scores = np.empty(test.n_candidates, dtype=np.float64)
    for a in range(0, test.n_impressions, slb.IMP_CHUNK):
        b = min(a + slb.IMP_CHUNK, test.n_impressions)
        c0, c1 = test.offsets[a], test.offsets[b]
        z_ft = standardise(Block(test.offsets[a:b + 1] - c0), np.asarray(ft_raw[c0:c1], dtype=np.float64))
        Z = assemble(kind, slb.test_inputs_block(test, a, b, raw, cat), z_ft)
        scores[c0:c1] = predict(Z, history_group(test, a, b))
    assert np.isfinite(scores).all()
    np.save(folder / "scores_test.npy", scores.astype(np.float32))
    info.update({"inputs": names, "trained_on": "all Nov 14 impressions; 10% of users for early stopping",
                 "level1": "doc 17 models trained on Nov 9-13 (stack_leaderboard.py) + nrms_ft_ft2 (doc 21)",
                 "minutes": round((time.time() - start) / 60, 1)})
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"lb {kind} {stacker}: test scores written ({info['minutes']} min)", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["level1"]:
        level1()
    elif args == ["repro"]:
        repro()
    elif len(args) == 3 and args[0] in ("day", "lb") and args[1] in ("add", "swap") \
            and args[2] in STACKERS + ["level3"]:
        (day if args[0] == "day" else lb)(args[1], args[2])
    else:
        sys.exit(__doc__)
