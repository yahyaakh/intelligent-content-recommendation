'''
The doc 19 stack (no article inputs, five stackers, equal level 3) on the hidden MIND test set (leaderboard).

Built as it would be used: level 1 = the ten doc 17 models as trained on Nov 9-13 (test scores from
stack_leaderboard.py level1, mlp refit there); level 2 = the five doc 19 stackers with the doc 19 settings, trained on
ALL of Nov 14 (early stopping on the same 10% of Nov 14 users as stack_leaderboard.py); level 3 = equal mean of the
five test scores, each standardised within its impression. The MLP stacker was already trained this way
(stack_leaderboard.py level2 noarticle, leaderboard 0.6970); its test scores are reused.

Command line (repository root):
    python news/stack_noarticle_lb.py <xgb_rank|xgb_over_nn|linear|lgbm_rank>
    python news/stack_noarticle_lb.py level3        # writes the level-3 and the linear submissions

Output: output/news/stack_lb/noarticle/<model>/scores_test.npy; submissions
output/news/submissions/stack_na_l3_mean/ and stack_na_l2_linear/.
'''
import json
import sys
import time

import numpy as np
import pandas as pd

import mind_eval as me
import stack_level1 as s1
import stack_level2 as s2
import stack_leaderboard as slb
import stack_noarticle as sn
import leak_check as lc
from leaderboard_submit import Block, standardise_chunked

OUT = slb.OUT / "noarticle"
NAMES = sn.NAMES
COLS = [s2.INPUTS.index(n) for n in NAMES]
LIN = [NAMES.index(n) for n in NAMES if n.startswith("z_") and n != "z_mean"]
MLP_TEST = slb.OUT / "stack_l2_nov14_noarticle" / "scores_test.npy"
SEED = 42


def group_of(data, a=0, b=None):
    b = data.n_impressions if b is None else b
    hl = np.diff(data.history_offsets[a:b + 1])
    g = np.select([hl == 0, hl <= 3, hl <= 10], [0, 1, 2], 3)
    return np.repeat(g, data.sizes[a:b]).astype(np.int64)


def train(model, save_dir=None):
    """Train one stacker on all of Nov 14; returns a function scoring a (rows, 14) input block (+ history group).
    save_dir: if given, the trained model is saved there (stack_freeze.py)."""
    val, X = slb.val_inputs()
    X = np.ascontiguousarray(X[:, COLS])
    assert np.isfinite(X).all()
    es_imp = np.load(s2.L2 / "es_imp.npy")
    es = np.repeat(es_imp, val.sizes)
    y = val.labels
    info = {}
    if model in ("xgb_rank", "xgb_over_nn"):
        import xgboost as xgb
        over = model == "xgb_over_nn"
        nn_col = NAMES.index("z_nrms_catfresh")
        qid = np.repeat(np.arange(val.n_impressions), val.sizes)
        mk = lambda rows, ref=None: xgb.QuantileDMatrix(
            X[rows], label=y[rows].astype(np.float32), qid=qid[rows], feature_names=NAMES,
            base_margin=X[rows, nn_col] if over else None, ref=ref)
        dtr = mk(~es)
        dst = mk(es, dtr)
        booster = xgb.train(s2.XGB_PARAMS, dtr, num_boost_round=3000, evals=[(dst, "early_stop")],
                            early_stopping_rounds=50, verbose_eval=100)
        del dtr, dst
        booster.set_param({"device": "cpu"})
        it = booster.best_iteration
        if save_dir is not None:
            booster.save_model(str(save_dir / "model.json"))
        info.update({"best_iteration": int(it), "early_stop_ndcg@10": float(booster.best_score)})
        predict = lambda Z, g: booster.inplace_predict(Z, iteration_range=(0, it + 1),
                                                       base_margin=Z[:, nn_col] if over else None)
    elif model == "lgbm_rank":
        import lightgbm as lgb
        dtr = lgb.Dataset(X[~es], y[~es].astype(np.int32), group=val.sizes[~es_imp], feature_name=NAMES)
        dst = lgb.Dataset(X[es], y[es].astype(np.int32), group=val.sizes[es_imp], reference=dtr)
        booster = lgb.train(sn.LGBM_PARAMS, dtr, num_boost_round=1000, valid_sets=[dst], valid_names=["early_stop"],
                            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)])
        del dtr, dst
        it = booster.best_iteration
        if save_dir is not None:
            booster.save_model(str(save_dir / "model.txt"), num_iteration=it)
        info.update({"best_iteration": int(it), "early_stop_ndcg@10": float(booster.best_score["early_stop"]["ndcg@10"])})
        predict = lambda Z, g: booster.predict(Z, num_iteration=it)
    else:
        import torch
        import torch.nn as nn

        class GroupLinear(nn.Module):                       # as stack_noarticle.run_linear
            def __init__(self, d):
                super().__init__()
                self.w = nn.Embedding(4, d)
                nn.init.constant_(self.w.weight, 1.0 / d)

            def forward(self, z, g):
                return (self.w(g) * z).sum(-1)
        Zl = np.ascontiguousarray(X[:, LIN])
        clicks = np.flatnonzero(y == 1)
        net, mean, sd_, history = lc.fit_listwise(val, Zl, group_of(val), clicks[~es[clicks]], clicks[es[clicks]],
                                                  SEED, 4, make_net=GroupLinear)
        w = net.w.weight.detach().cpu().numpy() / sd_[None, :]
        if save_dir is not None:
            torch.save({"state": net.state_dict(), "mean": mean, "sd": sd_}, save_dir / "model.pt")
        info.update(history)
        info["weights_per_group"] = {grp: dict(zip([NAMES[c] for c in LIN], np.round(w[k], 4).tolist()))
                                     for k, grp in enumerate(["0", "1-3", "4-10", ">10"])}
        predict = lambda Z, g: lc.predict_listwise(net, mean, sd_, np.ascontiguousarray(Z[:, LIN]), g)
    del X, val
    return predict, info


def level2(model):
    folder = OUT / model
    if (folder / "info.json").exists():
        sys.exit(f"{folder / 'info.json'} exists; not overwritten")
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    predict, info = train(model)
    print(f"{model} trained on all of Nov 14: {json.dumps({k: v for k, v in info.items() if k != 'weights_per_group'})}",
          flush=True)
    test = slb.load_test()
    cat = slb.test_categories(test)
    raw = {m: np.load(slb.L1T / f"{m}.npy", mmap_mode="r") for m in s1.MODELS}
    scores = np.empty(test.n_candidates, dtype=np.float64)
    for a in range(0, test.n_impressions, slb.IMP_CHUNK):
        b = min(a + slb.IMP_CHUNK, test.n_impressions)
        Z = np.ascontiguousarray(slb.test_inputs_block(test, a, b, raw, cat)[:, COLS])
        scores[test.offsets[a]:test.offsets[b]] = predict(Z, group_of(test, a, b))
    assert np.isfinite(scores).all()
    np.save(folder / "scores_test.npy", scores.astype(np.float32))
    info.update({"inputs": NAMES, "trained_on": "all Nov 14 impressions; 10% of users for early stopping",
                 "level1": "doc 17 models trained on Nov 9-13 (stack_leaderboard.py)",
                 "minutes": round((time.time() - start) / 60, 1)})
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"{model}: test scores written ({info['minutes']} min)", flush=True)


def level3():
    test = slb.load_test()
    paths = {m: (MLP_TEST if m == "mlp_list" else OUT / m / "scores_test.npy") for m in sn.MODELS}
    total = np.zeros(test.n_candidates, dtype=np.float64)
    for m, p in paths.items():
        z = standardise_chunked(test, np.load(p, mmap_mode="r"))
        total += z
        del z
    total /= len(paths)
    np.save(OUT / "level3_mean_test.npy", total.astype(np.float32))
    me.write_submission(test, total, name="stack_na_l3_mean",
                        notes="doc 19 level 3: equal mean of the 5 no-article stackers (mlp_list, xgb_rank, "
                              "xgb_over_nn, linear, lgbm_rank), level 2 trained on all of Nov 14, level 1 Nov 9-13")
    lin = np.load(paths["linear"]).astype(np.float64)
    me.write_submission(test, lin, name="stack_na_l2_linear",
                        notes="doc 19 linear stacker (no article inputs), trained on all of Nov 14, level 1 Nov 9-13")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode in ("xgb_rank", "xgb_over_nn", "linear", "lgbm_rank"):
        level2(mode)
    elif mode == "level3":
        level3()
    else:
        sys.exit(__doc__)
