'''
The doc 18 stackers on the hidden MIND test set (leaderboard).

Question: the user-split stacker (l2_mlp_list, val AUC 0.7461) was judged to leak, because it was trained and
tested on the same day (Nov 14). On the leaderboard no test label is known, so a stacker can only be trained on an
earlier day. Here the same stacker is trained on ALL of Nov 14 (the day its val score came from) and applied to the
test week (Nov 16-22). If 0.7461 was real skill, its leaderboard score should be near that; if it was same-day
article information, it should fall back to about the level of its level-1 models.

    level 1   the ten models of doc 17, as trained on Nov 9-13 (no refit); each scores the test split.
              Every model is first checked on val: the same code must reproduce its saved val scores.
              mlp and logreg did not keep their weights, so they are retrained with the same code, settings and
              seed (`nnrefit`); their new val scores are checked against the saved ones.
    level 2   the listwise MLP stacker (stack_level2.mlp_oof settings), trained on all Nov 14 impressions (10% of
              users for early stopping, as before), two input sets:
                full        the 17 inputs of l2_mlp_list (the "leaky" model)
                noarticle   without cum_ctr, age_hours, category (leak_check.py; honest val 0.6988 when trained a
                            day earlier)

Command line (repository root):
    python news/stack_leaderboard.py nnrefit
    python news/stack_leaderboard.py level1 <model>      # pop content lgbm15 lgbm_mono nrms_catfresh nrms_base
                                                         # xgb_rank lgbm_binary mlp logreg
    python news/stack_leaderboard.py level2 <full|noarticle>

Output: output/news/stack_lb/; submissions output/news/submissions/stack_l2_nov14_<set>/prediction.zip.
'''
import json
import sys
import time

import numpy as np

import mind_eval as me
import news_protocol as npr
import lgbm_val as lv
import stack_level1 as s1
import stack_level2 as s2
import leak_check as lc
from ensemble_val import standardise
from hybrid_e import load_embeddings, content_scores
from leaderboard_submit import Block, TEST_SCORES, CHUNK

OUT = me.ROOT / "output" / "news" / "stack_lb"
L1T = OUT / "level1_test"
NN = OUT / "nn_refit"
IMP_CHUNK = 100_000
SEED = 42


def load_test():
    return me.load_impressions("test")


def test_categories(test):
    return (lv.load_categories()[test.candidates] + 1).astype(np.int64)       # as stack_level1.build_features


def test_numeric(a, b):
    """The 17 numeric level-1 inputs (stack_level1.NUMERIC) of test rows a:b."""
    X = np.empty((b - a, len(s1.NUMERIC)), dtype=np.float32)
    X[:, :5] = np.load(me.ROOT / "output" / "news" / "features" / "minilm5_test.npy", mmap_mode="r")[a:b]
    for j, name in enumerate(lv.POP_FEATURES + s1.EXTRA, start=5):
        X[:, j] = np.load(s1.FEATURES / f"{name}_test.npy", mmap_mode="r")[a:b]
    return X


def val_check(name, s, saved, tol=1e-4):
    diff = float(np.abs(np.asarray(s, dtype=np.float64) - np.asarray(saved, dtype=np.float64)).max())
    print(f"{name}: val check max |diff| = {diff:.2e}", flush=True)
    assert diff < tol, f"{name} does not reproduce its saved val scores"
    return diff


# ---------------------------------------------------------------------------------------------------- level 1
def nn_refit():
    """Retrain mlp and logreg exactly as in doc 17 (same data, settings, seed), keeping the weights this time."""
    NN.mkdir(parents=True, exist_ok=True)
    for name, hidden in (("mlp", [256, 128]), ("logreg", [])):
        out, info = s1.train_torch(hidden, save_path=NN / f"{name}.pt")
        saved = np.load(s1.L1 / name / "scores_val.npy")
        new = out["val"]
        np.save(NN / f"{name}_scores_val.npy", new)
        val, _ = s1.load_val()
        res = me.evaluate(val, new.astype(np.float64), save=False, verbose=False)
        info.update({"max_abs_diff_vs_saved_val": float(np.abs(new - saved).max()), "val": res})
        (NN / f"{name}_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        print(f"{name}: refit val AUC {res['AUC']:.4f}; max |diff| vs saved val scores "
              f"{info['max_abs_diff_vs_saved_val']:.2e}", flush=True)


def level1(name):
    path = L1T / f"{name}.npy"
    if path.exists():
        sys.exit(f"{path} exists; not overwritten")
    L1T.mkdir(parents=True, exist_ok=True)
    start = time.time()
    test = load_test()
    n = test.n_candidates
    info = {"model": name}
    if name == "pop":
        out = np.asarray(np.load(s1.FEATURES / "cum_ctr_test.npy", mmap_mode="r"), dtype=np.float32)
    elif name == "lgbm_mono":
        out = np.asarray(np.load(TEST_SCORES / "m6_test.npy", mmap_mode="r"), dtype=np.float64)
    elif name == "nrms_catfresh":
        out = np.asarray(np.load(TEST_SCORES / "m8_test.npy", mmap_mode="r"), dtype=np.float64)
    elif name == "content":
        vectors, row_of = load_embeddings()
        val, slot_val = s1.load_val()
        saved = np.load(s1.FEATURES / "content_mean_train.npy", mmap_mode="r")[slot_val]
        info["val_check"] = val_check(name, content_scores(val, vectors, row_of), saved)
        del val, saved
        out = content_scores(test, vectors, row_of)
    elif name == "nrms_base":
        import nrms_user as nu
        import torch
        vectors, row_of = load_embeddings()
        table, lookup = nu.article_table(vectors), row_of + 1
        base_info = json.loads((nu.OUT / "info.json").read_text(encoding="utf-8"))
        model = nu.new_model(table, nu.VARIANTS["base"], SEED)
        model.load_state_dict(torch.load(nu.OUT / f"epoch{base_info['best_epoch']}.pt", map_location=nu.DEVICE))
        val, _ = s1.load_val()
        info["val_check"] = val_check(name, nu.score(model, table, lookup, val), np.load(nu.OUT / "scores_val.npy"))
        del val
        out = nu.score(model, table, lookup, test)
    else:
        Xv = np.load(s1.FEAT / "X_val.npy", mmap_mode="r")
        cv = np.load(s1.FEAT / "cat_val.npy", mmap_mode="r")
        cat = test_categories(test)
        if name in ("mlp", "logreg"):
            import torch
            ck = torch.load(NN / f"{name}.pt", map_location="cpu")
            net = s1.torch_net(ck["hidden"], ck["n_inputs"], ck["n_cat"])
            net.load_state_dict(ck["state"])
            net.eval()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            net.to(dev)
            unseen = cat >= ck["n_cat"]
            info["test_slots_unseen_category"] = int(unseen.sum())
            cat[unseen] = 0

            def predict(X, c):
                Z, _ = s1.nn_inputs(X, ck["stats"])
                with torch.no_grad():
                    return net(torch.from_numpy(Z).to(dev), torch.from_numpy(np.asarray(c, dtype=np.int64)).to(dev)
                               ).cpu().numpy()
            saved = np.load(NN / f"{name}_scores_val.npy")
        elif name == "xgb_rank":
            import xgboost as xgb
            booster = xgb.Booster()
            booster.load_model(str(s1.L1 / "xgb_rank" / "model.json"))
            it = json.loads((s1.L1 / "xgb_rank" / "info.json").read_text(encoding="utf-8"))["best_iteration"]
            predict = lambda X, c: booster.inplace_predict(np.hstack([X, np.asarray(c, dtype=np.float32)[:, None]]),
                                                           iteration_range=(0, it + 1))
            saved = np.load(s1.L1 / name / "scores_val.npy")
        elif name == "lgbm_binary":
            import lightgbm as lgb
            booster = lgb.Booster(model_file=str(s1.L1 / "lgbm_binary" / "model.txt"))
            it = json.loads((s1.L1 / "lgbm_binary" / "info.json").read_text(encoding="utf-8"))["best_iteration"]
            predict = lambda X, c: booster.predict(np.hstack([X, np.asarray(c, dtype=np.float32)[:, None]]),
                                                   num_iteration=it)
            saved = np.load(s1.L1 / name / "scores_val.npy")
        elif name == "lgbm15":
            import lightgbm as lgb
            booster = lgb.Booster(model_file=str(lv.MODEL))
            assert booster.feature_name() == lv.MINILM_FEATURES + lv.POP_FEATURES
            predict = lambda X, c: booster.predict(X[:, :15])
            saved = np.load(s1.L1 / name / "scores_val.npy")
        else:
            sys.exit(__doc__)
        k = 2_000_000                                      # val check on the first 2 million val rows
        info["val_check"] = val_check(name, predict(np.asarray(Xv[:k]), np.asarray(cv[:k])), saved[:k])
        out = np.empty(n, dtype=np.float64)
        for a in range(0, n, CHUNK):
            b = min(a + CHUNK, n)
            out[a:b] = predict(test_numeric(a, b), cat[a:b])
            print(f"  {b:,}/{n:,}", flush=True)
    out = np.asarray(out, dtype=np.float64)
    assert len(out) == n and np.isfinite(out).all(), name
    np.save(path, out.astype(np.float32) if name in ("pop", "content") else out)
    info["minutes"] = round((time.time() - start) / 60, 1)
    (L1T / f"{name}_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{name}: test scores written ({info['minutes']} min)", flush=True)


# ---------------------------------------------------------------------------------------------------- level 2
def val_inputs():
    """The 17 level-2 inputs on Nov 14, as stack_level2.build_inputs, with the refit mlp/logreg val scores (the
    models whose test scores are used)."""
    val, _ = s1.load_val()
    X = np.load(s2.L2 / "inputs_val.npy")
    for j, m in enumerate(s1.MODELS):
        path = NN / f"{m}_scores_val.npy" if m in ("mlp", "logreg") else s1.L1 / m / "scores_val.npy"
        X[:, j] = standardise(val, np.load(path).astype(np.float64))
    z = X[:, :len(s1.MODELS)]
    X[:, s2.INPUTS.index("z_mean")] = z.mean(axis=1)
    X[:, s2.INPUTS.index("z_sd")] = z.std(axis=1)
    return val, X


def test_inputs_block(test, a, b, raw, cat):
    """The 17 level-2 inputs of test impressions a:b."""
    c0, c1 = test.offsets[a], test.offsets[b]
    blk = Block(test.offsets[a:b + 1] - c0)
    X = np.empty((c1 - c0, len(s2.INPUTS)), dtype=np.float32)
    for j, m in enumerate(s1.MODELS):
        X[:, j] = standardise(blk, np.asarray(raw[m][c0:c1], dtype=np.float64))
    z = X[:, :len(s1.MODELS)]
    X[:, s2.INPUTS.index("z_mean")] = z.mean(axis=1)
    X[:, s2.INPUTS.index("z_sd")] = z.std(axis=1)
    X[:, s2.INPUTS.index("log_history_len")] = np.repeat(np.log1p(np.diff(test.history_offsets[a:b + 1])), blk.sizes)
    X[:, s2.INPUTS.index("log_impression_size")] = np.repeat(np.log(blk.sizes), blk.sizes)
    X[:, s2.INPUTS.index("cum_ctr")] = np.load(s1.FEATURES / "cum_ctr_test.npy", mmap_mode="r")[c0:c1]
    X[:, s2.INPUTS.index("age_hours")] = np.load(s1.FEATURES / "age_hours_test.npy", mmap_mode="r")[c0:c1]
    X[:, s2.INPUTS.index("category")] = cat[c0:c1]
    return X


def level2(input_set):
    name = f"stack_l2_nov14_{input_set}"
    folder = OUT / name
    if (folder / "info.json").exists():
        sys.exit(f"{folder / 'info.json'} exists; not overwritten")
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    names = s2.INPUTS if input_set == "full" else lc.SETS["noarticle"]
    n_cat = int(lv.load_categories().max()) + 2             # every category code of train, dev and test (+1 shift)

    val, X = val_inputs()
    assert np.isfinite(X).all()
    Z, C = lc.prep(X, names)
    del X
    es = np.load(s2.L2 / "es_imp.npy")                      # the early-stopping users of the leaky run
    imp_of_row = np.repeat(np.arange(val.n_impressions), val.sizes)
    clicks = np.flatnonzero(val.labels == 1)
    ci = imp_of_row[clicks]
    net, mean, sd_, history = lc.fit_listwise(val, Z, C, clicks[~es[ci]], clicks[es[ci]], SEED, n_cat)
    del Z, C, imp_of_row, val
    print(f"trained on all of Nov 14: {history}", flush=True)
    test = load_test()
    cat = test_categories(test)
    assert cat.max() < n_cat

    raw = {m: np.load(L1T / f"{m}.npy", mmap_mode="r") for m in s1.MODELS}
    scores = np.empty(test.n_candidates, dtype=np.float64)
    for a in range(0, test.n_impressions, IMP_CHUNK):
        b = min(a + IMP_CHUNK, test.n_impressions)
        Zt, Ct = lc.prep(test_inputs_block(test, a, b, raw, cat), names)
        scores[test.offsets[a]:test.offsets[b]] = lc.predict_listwise(net, mean, sd_, Zt, Ct)
    assert np.isfinite(scores).all()
    np.save(folder / "scores_test.npy", scores.astype(np.float32))
    info = {"inputs": names, "trained_on": "all Nov 14 (val) impressions; 10% of users for early stopping",
            "level1": "doc 17 models trained on Nov 9-13 (mlp, logreg refit identically)", **history,
            "minutes": round((time.time() - start) / 60, 1)}
    (folder / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    me.write_submission(test, scores, name=name,
                        notes=f"doc 18 listwise MLP stacker, inputs {input_set}, trained on all of Nov 14; "
                              "level 1 = doc 17 models trained on Nov 9-13")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else ""
    if mode == "nnrefit":
        nn_refit()
    elif mode == "level1" and arg in s1.MODELS:
        level1(arg)
    elif mode == "level2" and arg in ("full", "noarticle"):
        level2(arg)
    else:
        sys.exit(__doc__)
