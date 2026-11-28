'''
Scoring code for the pre-registered final test on MIND dev (Nov 15): M1-M6, M8 and the frozen stack M9 (M7 and the
LLM methods are not in the final test). M1 = cum_ctr, M2 = content, M4 = lgbm15, M6 = lgbm_mono and M8 =
nrms_catfresh are level-1 models of the stack; M3 (Hybrid E) and M5 (switch) are built from them with the settings
of pre-registration §3.

One code path for every split. Only the split name changes which impressions and which feature files are read
(output/news/features/<name>_<split>.npy):

    level 1   the ten doc 17 models as trained on Nov 9-13 (the files hashed in stack_lb/frozen/manifest.json):
              the same model code as the test-week scoring (leaderboard_submit.py, stack_leaderboard.py level1)
    level 2   the five frozen stackers of stack_freeze.py, loaded from their saved files
    level 3   M9 = equal mean of the five level-2 scores, each standardised within its impression
    M8        = the nrms_catfresh level-1 score (seed average of the three saved models)

Modes (repository root):
    python news/dev_scoring.py check [n]    the whole pipeline on the first n test impressions (default 20,000),
                                            compared with the stored test-week scores of every model (level1_test,
                                            frozen level 2 and level 3), and the MiniLM features with
                                            features/minilm5_test.npy. Touches no dev data.
    python news/dev_scoring.py checkval     the same code on Nov 14 (val): every level-1 model against its saved
                                            val scores, and M1-M6, M8 against their saved val runs (per impression,
                                            every metric). Touches no dev data.
    python news/dev_scoring.py dev         the final scoring of dev. Refuses unless the pre-registration status is
                                            FROZEN and every frozen model file matches its SHA-256 in the manifest.
                                            Writes scores only (output/news/final_test/dev_scores/); it never reads
                                            dev labels and never evaluates. Evaluation is a separate, later step.

Every model is the one trained on Nov 9-13 (pre-registration §1 (b): no refit); M9's level 2 on Nov 14.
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
import stack_level2 as s2
import stack_leaderboard as slb
import stack_noarticle as sn
import stack_noarticle_lb as snl
import stack_freeze as sf
import leak_check as lc
import leaderboard_submit as ls
from ensemble_val import standardise
from hybrid_e import load_embeddings, content_scores

FEATURES = me.ROOT / "output" / "news" / "features"
PREREG = me.ROOT / "output" / "news" / "final_test" / "preregistration.md"
DEV_OUT = me.ROOT / "output" / "news" / "final_test" / "dev_scores"
CHECK_OUT = me.ROOT / "output" / "news" / "final_test" / "dev_scoring_check.json"
VAL_CHECK_OUT = me.ROOT / "output" / "news" / "final_test" / "dev_scoring_check_val.json"
CHUNK = 2_000_000


# ---------------------------------------------------------------------------------------------------- inputs
class Split:
    """The impressions to score (all of a split, or its first n impressions) and their feature columns.
    "val" = the Nov 14 impressions of train (news_protocol.val_mask); its features are the val rows of *_train.npy."""

    def __init__(self, split, n=None):
        self.split, self._cache = split, {}
        if split == "val":
            train = me.load_impressions("train")
            mask = npr.val_mask(train)
            self.slot_mask = np.repeat(mask, train.sizes)
            data = npr.subset(train, mask, "val")
            del train
        else:
            data = me.load_impressions(split)
        if n is not None:
            keep = np.zeros(data.n_impressions, dtype=bool)
            keep[:n] = True
            data = npr.subset(data, keep, split)
        self.data, self.n_slots = data, data.n_candidates

    def feat(self, name):
        if self.split == "val":
            if name not in self._cache:
                self._cache[name] = np.asarray(np.load(FEATURES / f"{name}_train.npy", mmap_mode="r")[self.slot_mask])
            return self._cache[name][:self.n_slots]
        x = np.load(FEATURES / f"{name}_{self.split}.npy", mmap_mode="r")
        return x[:self.n_slots]                            # the first impressions are the first slots

    def categories(self):
        return (lv.load_categories()[self.data.candidates] + 1).astype(np.int64)   # as stack_level1.build_features


def minilm5(sp, vectors, row_of):
    """The 5 MiniLM features (lgbm_val.minilm_features, as for test in leaderboard_submit.minilm_test)."""
    path = FEATURES / f"minilm5_{sp.split}.npy"
    if sp.split == "dev" and path.exists():
        X = np.load(path, mmap_mode="r")
        assert X.shape == (sp.n_slots, 5)
        return X
    start = time.time()
    X = lv.minilm_features(sp.data, vectors, row_of, lv.load_categories())
    print(f"MiniLM features: {time.time() - start:.0f}s", flush=True)
    if sp.split == "dev":
        np.save(path, X)
    return X


def numeric(sp, X5, a, b):
    """The 17 numeric level-1 inputs (stack_level1.NUMERIC) of rows a:b (as stack_leaderboard.test_numeric)."""
    X = np.empty((b - a, len(s1.NUMERIC)), dtype=np.float32)
    X[:, :5] = X5[a:b]
    for j, name in enumerate(lv.POP_FEATURES + s1.EXTRA, start=5):
        X[:, j] = sp.feat(name)[a:b]
    return X


# ---------------------------------------------------------------------------------------------------- level 1
def m8_scores(sp):
    """M8: mean of the within-impression standardised scores of the three saved seed models (as m8_test_scores)."""
    import nrms_user as nu
    data = sp.data
    models, table, lookup, stats = ls.m8_models()
    assert data.candidates.max() < len(lookup) and (lookup[data.candidates] > 0).all(), "article without vector"
    assert data.history.max() < len(lookup) and (lookup[data.history] > 0).all(), "history article without vector"
    pop = ls.fresh_with_stats(sp.feat, None, stats)
    assert len(pop) == sp.n_slots
    total = np.zeros(sp.n_slots, dtype=np.float64)
    for seed, model in models.items():
        s = nu.score(model, table, lookup, data, pop)
        assert np.isfinite(s).all()
        total += ls.standardise_chunked(data, s)
    return total / len(models)


def level1(sp):
    """Raw scores of the ten level-1 models, in s1.MODELS order (dtypes as the stored test-week scores)."""
    import lightgbm as lgb
    import torch
    import xgboost as xgb
    import nrms_user as nu
    data, n = sp.data, sp.n_slots
    vectors, row_of = load_embeddings()
    X5 = minilm5(sp, vectors, row_of)
    cat = sp.categories()
    out = {"pop": np.asarray(sp.feat("cum_ctr"), dtype=np.float32),
           "content": content_scores(data, vectors, row_of)}

    m6 = lgb.Booster(model_file=str(ls.MODELS["m6"]["file"]))
    assert m6.feature_name() == lv.MINILM_FEATURES + ["cum_ctr"]
    cum = sp.feat("cum_ctr")
    out["lgbm_mono"] = np.concatenate([
        m6.predict(np.hstack([np.asarray(X5[a:a + CHUNK]), np.asarray(cum[a:a + CHUNK], dtype=np.float32)[:, None]]))
        for a in range(0, n, CHUNK)]).astype(np.float64)

    out["nrms_catfresh"] = m8_scores(sp)

    table, lookup = nu.article_table(vectors), row_of + 1
    base_info = json.loads((nu.OUT / "info.json").read_text(encoding="utf-8"))
    base = nu.new_model(table, nu.VARIANTS["base"], slb.SEED)
    base.load_state_dict(torch.load(nu.OUT / f"epoch{base_info['best_epoch']}.pt", map_location=nu.DEVICE))
    out["nrms_base"] = nu.score(base, table, lookup, data).astype(np.float64)

    lgbm15 = lgb.Booster(model_file=str(lv.MODEL))
    assert lgbm15.feature_name() == lv.MINILM_FEATURES + lv.POP_FEATURES
    xr = xgb.Booster()
    xr.load_model(str(s1.L1 / "xgb_rank" / "model.json"))
    xr_it = json.loads((s1.L1 / "xgb_rank" / "info.json").read_text(encoding="utf-8"))["best_iteration"]
    lb = lgb.Booster(model_file=str(s1.L1 / "lgbm_binary" / "model.txt"))
    lb_it = json.loads((s1.L1 / "lgbm_binary" / "info.json").read_text(encoding="utf-8"))["best_iteration"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {}
    for name in ("mlp", "logreg"):
        ck = torch.load(slb.NN / f"{name}.pt", map_location="cpu")
        net = s1.torch_net(ck["hidden"], ck["n_inputs"], ck["n_cat"])
        net.load_state_dict(ck["state"])
        net.eval()
        nets[name] = (net.to(dev), ck)
    for m in ("lgbm15", "xgb_rank", "lgbm_binary", "mlp", "logreg"):
        out[m] = np.empty(n, dtype=np.float64)
    for a in range(0, n, CHUNK):
        b = min(a + CHUNK, n)
        X = numeric(sp, X5, a, b)
        Xc = np.hstack([X, np.asarray(cat[a:b], dtype=np.float32)[:, None]])
        out["lgbm15"][a:b] = lgbm15.predict(X[:, :15])
        out["xgb_rank"][a:b] = xr.inplace_predict(Xc, iteration_range=(0, xr_it + 1))
        out["lgbm_binary"][a:b] = lb.predict(Xc, num_iteration=lb_it)
        for name, (net, ck) in nets.items():
            c = cat[a:b].copy()
            c[c >= ck["n_cat"]] = 0                        # a category unseen in training, as for test
            Z, _ = s1.nn_inputs(X, ck["stats"])
            with torch.no_grad():
                out[name][a:b] = net(torch.from_numpy(Z).to(dev), torch.from_numpy(c).to(dev)).cpu().numpy()
    for m in s1.MODELS:
        assert len(out[m]) == n and np.isfinite(out[m]).all(), m
    return {m: out[m] for m in s1.MODELS}


# ---------------------------------------------------------------------------------------------------- level 2, 3
def inputs_block(sp, a, b, raw, cat):
    """The 17 level-2 inputs of impressions a:b (as stack_leaderboard.test_inputs_block)."""
    data = sp.data
    c0, c1 = data.offsets[a], data.offsets[b]
    blk = ls.Block(data.offsets[a:b + 1] - c0)
    X = np.empty((c1 - c0, len(s2.INPUTS)), dtype=np.float32)
    for j, m in enumerate(s1.MODELS):
        X[:, j] = standardise(blk, np.asarray(raw[m][c0:c1], dtype=np.float64))
    z = X[:, :len(s1.MODELS)]
    X[:, s2.INPUTS.index("z_mean")] = z.mean(axis=1)
    X[:, s2.INPUTS.index("z_sd")] = z.std(axis=1)
    X[:, s2.INPUTS.index("log_history_len")] = np.repeat(np.log1p(np.diff(data.history_offsets[a:b + 1])), blk.sizes)
    X[:, s2.INPUTS.index("log_impression_size")] = np.repeat(np.log(blk.sizes), blk.sizes)
    X[:, s2.INPUTS.index("cum_ctr")] = sp.feat("cum_ctr")[c0:c1]
    X[:, s2.INPUTS.index("age_hours")] = sp.feat("age_hours")[c0:c1]
    X[:, s2.INPUTS.index("category")] = cat[c0:c1]
    return X


def frozen_stackers():
    """The five frozen level-2 models, each as a function of (17-input block, history groups)."""
    import lightgbm as lgb
    import torch
    import torch.nn as nn
    import xgboost as xgb
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    F = sf.FROZEN
    names = snl.NAMES
    nn_col = names.index("z_nrms_catfresh")
    out = {}

    class Net(nn.Module):                                  # leak_check.fit_listwise
        def __init__(self, d, n_cat):
            super().__init__()
            self.cat = nn.Embedding(n_cat, 8)
            self.body = nn.Sequential(nn.Linear(d + 8, 128), nn.ReLU(), nn.Dropout(0.1),
                                      nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, z, c):
            return self.body(torch.cat([z, self.cat(c)], dim=-1)).squeeze(-1)

    class GroupLinear(nn.Module):                          # stack_noarticle_lb.train
        def __init__(self, d):
            super().__init__()
            self.w = nn.Embedding(4, d)

        def forward(self, z, g):
            return (self.w(g) * z).sum(-1)

    ck = torch.load(F / "mlp_list" / "model.pt", map_location="cpu", weights_only=False)
    mlp = Net(len(names), ck["n_cat"])
    mlp.load_state_dict(ck["state"])
    mlp.to(dev).eval()
    out["mlp_list"] = lambda X, g, ck=ck: lc.predict_listwise(mlp, ck["mean"], ck["sd"], *lc.prep(X, names))

    ck_l = torch.load(F / "linear" / "model.pt", map_location="cpu", weights_only=False)
    lin = GroupLinear(len(snl.LIN))
    lin.load_state_dict(ck_l["state"])
    lin.to(dev).eval()
    out["linear"] = lambda X, g: lc.predict_listwise(lin, ck_l["mean"], ck_l["sd"],
                                                     np.ascontiguousarray(X[:, snl.COLS][:, snl.LIN]), g)

    for m in ("xgb_rank", "xgb_over_nn"):
        bst = xgb.Booster()
        bst.load_model(str(F / m / "model.json"))
        it = json.loads((F / m / "info.json").read_text(encoding="utf-8"))["best_iteration"]
        over = m == "xgb_over_nn"

        def pred(X, g, bst=bst, it=it, over=over):
            Z = np.ascontiguousarray(X[:, snl.COLS])
            return bst.inplace_predict(Z, iteration_range=(0, it + 1), base_margin=Z[:, nn_col] if over else None)
        out[m] = pred

    lg = lgb.Booster(model_file=str(F / "lgbm_rank" / "model.txt"))
    out["lgbm_rank"] = lambda X, g: lg.predict(np.ascontiguousarray(X[:, snl.COLS]))
    return {m: out[m] for m in sn.MODELS}


def stack(sp, raw):
    """Level-2 scores of the five frozen stackers and the level-3 mean (M9)."""
    data = sp.data
    cat = sp.categories()
    models = frozen_stackers()
    l2 = {m: np.empty(sp.n_slots, dtype=np.float64) for m in models}
    for a in range(0, data.n_impressions, slb.IMP_CHUNK):
        b = min(a + slb.IMP_CHUNK, data.n_impressions)
        c0, c1 = data.offsets[a], data.offsets[b]
        X = inputs_block(sp, a, b, raw, cat)
        g = snl.group_of(data, a, b)
        for m, f in models.items():
            l2[m][c0:c1] = f(X, g)
    total = np.zeros(sp.n_slots, dtype=np.float64)
    for m in models:
        assert np.isfinite(l2[m]).all(), m
        total += ls.standardise_chunked(data, l2[m].astype(np.float32))   # level 3 standardises the saved float32
    return l2, total / len(models)


# ---------------------------------------------------------------------------------------------------- M1-M9
HYBRID_ALPHA = {"0": 0.0, "1-3": 0.3, "4-10": 0.4, ">10": 0.5}          # pre-registration §3, M3
SWITCH = {"0": "M1", "1-3": "M3", "4-10": "M3", ">10": "M4"}            # pre-registration §3, M5


def methods(sp, raw, m9=None):
    """The pre-registered methods (as float64), from the level-1 scores (and M9 if given)."""
    import hybrid_e as he
    data = sp.data
    stored_alpha = json.loads((he.OUT / "chosen_alpha.json").read_text(encoding="utf-8"))
    assert stored_alpha == HYBRID_ALPHA, stored_alpha                 # the alpha of the val run
    group = npr.history_group(np.diff(data.history_offsets))
    slot_group = np.repeat(group, data.sizes)
    pop = np.asarray(sp.feat("cum_ctr"), dtype=np.float64)           # as hybrid_e.run_val and group_switch
    content = np.asarray(raw["content"], dtype=np.float64)
    alpha = np.repeat(pd.Series(group).map(HYBRID_ALPHA).to_numpy(), data.sizes)
    out = {"M1": pop, "M2": content,
           "M3": alpha * he.rescale_within(data, content) + (1 - alpha) * he.rescale_within(data, pop),
           "M4": np.asarray(raw["lgbm15"], dtype=np.float64),
           "M6": np.asarray(raw["lgbm_mono"], dtype=np.float64),
           "M8": np.asarray(raw["nrms_catfresh"], dtype=np.float64)}
    m5 = np.empty(sp.n_slots, dtype=np.float64)
    for g, m in SWITCH.items():
        m5[slot_group == g] = out[m][slot_group == g]
    out["M5"] = m5
    if m9 is not None:
        out["M9"] = np.asarray(m9, dtype=np.float64)
    return {m: out[m] for m in sorted(out, key=lambda k: int(k[1:]))}


def check_val():
    """On Nov 14 (val): each level-1 score against its saved val scores, and the per-impression metrics of M1-M6 and
    M8 against their saved val runs (labels of val are used here, as in every validation run)."""
    import group_switch as gs
    start = time.time()
    stored_switch = json.loads((gs.OUT / "chosen_method.json").read_text(encoding="utf-8"))
    run_of = {"single_cum_ctr": "M1", "hybrid_e_content_cumctr": "M3", "lgbm_minilm_pop15": "M4"}
    assert {g: run_of[r] for g, r in stored_switch.items()} == SWITCH, stored_switch
    sp = Split("val")
    raw = level1(sp)
    report = {"val_impressions": int(sp.data.n_impressions), "slots": int(sp.n_slots), "level1_vs_saved_val": {}}
    for m in s1.MODELS:
        saved = slb.NN / f"{m}_scores_val.npy" if m in ("mlp", "logreg") else s1.L1 / m / "scores_val.npy"
        diff = float(np.abs(np.asarray(raw[m], dtype=np.float64) - np.load(saved).astype(np.float64)).max())
        report["level1_vs_saved_val"][m] = diff
        print(f"level1/{m:14s} max|diff| vs saved val scores {diff:.2e}", flush=True)
    saved_run = {"M1": "single_cum_ctr", "M2": "single_content_mean", "M3": "hybrid_e_content_cumctr",
                 "M4": "lgbm_minilm_pop15", "M5": "group_switch_auc", "M6": "lgbm_minilm_cumctr_mono",
                 "M8": "nrms_catfresh_seedavg3"}
    report["methods_equal_saved_val_run"] = {}
    for m, scores in methods(sp, raw).items():
        s1.same_as_saved(sp.data, scores, saved_run[m])               # asserts: every impression, every metric
        report["methods_equal_saved_val_run"][m] = saved_run[m]
        print(f"{m}: per-impression metrics equal the saved val run {saved_run[m]}", flush=True)
    report["minutes"] = round((time.time() - start) / 60, 1)
    VAL_CHECK_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"written {VAL_CHECK_OUT.relative_to(me.ROOT)} ({report['minutes']} min)", flush=True)


# ---------------------------------------------------------------------------------------------------- modes
def check(n):
    """Every score on the first n test impressions against the stored test-week scores."""
    start = time.time()
    sp = Split("test", n)
    vectors, row_of = load_embeddings()
    report = {"test_impressions": n, "slots": int(sp.n_slots)}
    X5 = minilm5(sp, vectors, row_of)
    stored5 = np.load(FEATURES / "minilm5_test.npy", mmap_mode="r")[:sp.n_slots]
    report["minilm5_max_abs_diff"] = float(np.abs(X5 - stored5).max())
    raw = level1(sp)
    rows = {}
    for m in s1.MODELS:
        rows[f"level1/{m}"] = sf.compare(sp.data, raw[m], np.load(slb.L1T / f"{m}.npy", mmap_mode="r")[:sp.n_slots])
    l2, m9 = stack(sp, raw)
    for m in sn.MODELS:
        rows[f"level2/{m}"] = sf.compare(sp.data, l2[m].astype(np.float32),
                                         np.load(sf.FROZEN / m / "scores_test.npy", mmap_mode="r")[:sp.n_slots])
    rows["level3/M9"] = sf.compare(sp.data, m9.astype(np.float32),
                                   np.load(sf.FROZEN / "level3_mean_test.npy", mmap_mode="r")[:sp.n_slots])
    report["scores_vs_stored_test"] = rows
    built = methods(sp, raw, m9)                                       # M3, M5 have no stored test scores: run only
    assert all(len(v) == sp.n_slots and np.isfinite(v).all() for v in built.values())
    report["methods_built"] = list(built)
    report["minutes"] = round((time.time() - start) / 60, 1)
    for k, v in rows.items():
        print(f"{k:22s} max|diff| {v['max_abs_diff']:.2e}  pearson {v['pearson']:.6f}  same order "
              f"{v['share_of_impressions_same_order']:.4f}", flush=True)
    CHECK_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"written {CHECK_OUT.relative_to(me.ROOT)} ({report['minutes']} min)", flush=True)


def frozen_files_ok():
    manifest = json.loads((sf.FROZEN / "manifest.json").read_text(encoding="utf-8"))
    bad = [rel for part in ("level1", "level2") for files in manifest[part].values() for rel, digest in files.items()
           if sf.sha256(me.ROOT / rel) != digest]
    return bad


def dev():
    status = [l for l in PREREG.read_text(encoding="utf-8").splitlines() if l.startswith("**Status:")]
    if not status or "FROZEN" not in status[0] or "not frozen" in status[0]:
        sys.exit(f"pre-registration is not frozen ({status[0] if status else 'no status line'}); dev is not scored")
    bad = frozen_files_ok()
    if bad:
        sys.exit(f"frozen files changed since the freeze: {bad}")
    if DEV_OUT.exists():
        sys.exit(f"{DEV_OUT} exists; not overwritten")
    DEV_OUT.mkdir(parents=True)
    start = time.time()
    sp = Split("dev")
    raw = level1(sp)
    for m in s1.MODELS:
        np.save(DEV_OUT / f"level1_{m}.npy", raw[m])
    l2, m9 = stack(sp, raw)
    for m in sn.MODELS:
        np.save(DEV_OUT / f"level2_{m}.npy", l2[m])
    for m, scores in methods(sp, raw, m9).items():                   # M1-M6, M8, M9: the final-test scores
        assert len(scores) == sp.n_slots and np.isfinite(scores).all(), m
        np.save(DEV_OUT / f"{m}.npy", scores)
    info = {"split": "dev", "impressions": int(sp.data.n_impressions), "slots": int(sp.n_slots),
            "files": sorted(p.name for p in DEV_OUT.glob("*.npy")), "minutes": round((time.time() - start) / 60, 1),
            "note": "scores only; no label was read and nothing was evaluated"}
    (DEV_OUT / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        check(int(sys.argv[2]) if len(sys.argv) > 2 else 20_000)
    elif mode == "checkval":
        check_val()
    elif mode == "dev":
        dev()
    else:
        sys.exit(__doc__)
