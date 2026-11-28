'''
Freeze the doc 19 stack (candidate M9 of the news pre-registration) before any dev scoring.

The leaderboard stackers (stack_noarticle_lb.py, stack_leaderboard.py level2 noarticle) kept only their test scores,
not their weights. Here each of the five stackers is trained again with exactly the same code, data, settings and
seed (level 1 as trained on Nov 9-13, level 2 on all of Nov 14), and this time the trained model is saved. Each
retrained model scores the test week again, and its scores are compared with the uploaded ones. Whatever the
comparison shows, the saved models are the frozen ones: they are the models that will score dev.

Command line (repository root):
    python news/stack_freeze.py train <mlp_list|xgb_rank|xgb_over_nn|linear|lgbm_rank>
    python news/stack_freeze.py manifest     # level-3 check against the uploaded file, SHA-256 of every frozen file

Output: output/news/stack_lb/frozen/<model>/ (model file, scores_test.npy, info.json),
output/news/stack_lb/frozen/manifest.json.
'''
import hashlib
import json
import sys
import time

import numpy as np

import mind_eval as me
import lgbm_val as lv
import stack_level1 as s1
import stack_level2 as s2
import stack_leaderboard as slb
import stack_noarticle as sn
import stack_noarticle_lb as snl
import leak_check as lc
from leaderboard_submit import standardise_chunked

FROZEN = slb.OUT / "frozen"
UPLOADED = {m: (snl.MLP_TEST if m == "mlp_list" else snl.OUT / m / "scores_test.npy") for m in sn.MODELS}
SUBMISSION = {"mlp_list": 1071224, "linear": 1071351}       # uploaded on their own; level 3 = 1071352


def train_mlp(folder):
    """As stack_leaderboard.level2('noarticle'), saving the net."""
    import torch
    names = lc.SETS["noarticle"]
    n_cat = int(lv.load_categories().max()) + 2
    val, X = slb.val_inputs()
    assert np.isfinite(X).all()
    Z, C = lc.prep(X, names)
    del X
    es = np.load(s2.L2 / "es_imp.npy")
    imp_of_row = np.repeat(np.arange(val.n_impressions), val.sizes)
    clicks = np.flatnonzero(val.labels == 1)
    ci = imp_of_row[clicks]
    net, mean, sd_, history = lc.fit_listwise(val, Z, C, clicks[~es[ci]], clicks[es[ci]], slb.SEED, n_cat)
    torch.save({"state": net.state_dict(), "mean": mean, "sd": sd_, "n_cat": n_cat}, folder / "model.pt")
    del Z, C, imp_of_row, val
    test = slb.load_test()
    cat = slb.test_categories(test)
    assert cat.max() < n_cat
    raw = {m: np.load(slb.L1T / f"{m}.npy", mmap_mode="r") for m in s1.MODELS}
    scores = np.empty(test.n_candidates, dtype=np.float64)
    for a in range(0, test.n_impressions, slb.IMP_CHUNK):
        b = min(a + slb.IMP_CHUNK, test.n_impressions)
        Zt, Ct = lc.prep(slb.test_inputs_block(test, a, b, raw, cat), names)
        scores[test.offsets[a]:test.offsets[b]] = lc.predict_listwise(net, mean, sd_, Zt, Ct)
    return test, scores, dict(history)


def train_other(model, folder):
    """As stack_noarticle_lb.level2(model), saving the model."""
    predict, info = snl.train(model, save_dir=folder)
    test = slb.load_test()
    cat = slb.test_categories(test)
    raw = {m: np.load(slb.L1T / f"{m}.npy", mmap_mode="r") for m in s1.MODELS}
    scores = np.empty(test.n_candidates, dtype=np.float64)
    for a in range(0, test.n_impressions, slb.IMP_CHUNK):
        b = min(a + slb.IMP_CHUNK, test.n_impressions)
        Z = np.ascontiguousarray(slb.test_inputs_block(test, a, b, raw, cat)[:, snl.COLS])
        scores[test.offsets[a]:test.offsets[b]] = predict(Z, snl.group_of(test, a, b))
    return test, scores, info


def same_order(test, a, b):
    """Share of test impressions whose candidates are in the same order under scores a and b."""
    imp = np.repeat(np.arange(test.n_impressions, dtype=np.int64), test.sizes)
    oa = np.lexsort((-np.asarray(a, dtype=np.float64), imp))
    ob = np.lexsort((-np.asarray(b, dtype=np.float64), imp))
    diff = np.zeros(test.n_impressions, dtype=bool)
    np.logical_or.at(diff, imp, oa != ob)
    return float(1.0 - diff.mean())


def compare(test, new, old):
    new = np.asarray(new, dtype=np.float64)
    old = np.asarray(old, dtype=np.float64)
    return {"max_abs_diff": float(np.abs(new - old).max()),
            "pearson": float(np.corrcoef(new, old)[0, 1]),
            "share_of_impressions_same_order": same_order(test, new, old)}


def train(model):
    folder = FROZEN / model
    if (folder / "info.json").exists():
        sys.exit(f"{folder / 'info.json'} exists; not overwritten")
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    if model == "mlp_list":
        test, scores, info = train_mlp(folder)
    else:
        test, scores, info = train_other(model, folder)
    assert np.isfinite(scores).all()
    np.save(folder / "scores_test.npy", scores.astype(np.float32))
    old = np.load(UPLOADED[model], mmap_mode="r")
    info["vs_uploaded_test_scores"] = compare(test, scores.astype(np.float32), old)
    info.update({"inputs": snl.NAMES, "trained_on": "all Nov 14 impressions; 10% of users for early stopping",
                 "level1": "doc 17 models trained on Nov 9-13 (stack_leaderboard.py; mlp, logreg refit)",
                 "minutes": round((time.time() - start) / 60, 1)})
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"{model}: {json.dumps({k: v for k, v in info.items() if k != 'weights_per_group'}, default=str)}",
          flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest():
    path = FROZEN / "manifest.json"
    if path.exists():
        sys.exit(f"{path} exists; not overwritten")
    import nrms_user as nu
    import leaderboard_submit as ls
    test = slb.load_test()
    total = np.zeros(test.n_candidates, dtype=np.float64)
    for m in sn.MODELS:
        total += standardise_chunked(test, np.load(FROZEN / m / "scores_test.npy", mmap_mode="r"))
    total /= len(sn.MODELS)
    np.save(FROZEN / "level3_mean_test.npy", total.astype(np.float32))
    level3 = compare(test, total.astype(np.float32), np.load(snl.OUT / "level3_mean_test.npy", mmap_mode="r"))
    print(f"level 3 vs uploaded (1071352): {level3}", flush=True)

    base_epoch = json.loads((nu.OUT / "info.json").read_text(encoding="utf-8"))["best_epoch"]
    level1 = {"pop": [], "content": [],                       # no trained parameters
              "lgbm15": [lv.MODEL],
              "lgbm_mono": [ls.MODELS["m6"]["file"]],
              "nrms_catfresh": [ls.m8_folder(s) / f"epoch{ls.M8_EPOCH}.pt" for s in ls.M8_SEEDS],
              "nrms_base": [nu.OUT / f"epoch{base_epoch}.pt"],
              "xgb_rank": [s1.L1 / "xgb_rank" / "model.json"],
              "lgbm_binary": [s1.L1 / "lgbm_binary" / "model.txt"],
              "mlp": [slb.NN / "mlp.pt"],
              "logreg": [slb.NN / "logreg.pt"]}
    level2 = {m: sorted(p for p in (FROZEN / m).iterdir() if p.name.startswith("model.")) for m in sn.MODELS}
    code = [me.ROOT / "news" / f for f in ("stack_freeze.py", "stack_noarticle_lb.py", "stack_noarticle.py",
                                           "stack_leaderboard.py", "stack_level1.py", "stack_level2.py",
                                           "leak_check.py", "leaderboard_submit.py", "nrms_user.py",
                                           "ensemble_val.py")]
    rel = lambda p: str(p.relative_to(me.ROOT)).replace("\\", "/")
    out = {"level3_vs_uploaded_test": level3,
           "level1": {m: {rel(p): sha256(p) for p in ps} for m, ps in level1.items()},
           "level2": {m: {rel(p): sha256(p) for p in ps} for m, ps in level2.items()},
           "code": {rel(p): sha256(p) for p in code}}
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"written {path}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "train" and len(sys.argv) > 2 and sys.argv[2] in sn.MODELS:
        train(sys.argv[2])
    elif mode == "manifest":
        manifest()
    else:
        sys.exit(__doc__)
