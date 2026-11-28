'''
Leaderboard files for the hidden MIND test set (pre-registration §6; log: output/news/submissions/leaderboard_log.md).

    m6   LightGBM, 5 MiniLM features + monotone cum_ctr (doc 13), the model as trained on Nov 9-13
         (output/news/lgbm_newuser/minilm_cumctr_mono.txt; not refit)

The 5 MiniLM features of the 93 million test slots are computed once with lgbm_val.minilm_features (checked against
the training cache in doc 11) and kept on disk in output/news/features/minilm5_test.npy (memory). Scores are
predicted in chunks and written with mind_eval.write_submission, which checks the format.

    m8     neural seed average (docs 14, 16): nrms_user_pop_pos_neg8_cscale_cat_fresh, seeds 42, 1 and 2, epoch 3
           each, as trained on Nov 9-13 (not refit); the mean of the within-impression standardised scores
    blend  0.5 * M8 + 0.5 * M6, both standardised within impressions (doc 16 section 6b; weight fixed in advance)

The neural scores are checked first: the saved checkpoints, scored on val with the same code, must reproduce each
seed's saved val scores (m8check). The fresh popularity inputs of test are standardised with the mean and sd of the
training days stored in each seed's info.json. Scores per model are kept in output/news/submissions/test_scores/.

Command line (repository root):
    python news/leaderboard_submit.py m6
    python news/leaderboard_submit.py m8check
    python news/leaderboard_submit.py m8
    python news/leaderboard_submit.py blend
'''
import json
import sys
import time

import lightgbm as lgb
import numpy as np

import mind_eval as me
import lgbm_val as lv
from hybrid_e import load_embeddings

FEATURES = me.ROOT / "output" / "news" / "features"
MODELS = {"m6": {"file": me.ROOT / "output" / "news" / "lgbm_newuser" / "minilm_cumctr_mono.txt",
                 "pop": ["cum_ctr"], "name": "m6_lgbm_minilm_cumctr_mono",
                 "notes": "M6 of the news pre-registration: LightGBM, 5 MiniLM + monotone cum_ctr, trained on Nov 9-13 "
                          "(not refit)"}}
CHUNK = 5_000_000


def minilm_test(test):
    path = FEATURES / "minilm5_test.npy"
    if path.exists():
        X = np.load(path, mmap_mode="r")
        assert X.shape == (test.n_candidates, 5)
        return X
    tmp = FEATURES / "minilm5_test.partial.npy"
    X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(test.n_candidates, 5))
    vectors, row_of = load_embeddings()
    start = time.time()
    lv.minilm_features(test, vectors, row_of, lv.load_categories(), out=X)
    X.flush()
    del X
    tmp.replace(path)
    print(f"MiniLM features for test written in {time.time() - start:.0f}s: {path.relative_to(me.ROOT)}")
    return np.load(path, mmap_mode="r")


def build(key):
    spec = MODELS[key]
    booster = lgb.Booster(model_file=str(spec["file"]))
    assert booster.feature_name() == lv.MINILM_FEATURES + spec["pop"], booster.feature_name()
    test = me.load_impressions("test")
    X_minilm = minilm_test(test)
    pop = [np.load(FEATURES / f"{name}_test.npy", mmap_mode="r") for name in spec["pop"]]
    scores = np.empty(test.n_candidates)
    for a in range(0, test.n_candidates, CHUNK):
        b = min(a + CHUNK, test.n_candidates)
        X = np.hstack([np.asarray(X_minilm[a:b])] + [np.asarray(p[a:b], dtype=np.float32)[:, None] for p in pop])
        scores[a:b] = booster.predict(X)
    empty = np.repeat(np.diff(test.history_offsets) == 0, test.sizes)
    facts = {"slots": int(test.n_candidates), "score_min": float(scores.min()), "score_max": float(scores.max()),
             "share_slots_history_length_0": float((X_minilm[:, 4] == 0).mean()),
             "share_slots_empty_history_from_offsets": float(empty.mean())}
    print(json.dumps(facts, indent=2))
    me.write_submission(test, scores, name=spec["name"], notes=spec["notes"])


# ---------------------------------------------------------------------------------------------------- M8 and blend
TEST_SCORES = me.ROOT / "output" / "news" / "submissions" / "test_scores"
M8_VARIANT = "pop_pos_neg8_cscale_cat_fresh"
M8_EPOCH = 3
M8_SEEDS = (42, 1, 2)
IMP_CHUNK = 100_000


class Block:
    """offsets/sizes of a run of impressions, for ensemble_val.standardise."""
    def __init__(self, offsets):
        self.offsets = offsets
        self.sizes = np.diff(offsets)


def standardise_chunked(data, scores):
    """ensemble_val.standardise, block by block over impressions (float64, as on val)."""
    from ensemble_val import standardise
    out = np.empty(data.n_candidates, dtype=np.float64)
    for a in range(0, data.n_impressions, IMP_CHUNK):
        b = min(a + IMP_CHUNK, data.n_impressions)
        c0, c1 = data.offsets[a], data.offsets[b]
        out[c0:c1] = standardise(Block(data.offsets[a:b + 1] - c0), np.asarray(scores[c0:c1], dtype=np.float64))
    return out


def fresh_with_stats(raw_of, slots, stats):
    """The fresh popularity inputs (nrms_user.FRESH_INPUTS) of the given slots (None = all rows), standardised with
    stored training statistics; NaN -> 0; float16 as in training."""
    import nrms_user as nu
    outs = None
    for j, (name, how) in enumerate(nu.FRESH_INPUTS):
        st = stats[name]
        assert st["transform"] == how, (name, st)
        raw = raw_of(name)
        if slots is not None:
            raw = raw[slots]
        if outs is None:
            outs = np.empty((len(raw), len(nu.FRESH_INPUTS)), dtype=np.float16)
        for a in range(0, len(raw), CHUNK):
            x = np.asarray(raw[a:a + CHUNK]).astype(np.float32)
            x = np.log(x) if how == "log" else np.log1p(x) if how == "log1p" else x
            outs[a:a + CHUNK, j] = np.nan_to_num((x - st["mean"]) / st["sd"], nan=0.0)
        del raw
    return outs


def m8_folder(seed):
    import nrms_user as nu
    return nu.out_dir(M8_VARIANT, seed)


def m8_models():
    """The three trained M8 models (epoch 3), the shared article table, and the input statistics."""
    import torch
    import nrms_user as nu
    cfg = nu.VARIANTS[M8_VARIANT]
    vectors, row_of = load_embeddings()
    table, lookup = nu.article_table(vectors), row_of + 1
    cat_rows = nu.category_rows(len(table), row_of)
    models, stats = {}, None
    for seed in M8_SEEDS:
        info = json.loads((m8_folder(seed) / "info.json").read_text(encoding="utf-8"))
        assert info["best_epoch"] == M8_EPOCH and info["variant"] == M8_VARIANT, (seed, info["best_epoch"])
        assert stats is None or info["popularity_input"] == stats, "seeds differ in their input statistics"
        stats = info["popularity_input"]
        model = nu.new_model(table, cfg, seed, cat_rows)
        model.load_state_dict(torch.load(m8_folder(seed) / f"epoch{M8_EPOCH}.pt", map_location=nu.DEVICE))
        model.eval()
        models[seed] = model
    return models, table, lookup, stats


def m8_check():
    """Each checkpoint, scored on val through this file's input code, must reproduce its saved val scores."""
    import nrms_user as nu
    import news_protocol as npr
    models, table, lookup, stats = m8_models()
    train = me.load_impressions("train")
    mask = npr.val_mask(train)
    slot_val = np.repeat(mask, train.sizes)
    val = npr.subset(train, mask, "val")
    del train
    pop = fresh_with_stats(lambda n: np.load(FEATURES / f"{n}_train.npy", mmap_mode="r"), slot_val, stats)
    report = {}
    for seed, model in models.items():
        s = nu.score(model, table, lookup, val, pop)
        saved = np.load(m8_folder(seed) / "scores_val.npy")
        report[seed] = {"max_abs_diff": float(np.abs(s - saved).max()),
                        "AUC": me.evaluate(val, s, save=False, verbose=False)["AUC"]}
        print(seed, report[seed], flush=True)
        assert report[seed]["max_abs_diff"] < 1e-3, "checkpoint does not reproduce the saved val scores"
    TEST_SCORES.mkdir(parents=True, exist_ok=True)
    (TEST_SCORES / "m8_val_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def m6_test_scores(test):
    path = TEST_SCORES / "m6_test.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    TEST_SCORES.mkdir(parents=True, exist_ok=True)
    spec = MODELS["m6"]
    booster = lgb.Booster(model_file=str(spec["file"]))
    assert booster.feature_name() == lv.MINILM_FEATURES + spec["pop"], booster.feature_name()
    X_minilm = minilm_test(test)
    pop = np.load(FEATURES / "cum_ctr_test.npy", mmap_mode="r")
    out = np.empty(test.n_candidates, dtype=np.float64)      # float64 as the uploaded M6 file (same ranks)
    for a in range(0, test.n_candidates, CHUNK):
        b = min(a + CHUNK, test.n_candidates)
        out[a:b] = booster.predict(np.hstack([np.asarray(X_minilm[a:b]),
                                              np.asarray(pop[a:b], dtype=np.float32)[:, None]]))
    np.save(path, out)
    return out


def m8_test_scores(test):
    """Seed average on test: mean of the three within-impression standardised seed scores."""
    import nrms_user as nu
    path = TEST_SCORES / "m8_test.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    TEST_SCORES.mkdir(parents=True, exist_ok=True)
    models, table, lookup, stats = m8_models()
    assert test.candidates.max() < len(lookup) and (lookup[test.candidates] > 0).all(), "test article without vector"
    assert test.history.max() < len(lookup) and (lookup[test.history] > 0).all(), "history article without vector"
    pop = fresh_with_stats(lambda n: np.load(FEATURES / f"{n}_test.npy", mmap_mode="r"), None, stats)
    assert len(pop) == test.n_candidates
    total = np.zeros(test.n_candidates, dtype=np.float64)
    for seed, model in models.items():
        start = time.time()
        raw_path = TEST_SCORES / f"m8_seed{seed}_test.npy"
        if raw_path.exists():
            s = np.load(raw_path)
        else:
            s = nu.score(model, table, lookup, test, pop)
            np.save(raw_path, s)
        assert np.isfinite(s).all()
        total += standardise_chunked(test, s)
        del s
        print(f"seed {seed}: done in {time.time() - start:.0f}s", flush=True)
    total /= len(models)
    np.save(path, total)
    return total


def build_m8(key):
    test = me.load_impressions("test")
    if key == "m8":
        scores = np.asarray(m8_test_scores(test), dtype=np.float64)
        name = "m8_nrms_catfresh_seedavg3"
        notes = ("M8 of the news pre-registration: neural seed average (nrms_user_pop_pos_neg8_cscale_cat_fresh, "
                 "seeds 42, 1, 2, epoch 3), trained on Nov 9-13 (not refit); val 0.6996 / 0.4208")
    else:
        scores = standardise_chunked(test, m8_test_scores(test))
        scores *= 0.5
        z6 = standardise_chunked(test, m6_test_scores(test))
        z6 *= 0.5
        scores += z6
        del z6
        name = "blend_m8_m6_equal"
        notes = ("0.5 * M8 + 0.5 * M6, both standardised within impressions (doc 16 section 6b, weight fixed in "
                 "advance); both trained on Nov 9-13 (not refit); val 0.7005 / 0.4174")
    assert np.isfinite(scores).all()
    if (me.ROOT / "output" / "news" / "submissions" / name / "prediction.zip").exists():
        sys.exit(f"{name}/prediction.zip exists; not overwritten")
    print(json.dumps({"slots": int(test.n_candidates), "score_min": float(scores.min()),
                      "score_max": float(scores.max())}, indent=2))
    me.write_submission(test, scores, name=name, notes=notes)


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else ""
    if key in MODELS:
        build(key)
    elif key == "m8check":
        m8_check()
    elif key in ("m8", "blend"):
        build_m8(key)
    else:
        sys.exit(__doc__)
