"""Leaderboard file for the fine-tuned neural model (doc 21, run ft2, step 42,385): one model, trained on Nov 9-13.

  check   rebuilds the model from output/news/nrms_ft/ft2/step42385.pt, encodes every article with the fine-tuned
          MiniLM, scores Nov 14 through the same input code as the test week (leaderboard_submit.fresh_with_stats with
          the training statistics of M8's seed-42 run, the warm start) and requires the saved val scores back
          (max abs diff < 1e-3). Writes output/news/submissions/test_scores/nrms_ft_ft2_val_check.json.
  test    requires the check file, scores the test week (Nov 16-22) once, keeps the raw scores in
          test_scores/nrms_ft_ft2_test.npy and writes output/news/submissions/nrms_ft_ft2/prediction.zip
          (refuses to overwrite). The upload itself is done by hand (Codabench competition 13967).

Development on Nov 14 only; dev is not used. A leaderboard score is an extra check, not the final test.
"""
import json
import sys
import time

import numpy as np
import torch

import mind_eval as me
import nrms_user as nu
import nrms_finetune as ft
import leaderboard_submit as ls
from hybrid_e import load_embeddings

RUN, STEP = "ft2", 42_385
CK = ft.OUT / RUN / f"step{STEP}.pt"
NAME = "nrms_ft_ft2"
CHECK = ls.TEST_SCORES / f"{NAME}_val_check.json"


def build():
    s = ft.RUNS[RUN]
    vectors, row_of = load_embeddings()
    base, lookup = nu.article_table(vectors), row_of + 1
    cat_rows = nu.category_rows(len(base), row_of)
    model = ft.warm_model(base, cat_rows)
    encoder = ft.TextEncoder(s["train_layers"]).to(ft.DEVICE)
    ck = torch.load(CK, map_location=ft.DEVICE)
    model.load_state_dict(ck["model"])
    missing, unexpected = encoder.load_state_dict(ck["encoder"], strict=False)
    assert not unexpected and len(ck["encoder"]) > 0
    model.eval()
    table = ft.encode_all(encoder, ft.Tokens(), len(base))
    del encoder
    torch.cuda.empty_cache()
    info = json.loads((nu.out_dir(ft.VARIANT, ft.WARM_SEED) / "info.json").read_text(encoding="utf-8"))
    return model, table, lookup, info["popularity_input"]


def check():
    import news_protocol as npr
    model, table, lookup, stats = build()
    train = me.load_impressions("train")
    mask = npr.val_mask(train)
    slot_val = np.repeat(mask, train.sizes)
    val = npr.subset(train, mask, "val")
    del train
    pop = ls.fresh_with_stats(lambda n: np.load(ls.FEATURES / f"{n}_train.npy", mmap_mode="r"), slot_val, stats)
    s = nu.score(model, table, lookup, val, pop)
    saved = np.load(ft.OUT / RUN / "scores_val.npy")
    report = {"checkpoint": str(CK.relative_to(me.ROOT)), "max_abs_diff": float(np.abs(s - saved).max()),
              "AUC": me.evaluate(val, s, save=False, verbose=False)["AUC"],
              "AUC_saved": me.evaluate(val, saved, save=False, verbose=False)["AUC"]}
    print(json.dumps(report, indent=2), flush=True)
    assert report["max_abs_diff"] < 1e-3, "the rebuilt model does not reproduce the saved val scores"
    ls.TEST_SCORES.mkdir(parents=True, exist_ok=True)
    CHECK.write_text(json.dumps(report, indent=2), encoding="utf-8")


def test():
    assert CHECK.exists(), "run the check first"
    folder = me.ROOT / "output" / "news" / "submissions" / NAME
    if (folder / "prediction.zip").exists():
        sys.exit(f"{folder / 'prediction.zip'} exists; not overwritten")
    start = time.time()
    model, table, lookup, stats = build()
    test_data = me.load_impressions("test")
    assert test_data.candidates.max() < len(lookup) and (lookup[test_data.candidates] > 0).all(), "article w/o vector"
    assert test_data.history.max() < len(lookup) and (lookup[test_data.history] > 0).all(), "history w/o vector"
    raw_path = ls.TEST_SCORES / f"{NAME}_test.npy"
    if raw_path.exists():
        scores = np.load(raw_path)
    else:
        pop = ls.fresh_with_stats(lambda n: np.load(ls.FEATURES / f"{n}_test.npy", mmap_mode="r"), None, stats)
        assert len(pop) == test_data.n_candidates
        scores = nu.score(model, table, lookup, test_data, pop)
        np.save(raw_path, scores)
    assert np.isfinite(scores).all()
    print(json.dumps({"slots": int(test_data.n_candidates), "score_min": float(scores.min()),
                      "score_max": float(scores.max()), "minutes": round((time.time() - start) / 60, 1)}, indent=2))
    me.write_submission(test_data, np.asarray(scores, dtype=np.float64), name=NAME,
                        notes=("Neural model with MiniLM fine-tuned (top 2 layers), one model, run ft2 step 42385, "
                               "warm start from M8's seed-42 model; trained on Nov 9-13 (not refit); "
                               "val 0.7045 / 0.4256 (doc 21)"))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        check()
    elif mode == "test":
        test()
    else:
        sys.exit(__doc__)
