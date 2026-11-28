'''
Leaderboard file of M4 (LightGBM, 15 features: 5 MiniLM + 10 popularity), the model as trained on Nov 9-13, not refit
(pre-registration §6, decided 2026-11-28: uploaded once).

The test-week scores were already computed by stack_leaderboard.py level1 lgbm15 (output/news/stack_lb/level1_test/
lgbm15.npy) after the model reproduced its saved val scores there. This script only checks that the file belongs to
the hashed model (stack_lb/frozen/manifest.json) and writes the submission.

Kept apart from leaderboard_submit.py so that the code hashes in frozen/manifest.json stay valid.

Command line (repository root):
    python news/m4_submit.py

Output: output/news/submissions/m4_lgbm_minilm_pop15/prediction.zip
'''
import json
import sys

import numpy as np

import mind_eval as me
import lgbm_val as lv
import stack_leaderboard as slb
import stack_freeze as sf

NAME = "m4_lgbm_minilm_pop15"


def main():
    if (me.ROOT / "output" / "news" / "submissions" / NAME).exists():
        sys.exit(f"submission {NAME} exists; not overwritten")
    manifest = json.loads((sf.FROZEN / "manifest.json").read_text(encoding="utf-8"))
    (rel, digest), = manifest["level1"]["lgbm15"].items()
    assert me.ROOT / rel == lv.MODEL and sf.sha256(lv.MODEL) == digest, "M4 model file changed"
    info = json.loads((slb.L1T / "lgbm15_info.json").read_text(encoding="utf-8"))
    print(f"lgbm15 test scores: val check max |diff| {info['val_check']:.2e}", flush=True)
    test = slb.load_test()
    scores = np.load(slb.L1T / "lgbm15.npy").astype(np.float64)
    assert len(scores) == test.n_candidates and np.isfinite(scores).all()
    me.write_submission(test, scores, name=NAME,
                        notes="M4 of the news pre-registration: LightGBM, 5 MiniLM + 10 popularity features, trained "
                              "on Nov 9-13 (not refit); val 0.6655 / 0.3933")


if __name__ == "__main__":
    main()
