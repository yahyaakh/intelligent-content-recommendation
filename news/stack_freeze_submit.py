'''
Leaderboard file of the frozen M9 (pre-registration §7): the equal level-3 mean of the five frozen stackers'
test-week scores (output/news/stack_lb/frozen/<model>/scores_test.npy, written by stack_freeze.py).

Kept apart from stack_freeze.py so that the code hashes in frozen/manifest.json stay valid. Before building, the
hash of every frozen level-2 model file is checked against the manifest.

Command line (repository root):
    python news/stack_freeze_submit.py

Output: output/news/submissions/stack_na_l3_frozen/prediction.zip
'''
import json
import sys

import numpy as np

import mind_eval as me
import stack_leaderboard as slb
import stack_noarticle as sn
import stack_freeze as sf
from leaderboard_submit import standardise_chunked

NAME = "stack_na_l3_frozen"


def main():
    if (me.ROOT / "output" / "news" / "submissions" / NAME).exists():
        sys.exit(f"submission {NAME} exists; not overwritten")
    manifest = json.loads((sf.FROZEN / "manifest.json").read_text(encoding="utf-8"))
    for m, files in manifest["level2"].items():
        for rel, digest in files.items():
            assert sf.sha256(me.ROOT / rel) == digest, f"{rel} changed since the freeze"
    test = slb.load_test()
    total = np.zeros(test.n_candidates, dtype=np.float64)
    for m in sn.MODELS:
        total += standardise_chunked(test, np.load(sf.FROZEN / m / "scores_test.npy", mmap_mode="r"))
    total /= len(sn.MODELS)
    check = sf.compare(test, total.astype(np.float32), np.load(sf.FROZEN / "level3_mean_test.npy", mmap_mode="r"))
    print(f"vs frozen/level3_mean_test.npy: {check}", flush=True)
    me.write_submission(test, total, name=NAME,
                        notes="frozen M9 (pre-registration §7): equal level-3 mean of the 5 frozen no-article "
                              "stackers (stack_freeze.py), level 2 trained on all of Nov 14, level 1 Nov 9-13")


if __name__ == "__main__":
    main()
