'''
Doc 22 section 15: the new-candidate slice of val_new (impressions with an empty history, Nov 14).

    New candidate   cum_shows = 0: never shown to anyone before the impression, so popularity knows nothing about it.
    Methods         M1 (cum_ctr, the base), M9, the fine-tuned stack, and every LLM run on M1's top K found in the
                    cache folder for the given model (prompts r2 = n1 and r3 = n2; K = 10 / 20 / 50).
    Reported        (a) where the new candidates end up: mean rank percentile (0 = top, 1 = bottom) and share in the
                        top 10, for all new candidates and for the clicked ones;
                    (b) AUC and nDCG@10 on the impressions with a click on a new candidate, with a paired Wilcoxon
                        test of each LLM run against M1 on those impressions.
    Nothing is saved to the results folders (the full-sample results come from llm_rerank.py report / fusion).

Command line (repository root):
    python news/llm_new_user_slice.py [model]        default mimo-v2.6-pro:cloud
Output: output/news/llm_rerank/slice_new_candidates_<model>.csv
'''
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

MODEL = sys.argv[1] if len(sys.argv) > 1 else "mimo-v2.6-pro:cloud"
os.environ.update({"LLM_RERANK_SAMPLE": "val_new", "LLM_RERANK_BASE": "m1", "LLM_RERANK_MODEL": MODEL})
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_eval as me          # noqa: E402
import news_protocol as npr     # noqa: E402
import llm_rerank as lr         # noqa: E402


def ranks(data, scores):
    """Rank percentile of every candidate in its impression: 0 = top, 1 = bottom (lists of one: 0)."""
    out = np.empty(len(scores))
    for i in range(data.n_impressions):
        a, b = data.offsets[i], data.offsets[i + 1]
        r = np.argsort(np.argsort(-scores[a:b], kind="stable"), kind="stable")
        out[a:b] = r / max(b - a - 1, 1)
    return out


def top10(data, scores):
    out = np.zeros(len(scores), dtype=bool)
    for i in range(data.n_impressions):
        a, b = data.offsets[i], data.offsets[i + 1]
        out[a + np.argsort(-scores[a:b], kind="stable")[:10]] = True
    return out


def main():
    data, m1, groups, feats = lr.load()
    rows = np.arange(data.n_impressions)
    methods = {"M1 (base)": m1, "M9": feats["refs"]["sd_na_l3_mean"], "fine-tuned stack": feats["refs"]["sdft_add_l3_mean"]}
    for prompt in ("r2", "r3"):
        for k in (10, 20, 50):
            cache = lr.read_cache(lr.cache_path(prompt, k))
            if len(cache) == data.n_impressions:
                methods[f"LLM {prompt} K={k}"] = lr.reranked_scores(data, m1, cache, rows)
            else:
                print(f"skipped {prompt} K={k}: {len(cache)} of {data.n_impressions} answered")
    new = feats["cum_shows"] < 1
    clicked = data.labels.astype(bool)
    imp_of = np.repeat(np.arange(data.n_impressions), data.sizes)
    slice_imps = np.unique(imp_of[new & clicked])
    keep = np.isin(np.arange(data.n_impressions), slice_imps)
    sub = npr.subset(data, keep, "val_new_newclick")
    slot = np.repeat(keep, data.sizes)
    print(f"{len(data.ids)} impressions, {new.sum()} new candidate slots ({new.mean():.1%}), "
          f"{(new & clicked).sum()} clicks on new candidates in {len(slice_imps)} impressions")
    per = {n: me.per_impression_metrics(sub, s[slot]) for n, s in methods.items()}
    rows_out = []
    for n, s in methods.items():
        pr, t10 = ranks(data, s), top10(data, s)
        row = {"method": n,
               "new: rank pct": pr[new].mean(), "new: in top 10": t10[new].mean(),
               "clicked new: rank pct": pr[new & clicked].mean(), "clicked new: in top 10": t10[new & clicked].mean(),
               "slice AUC": per[n]["AUC"].mean(), "slice nDCG@10": per[n]["nDCG@10"].mean()}
        if n != "M1 (base)":
            for met in ("AUC", "nDCG@10"):
                d = (per[n][met] - per["M1 (base)"][met]).to_numpy()
                row[f"{met} vs M1"] = d.mean()
                row[f"p {met} vs M1"] = wilcoxon(d[d != 0]).pvalue if (d != 0).any() else 1.0
        rows_out.append(row)
    table = pd.DataFrame(rows_out)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    path = lr.OUT / f"slice_new_candidates_{MODEL.split(':')[0]}.csv"
    table.to_csv(path, index=False)
    print(f"saved {path.relative_to(me.ROOT)}")


if __name__ == "__main__":
    main()
