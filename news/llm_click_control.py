'''
Doc 22 section 20: the control without an LLM for the in-week clicks (+log, section 19).

Question   Does c0+log beat M9 because of the LLM, or because the in-week clicks are new information that no model in
           the stack uses? The control gets the same clicks and the same setting as the LLM, but no LLM:
               sample   val_llm (2,000 Nov 14 impressions), base M9 (sd_na_l3_mean), its top 10
               clicks   the reader's clicks during the logged week strictly before the impression, the last 20 (the
                        exact list +log shows, llm_rerank.logged_clicks)
               order    the top 10 sorted by a similarity score to those clicks, ties (and readers with no in-week
                        clicks) in M9's order
               fusion   llm_rerank.fused_scores, weight and scorer chosen on half A by AUC, reported on half B
Scorers    cos_mean   cosine between the candidate's MiniLM vector and the mean of the click vectors
           cos_max    largest cosine between the candidate and any click
           cat        share of the clicks in the candidate's category
           sub        share of the clicks in the candidate's subcategory
           MiniLM vectors: output/minilm_title_abstract_entities_all (title + abstract + entities, as M2-M9).
Fairness   The control chooses among 4 scorers x 11 weights on half A, the LLM among 11 weights only, so the
           choice favours the control slightly.
Saved      results ctl_inweek_<scorer>_k10 (val_llm, the order alone) for every scorer, ctl_inweek_k10_fusion
           (val_llm_halfB, the chosen scorer and weight); paired tests in output/news/llm_rerank/
           ctl_compare_*.csv; the half-A grid in ctl_inweek_k10.json.

Command line (repository root):  python news/llm_click_control.py
'''
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("LLM_RERANK_SAMPLE", "val_llm")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_eval as me          # noqa: E402
import news_protocol as npr     # noqa: E402
import llm_rerank as lr         # noqa: E402

assert lr.SAMPLE == "val_llm" and lr.BASE == "m9"
K = 10
VECTORS = me.ROOT / "output" / "minilm_title_abstract_entities_all"
SCORERS = ("cos_mean", "cos_max", "cat", "sub")
LLM = "llm_c0+log_k10_mimo-v2.6-pro"
OUT = lr.OUT


def article_tables():
    ids = json.loads((VECTORS / "article_ids.json").read_text("utf-8"))
    vec = np.load(VECTORS / "embeddings.npy").astype(np.float32)
    row = {int(s[1:]): j for j, s in enumerate(ids)}
    news = me.load_news("train")
    return vec, row, news["category"].to_dict(), news["subcategory"].to_dict()


def control_caches(data, m9, feats):
    """One fake LLM cache per scorer: {impression id: {"shown": top 10 positions, "order": indices into shown}}."""
    vec, row, cat, sub = article_tables()
    caches = {s: {} for s in SCORERS}
    no_vec = 0
    for i in range(data.n_impressions):
        cands = data.candidates_of(i)
        shown = lr.top_k(m9[data.offsets[i]:data.offsets[i + 1]], K)            # M9 order, best first
        clicks = [n for _, n in feats["log"][i][-lr.N_LOG:]]
        scores = {s: np.zeros(len(shown)) for s in SCORERS}
        if clicks:
            cv = np.array([vec[row[n]] for n in clicks if n in row])
            for j, p in enumerate(shown):
                n = int(cands[p])
                if n in row and len(cv):
                    sims = cv @ vec[row[n]]
                    scores["cos_max"][j] = sims.max()
                    m = cv.mean(0)
                    scores["cos_mean"][j] = float(m @ vec[row[n]]) / (np.linalg.norm(m) + 1e-12)
                else:
                    no_vec += 1
                scores["cat"][j] = np.mean([cat.get(c) == cat.get(n) for c in clicks])
                scores["sub"][j] = np.mean([sub.get(c) == sub.get(n) for c in clicks])
        for s in SCORERS:
            order = np.lexsort((np.arange(len(shown)), -scores[s]))             # score, then M9's order
            caches[s][int(data.ids[i])] = {"shown": [int(p) for p in shown], "order": [int(o) for o in order],
                                           "status": "ok"}
    print(f"candidate slots without a vector (scored 0 on cosine): {no_vec}")
    return caches


def main():
    data, m9, groups, feats = lr.load()
    caches = control_caches(data, m9, feats)
    half = np.random.default_rng(lr.FUSION_SEED).permutation(data.n_impressions) % 2      # as llm_rerank.fusion
    rows_a, rows_b = np.flatnonzero(half == 0), np.flatnonzero(half == 1)
    sub_a = npr.subset(data, half == 0, "val_llm_halfA")
    grid = {}
    for s in SCORERS:
        for w in lr.WEIGHTS:
            per = me.per_impression_metrics(sub_a, lr.fused_scores(data, m9, caches[s], rows_a, w))
            grid[(s, float(w))] = float(per["AUC"].mean())
    table = pd.Series(grid).unstack(0)
    print("half A AUC (rows: weight, w = 0 is M9, w = 1 the control order alone)\n" + table.to_string(float_format="%.4f"))
    s_best, w_best = max(grid, key=grid.get)
    print(f"chosen on A: scorer {s_best}, w = {w_best}")

    full = npr.subset(data, np.ones(data.n_impressions, bool), "val_llm")
    rows = np.arange(data.n_impressions)
    for s in SCORERS:                                                   # the order alone, all 2,000
        me.evaluate(full, lr.reranked_scores(data, m9, caches[s], rows), name=f"ctl_inweek_{s}_k{K}",
                    notes=f"no LLM: M9's top {K} sorted by {s} to the reader's in-week clicks (doc 22 section 20)")
    sub_b = npr.subset(data, half == 1, "val_llm_halfB")
    me.evaluate(sub_b, lr.fused_scores(data, m9, caches[s_best], rows_b, w_best), name=f"ctl_inweek_k{K}_fusion",
                notes=f"no LLM: fusion of M9 with the {s_best} order, w = {w_best}, both chosen on half A")
    tests = [("val_llm", f"ctl_inweek_{s_best}_k{K}", "sd_na_l3_mean", "vs_m9"),
             ("val_llm", LLM, f"ctl_inweek_{s_best}_k{K}", "llm_vs_ctl"),
             ("val_llm_halfB", f"ctl_inweek_k{K}_fusion", "sd_na_l3_mean", "fusion_vs_m9"),
             ("val_llm_halfB", LLM + "_fusion", f"ctl_inweek_k{K}_fusion", "llm_fusion_vs_ctl_fusion")]
    for split, a, b, tag in tests:
        for metric in ("AUC", "nDCG@10"):
            npr.compare(split, a, b, metric).to_csv(OUT / f"ctl_compare_{tag}_{metric.replace('@', '')}.csv",
                                                    index=False)
    info = {"k": K, "scorers": SCORERS, "chosen_on_A": {"scorer": s_best, "w": w_best}, "seed": lr.FUSION_SEED,
            "grid_A_AUC": {f"{s}|{w}": v for (s, w), v in grid.items()}}
    (OUT / f"ctl_inweek_k{K}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def per_scorer():
    """For the record (not for choosing): every scorer at its own best half-A weight, on half B, against M9 and against
    the c0+log fusion. Saved as ctl_inweek_<scorer>_k10_fusion and ctl_compare_<scorer>_fusion_*.csv."""
    data, m9, groups, feats = lr.load()
    caches = control_caches(data, m9, feats)
    grid = json.loads((OUT / f"ctl_inweek_k{K}.json").read_text("utf-8"))["grid_A_AUC"]
    half = np.random.default_rng(lr.FUSION_SEED).permutation(data.n_impressions) % 2
    rows_b = np.flatnonzero(half == 1)
    sub_b = npr.subset(data, half == 1, "val_llm_halfB")
    for s in SCORERS:
        w = max((float(key.split("|")[1]) for key in grid if key.startswith(s + "|")), key=lambda x: grid[f"{s}|{x}"])
        name = f"ctl_inweek_{s}_k{K}_fusion"
        me.evaluate(sub_b, lr.fused_scores(data, m9, caches[s], rows_b, w), name=name,
                    notes=f"no LLM, for the record: fusion of M9 with the {s} order, w = {w} (best for {s} on half A)")
        for other, tag in (("sd_na_l3_mean", "vs_m9"), (LLM + "_fusion", "llm_fusion_vs")):
            for metric in ("AUC", "nDCG@10"):
                a, b = (name, other) if tag == "vs_m9" else (other, name)
                npr.compare("val_llm_halfB", a, b, metric).to_csv(
                    OUT / f"ctl_compare_{s}_fusion_{tag}_{metric.replace('@', '')}.csv", index=False)


if __name__ == "__main__":
    per_scorer() if sys.argv[1:] == ["perscorer"] else main()
