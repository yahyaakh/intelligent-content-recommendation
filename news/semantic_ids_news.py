"""
Semantic IDs for MIND articles (news doc 23, step S1): build them and check them. No model is trained here.

    Input      the MiniLM article vectors (output/minilm_title_abstract_entities_all, 130,379 articles), normalised.
               The codebooks are fitted on the 101,527 articles of the train split; every article (dev and test
               ones too) gets its codes from its text, so a new article has an ID at once.
    Kinds      res   residual k-means (as the movie Semantic_IDs class and OneRec): k-means with 256 codes on the
                     vectors, subtract each article's centre, k-means with 256 codes on what is left, and once more:
                     3 tokens per article
               flat  three separate flat k-means of the vectors with 64, 256 and 1024 codes (movie doc 33: flat
                     clusters did at least as well as the residual hierarchy)
               rnd   random codes of the same shape as res (3 x 256, uniform): the control for "extra parameters,
                     not meaning"
    Seeds      42, 43, 44 (k-means and random draws); faiss k-means, 25 iterations, 1 restart
    Checks     codes used per level, unique 3-token codes and the largest group sharing all 3, residual length after
               each level (res), and per level L: share of article pairs that share the first L tokens (res) or the
               level-L cluster (flat) and also share the MIND category / subcategory, against all pairs (lift), and
               the weighted correlation between an article's click rate and its group's click rate on the fit days
               (Nov 9-13, articles with at least 200 showings, the article itself left out; as doc 23 section 3A)

    Odd one out  (mode odd; movie doc 33 2b, the word-intrusion test of Chang et al. 2009 with an LLM judge):
               six article titles, five from one group and one from another group; the LLM
               (deepseek-v4.1-flash:cloud, temperature 0) names the odd one. 100 trials per condition: residual
               level 1 (256 groups), flat 1024, MIND subcategory (the editors' groups), random groups (res level 1
               permuted). Seed-42 IDs, train-split articles only, groups with at least 5 articles; chance 1/6.

Outputs: output/news/semantic_ids/<kind>_seed<s>.npz (ids = int article ids, codes = n x 3, 0-based) and
checks.csv. Usage (repository root):
    python news/semantic_ids_news.py build      # all kinds and seeds (skips files that exist), then the checks
    python news/semantic_ids_news.py odd        # the LLM odd-one-out test (answers cached in odd_answers.jsonl)
"""
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_eval as me                  # noqa: E402
import news_protocol as npr             # noqa: E402

OUT = me.ROOT / "output" / "news" / "semantic_ids"
VEC = me.ROOT / "output" / "minilm_title_abstract_entities_all"
SEEDS = (42, 43, 44)
RES_CODES = (256, 256, 256)
FLAT_CODES = (64, 256, 1024)
M_GROUP = 100


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kmeans(x, k, seed):
    km = faiss.Kmeans(x.shape[1], k, niter=25, nredo=1, seed=seed, verbose=False)
    km.train(np.ascontiguousarray(x[FIT]))
    _, a = km.index.search(np.ascontiguousarray(x), 1)
    return a[:, 0].astype(np.int64), km.centroids


def build(kind, seed, vec):
    if kind == "res":
        r, codes, lengths = vec.copy(), [], []
        for k in RES_CODES:
            a, c = kmeans(r, k, seed)
            r = r - c[a]
            codes.append(a)
            lengths.append(float(np.linalg.norm(r[FIT], axis=1).mean()))
        return np.stack(codes, 1), lengths
    if kind == "flat":
        return np.stack([kmeans(vec, k, seed)[0] for k in FLAT_CODES], 1), None
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, k, len(vec)) for k in RES_CODES], 1), None


def pair_lift(group, label):
    """P(same label | same group) / P(same label) over article pairs."""
    lab = pd.factorize(label)[0]
    n_c = np.bincount(lab).astype(np.float64)
    base = (n_c * (n_c - 1)).sum() / (len(lab) * (len(lab) - 1))
    cell = pd.Series(1, index=pd.MultiIndex.from_arrays([group, lab])).groupby(level=[0, 1]).size().to_numpy(np.float64)
    n_g = np.bincount(pd.factorize(group)[0]).astype(np.float64)
    return float((cell * (cell - 1)).sum() / max((n_g * (n_g - 1)).sum(), 1) / base)


def ctr_correlation(group_of_id, a_shows, a_clicks, p):
    ok = group_of_id >= 0
    n_g = int(group_of_id.max()) + 1
    gs = np.bincount(group_of_id[ok], weights=a_shows[ok], minlength=n_g)
    gc = np.bincount(group_of_id[ok], weights=a_clicks[ok], minlength=n_g)
    art = np.flatnonzero((a_shows >= 200) & ok)
    g = group_of_id[art]
    loo = (gc[g] - a_clicks[art] + M_GROUP * p) / (gs[g] - a_shows[art] + M_GROUP)
    own, w = a_clicks[art] / a_shows[art], a_shows[art]
    mo, ml = np.average(own, weights=w), np.average(loo, weights=w)
    return float(np.average((own - mo) * (loo - ml), weights=w)
                 / np.sqrt(np.average((own - mo) ** 2, weights=w) * np.average((loo - ml) ** 2, weights=w)))


def main():
    global FIT
    OUT.mkdir(parents=True, exist_ok=True)
    ids = np.array([int(s[1:]) for s in json.loads((VEC / "article_ids.json").read_text())])
    vec = np.load(VEC / "embeddings.npy").astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    train = me.load_impressions("train")
    size = int(max(ids.max(), train.candidates.max(), train.history.max())) + 1
    in_train = np.zeros(size, bool)
    in_train[train.candidates] = True
    in_train[train.history] = True
    FIT = in_train[ids]
    log(f"{len(ids)} articles, codebooks fitted on {int(FIT.sum())} (train split)")
    lengths = {}
    for kind in ("res", "flat", "rnd"):
        for seed in SEEDS:
            path = OUT / f"{kind}_seed{seed}.npz"
            if path.exists():
                log(f"{path.name} exists, kept")
                continue
            codes, ln = build(kind, seed, vec)
            np.savez(path, ids=ids, codes=codes)
            lengths[(kind, seed)] = ln
            log(f"{path.name}: built" + (f", residual length after each level {np.round(ln, 3).tolist()}" if ln else ""))

    # fit-day click rates per article (Nov 9-13)
    fslot = np.repeat(~npr.val_mask(train), train.sizes)
    a_shows = np.bincount(train.candidates[fslot], minlength=size).astype(np.float64)
    a_clicks = np.bincount(train.candidates[fslot], weights=train.labels[fslot].astype(np.float64), minlength=size)
    p = a_clicks.sum() / a_shows.sum()
    del train, fslot
    news = pd.concat([me.load_news(s)[["category", "subcategory"]] for s in ("train", "dev", "test")])
    news = news[~news.index.duplicated(keep="first")].reindex(ids)
    rows = []
    for kind in ("res", "flat", "rnd"):
        for seed in SEEDS:
            codes = np.load(OUT / f"{kind}_seed{seed}.npz")["codes"]
            full = codes[:, 0] * 10**8 + codes[:, 1] * 10**4 + codes[:, 2]
            n_full = np.bincount(pd.factorize(full)[0])
            for level in range(3):
                if kind == "flat":
                    grp = codes[:, level]
                else:
                    grp = pd.factorize(pd.Series(list(map(tuple, codes[:, :level + 1]))))[0]
                g_of_id = np.full(size, -1, np.int64)
                g_of_id[ids] = grp
                rows.append({"kind": kind, "seed": seed, "level": level + 1, "groups": int(len(np.unique(grp))),
                             "codes_used": int(len(np.unique(codes[:, level]))),
                             "median_articles_per_group": float(np.median(np.bincount(pd.factorize(grp)[0]))),
                             "unique_full_codes": int(len(n_full)), "largest_full_code_group": int(n_full.max()),
                             "residual_length": (lengths.get((kind, seed)) or [np.nan] * 3)[level],
                             "lift_category": pair_lift(grp, news["category"].fillna("").to_numpy()),
                             "lift_subcategory": pair_lift(grp, news["subcategory"].fillna("").to_numpy()),
                             "ctr_correlation": ctr_correlation(g_of_id, a_shows, a_clicks, p)})
            log(f"checks {kind} seed {seed} done")
    t = pd.DataFrame(rows)
    path = OUT / "checks.csv"
    if path.exists():
        path = OUT / f"checks_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    t.to_csv(path, index=False)
    log(f"checks -> {path.name}:\n" + t.to_string(index=False, float_format="%.3f"))


def odd_one_out():
    import requests
    from scipy.stats import binomtest
    from llm_labels import read_articles
    ids = np.array([int(s[1:]) for s in json.loads((VEC / "article_ids.json").read_text())])
    train = me.load_impressions("train")
    in_train = np.zeros(int(max(ids.max(), train.candidates.max(), train.history.max())) + 1, bool)
    in_train[train.candidates] = True
    in_train[train.history] = True
    del train
    keep = in_train[ids]
    arts = read_articles({me.news_key(i) for i in ids[keep]})
    res = np.load(OUT / "res_seed42.npz")["codes"][keep, 0]
    conditions = {"residual level 1": res, "flat 1024": np.load(OUT / "flat_seed42.npz")["codes"][keep, 2],
                  "MIND subcategory": pd.factorize([arts[me.news_key(i)]["subcategory"] for i in ids[keep]])[0],
                  "random groups": np.random.default_rng(42).permutation(res)}
    art_ids = ids[keep]
    cache_path = OUT / "odd_answers.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            cache[(r["condition"], r["trial"])] = r
    rows = []
    with open(cache_path, "a", encoding="utf-8") as f:
        for condition, group in conditions.items():
            rng = np.random.default_rng(42)
            members = pd.Series(np.arange(len(art_ids))).groupby(group).apply(list).to_dict()
            groups = sorted(g for g, ms in members.items() if len(ms) >= 5)
            for trial in range(100):
                g = groups[rng.integers(len(groups))]
                five = list(rng.choice(members[g], 5, replace=False))
                intruder = int(rng.choice(np.flatnonzero(group != g)))
                shown = [int(x) for x in rng.permutation(five + [intruder])]
                answer = shown.index(intruder) + 1
                record = cache.get((condition, trial))
                if record is None or record.get("error"):
                    lines = "\n".join(f"{i + 1}. {arts[me.news_key(art_ids[m])]['title']}" for i, m in enumerate(shown))
                    prompt = ("Below are six news articles. Five of them were put in the same group by a news "
                              f"recommender system; one comes from a different group.\n{lines}\n\nWhich article is the "
                              'odd one out? Return JSON in exactly this form: {"odd": number}')
                    record = {"condition": condition, "trial": trial, "shown": [int(art_ids[m]) for m in shown],
                              "answer": answer}
                    try:
                        r = requests.post("http://localhost:11434/api/chat", timeout=180, json={
                            "model": "deepseek-v4.1-flash:cloud", "stream": False, "think": False,
                            "options": {"temperature": 0, "seed": 42},
                            "format": {"type": "object", "properties": {"odd": {"type": "integer"}}, "required": ["odd"]},
                            "messages": [{"role": "system", "content": "You always answer with JSON only."},
                                         {"role": "user", "content": prompt}]})
                        r.raise_for_status()
                        j = r.json()
                        record.update(content=j["message"]["content"], tokens_in=j.get("prompt_eval_count"),
                                      tokens_out=j.get("eval_count"))
                    except requests.RequestException as e:
                        record.update(content="", error=repr(e))
                    f.write(json.dumps(record) + "\n")
                    f.flush()
                try:
                    guess = int(json.loads(record["content"])["odd"])
                except (ValueError, KeyError, TypeError):
                    guess = -1
                rows.append({"condition": condition, "trial": trial, "correct": guess == answer, "parsed": guess != -1})
            log(f"odd one out: {condition} done")
    t = pd.DataFrame(rows)
    out = []
    for condition, g in t.groupby("condition", sort=False):
        k = int(g.correct.sum())
        p = binomtest(k, len(g), 1 / 6, alternative="greater").pvalue
        out.append({"condition": condition, "trials": len(g), "correct": k, "accuracy": k / len(g), "chance": 1 / 6,
                    "p_value": p, "p_bonferroni": min(1.0, len(conditions) * p), "unparsed": int((~g.parsed).sum())})
    out = pd.DataFrame(out)
    out.to_csv(OUT / "odd_summary.csv", index=False)
    log("odd one out:\n" + out.to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        main()
    elif sys.argv[1:] == ["odd"]:
        odd_one_out()
    else:
        sys.exit(__doc__)
