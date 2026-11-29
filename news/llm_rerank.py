'''
L3 of doc 22: an LLM reranks the top K of M9's ranking in each impression of the fixed sample val_llm (Nov 14).

    Base ranking   M9's design on Nov 14: sd_na_l3_mean (doc 19, level 1 Nov 9-12, level 2 trained on Nov 13),
                   output/news/stack_day/level2_noarticle/level3/mean_d14.npy (same order as npr.load_val()).
    Reranked       M9's top K (K = 10 or 20); lists of K or fewer are reranked whole. Every other candidate keeps
                   M9's order below them, so the metrics are over the whole impression, as for every other model.
    Shown order    the K candidates are shown in a fixed random order per impression (seed 42 + impression id),
                   not in M9's order, so the LLM's order is its own judgment. Fusion with M9 is a separate step.
    Prompts        r1: titles of the last 20 history clicks; candidate titles.
                   r2: as r1, plus category / subcategory on both sides and the abstract's first sentence of
                       each candidate.
                   r3: as r2, plus each candidate's clicks and showings so far and when it was first seen (as movie
                       prompt p5), from the doc 04 features (known at impression time).
    References     M9 and M1 (popularity, cum_ctr) on the same impressions.
    Model         deepseek-v4.1-flash through Ollama cloud (localhost:11434), temperature 0, JSON schema.
                  Another model: set the environment variable LLM_RERANK_MODEL (e.g. kimi-k3.1-pro:cloud);
                  its cache file has its own name and its result names get the suffix _<model>.
                  Reasoning: set LLM_RERANK_THINK=on (or a level such as low/medium/high); cache and result names
                  get the suffix _think (or _think-<level>), and the reasoning text is stored with each answer.
    Other base     LLM_RERANK_BASE=sdft reranks the top K of the stack with the fine-tuned MiniLM (doc 21,
                   sdft_add_l3_mean, day split) instead of M9; cache and result names get the suffix _on-sdft,
                   and reports compare with that base, with M1 and with M9.
    Cache          output/news/llm_rerank/<model>_<prompt>_k<K>.jsonl, one line per impression; a run only
                   calls the impressions that are not in the cache, and nothing is overwritten.

Command line (repository root):
    python news/llm_rerank.py pilot  [prompt] [K]        20 impressions (5 per history group): tokens, cost, parsing
    python news/llm_rerank.py run    <prompt> <K> [n]     the first n impressions of val_llm (all 2,000 by default)
    python news/llm_rerank.py report <prompt> <K>         metrics of the reranked lists vs M9 on the same impressions
    python news/llm_rerank.py fusion <prompt> <K>         rank fusion with M9: weight chosen on half A, reported on B
    python news/llm_rerank.py show   [prompt] [K]         print one prompt (no call)
'''
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_eval as me                  # noqa: E402
import news_protocol as npr             # noqa: E402
from llm_labels import read_articles    # noqa: E402

OUT = me.ROOT / "output" / "news" / "llm_rerank"
M9_SCORES = me.ROOT / "output" / "news" / "stack_day" / "level2_noarticle" / "level3" / "mean_d14.npy"
# Base ranking whose top K the LLM reranks: day-split Nov 14 scores, same order as npr.load_val().
BASES = {"m9": (M9_SCORES, "sd_na_l3_mean", "M9 design (doc 19/20)"),
         "sdft": (me.ROOT / "output" / "news" / "stack_ft" / "day" / "add" / "level3" / "scores_d14.npy",
                  "sdft_add_l3_mean", "stack + fine-tuned MiniLM (doc 21)")}
BASE = os.environ.get("LLM_RERANK_BASE", "m9")             # another base: set LLM_RERANK_BASE=sdft
BASE_SCORES, BASE_NAME, BASE_NOTE = BASES[BASE]
BASE_TAG = "" if BASE == "m9" else f"_on-{BASE}"
OLLAMA = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "deepseek-v4.1-flash:cloud"
MODEL = os.environ.get("LLM_RERANK_MODEL", DEFAULT_MODEL)  # another model: set LLM_RERANK_MODEL=<name>:cloud
THINK = os.environ.get("LLM_RERANK_THINK", "")             # reasoning: "" = off (default), "on", or a level ("low", ...)
THINK_TAG = "" if not THINK else ("_think" if THINK == "on" else f"_think-{THINK}")
TAG = ("" if MODEL == DEFAULT_MODEL else "_" + MODEL.split(":")[0]) + THINK_TAG + BASE_TAG   # result-name suffix
PRICE = {"deepseek-v4.1-flash:cloud": (0.30, 1.20),       # $ per 1M input / output tokens, listed peak price
         "kimi-k3.1-pro:cloud": (2.00, 10.00),             # ollama.com/library/kimi-k3.1-pro, checked 2026-11-29
         "mimo-v2.6-pro:cloud": (0.435, 0.87)}             # ollama.com/pricing, checked 2026-11-29
SEED = 42
N_HISTORY = 20
PILOT_PER_GROUP = 5
SYSTEM = ("You are a news recommendation expert for a news website. "
          "You always answer with JSON only.")


# ---------------------------------------------------------------------------------------------------- data
FEATURES = ["cum_clicks", "cum_shows", "age_hours", "cum_ctr"]


def load():
    """val_llm impressions, M9's scores on them (flat, same layout), their history groups and the doc 04
    popularity features of the sample candidates (dict name -> flat array; cum_ctr is M1)."""
    train = me.load_impressions("train")
    vmask = npr.val_mask(train)
    val = npr.subset(train, vmask, "val")
    m9 = np.load(BASE_SCORES).astype(np.float64)              # the base ranking (M9 unless LLM_RERANK_BASE is set)
    assert len(m9) == val.n_candidates
    sample = npr.load_sample("val_llm")
    keep = np.isin(val.ids, sample.ids)
    slot = np.repeat(keep, val.sizes)
    m9_sample = m9[slot]
    assert np.array_equal(val.ids[keep], sample.ids) and len(m9_sample) == sample.n_candidates
    groups = npr.history_group(np.diff(sample.history_offsets))
    vslot = np.repeat(vmask, train.sizes)
    feats = {n: np.load(me.ROOT / "output" / "news" / "features" / f"{n}_train.npy")[vslot][slot] for n in FEATURES}
    return sample, m9_sample, groups, feats


def top_k(scores, k):
    """Positions (within the impression) of the top k by score, highest first; ties in file order."""
    order = np.argsort(-scores, kind="stable")
    return order[:k]


def first_sentence(text, max_words=30):
    if not text:
        return ""
    s = re.split(r"(?<=[.!?])\s+", text.strip())[0]
    words = s.split()
    return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


def article_line(a, prompt, with_abstract):
    title = a["title"] if a else "(unknown article)"
    if prompt == "r1" or not a:
        return title
    line = f"{title} [{a['category']} / {a['subcategory']}]"
    if with_abstract and a["abstract"]:
        line += f" - {first_sentence(a['abstract'])}"
    return line


def stats_line(clicks, shows, age):
    """r3: what the site knows about a candidate at impression time."""
    age_text = f"{age:.0f} hours" if age < 48 else f"{age / 24:.0f} days"
    if shows < 1:
        return f" (new: not shown to readers before; first seen {age_text} ago)"
    return (f" (clicked {clicks:.0f} times in {shows:.0f} showings so far, {100 * clicks / shows:.1f}%; "
            f"first seen {age_text} ago)")


# ---------------------------------------------------------------------------------------------------- prompts
def build(data, i, m9, k, prompt, articles, feats):
    """Prompt and the shown order for impression i: returns (user text, shown positions within the impression)."""
    cands = data.candidates_of(i)
    base = data.offsets[i]
    top = top_k(m9[data.offsets[i]:data.offsets[i + 1]], k)
    rng = np.random.default_rng(SEED + int(data.ids[i]))
    shown = top[rng.permutation(len(top))]
    hist = data.history_of(i)[-N_HISTORY:]
    lines = []
    if len(hist):
        lines.append(f"A reader recently clicked these news articles (oldest first, at most {N_HISTORY}):")
        lines += [f"- {article_line(articles.get(me.news_key(n)), prompt, False)}" for n in hist]
        task = "Rank the candidate articles below by how likely this reader is to click each one, most likely first."
    else:
        lines.append("This reader has no reading history on the site.")
        task = ("Rank the candidate articles below by how likely a typical reader of the site is to click each one "
                "right now, most likely first.")
    lines += ["", task, "", "Candidates:"]
    lines += [f"[{j + 1}] {article_line(articles.get(me.news_key(cands[p])), prompt, True)}"
              + (stats_line(feats["cum_clicks"][base + p], feats["cum_shows"][base + p], feats["age_hours"][base + p])
                 if prompt == "r3" else "")
              for j, p in enumerate(shown)]
    lines += ["", f'Answer with this JSON object only: {{"ranking": [...]}}, a list of all {len(shown)} candidate '
                  f"numbers (1 to {len(shown)}), each exactly once, most likely click first."]
    return "\n".join(lines), shown


def schema(n):
    return {"type": "object", "required": ["ranking"],
            "properties": {"ranking": {"type": "array", "minItems": n, "maxItems": n,
                                       "items": {"type": "integer", "minimum": 1, "maximum": n}}}}


def call(user, n):
    think = False if not THINK else (True if THINK == "on" else THINK)
    payload = {"model": MODEL, "stream": False, "format": schema(n), "think": think, "keep_alive": "30m",
               "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
               "options": {"temperature": 0, "seed": SEED, "num_ctx": 8192}}
    t0 = time.time()
    r = requests.post(OLLAMA, json=payload, timeout=600)
    r.raise_for_status()
    out = r.json()
    stats = {"wall_seconds": round(time.time() - t0, 3), "prompt_tokens": out.get("prompt_eval_count", 0),
             "output_tokens": out.get("eval_count", 0)}
    if THINK:
        stats["thinking"] = out["message"].get("thinking", "")
    return out["message"]["content"], stats


def parse(raw, n):
    """LLM answer -> (order as 0-based shown indices, status). Repeated or out-of-range numbers are dropped,
    missing ones are appended in shown order; status says whether that was needed."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    try:
        ranking = json.loads(text)["ranking"]
        ranking = [int(x) for x in ranking]
    except (ValueError, KeyError, TypeError):
        return list(range(n)), "unreadable"
    seen, order = set(), []
    for x in ranking:
        if 1 <= x <= n and x - 1 not in seen:
            seen.add(x - 1)
            order.append(x - 1)
    status = "ok" if len(order) == n and len(ranking) == n else "repaired"
    order += [j for j in range(n) if j not in seen]
    return order, status


# ---------------------------------------------------------------------------------------------------- runs
def cache_path(prompt, k):
    return OUT / f"{MODEL.replace(':', '_')}_{prompt}_k{k}{THINK_TAG}{BASE_TAG}.jsonl"


def read_cache(path):
    return {} if not path.exists() else {r["impression_id"]: r for r in map(json.loads, path.open(encoding="utf-8"))}


def pilot_rows(groups):
    return np.concatenate([np.flatnonzero(groups == g)[:PILOT_PER_GROUP] for g in npr.GROUPS])


def needed_articles(data, rows):
    ids = set()
    for i in rows:
        ids.update(me.news_key(n) for n in data.history_of(i)[-N_HISTORY:])
        ids.update(me.news_key(n) for n in data.candidates_of(i))
    return ids


def run(prompt, k, rows, data, m9, feats):
    OUT.mkdir(parents=True, exist_ok=True)
    path = cache_path(prompt, k)
    done = read_cache(path)
    todo = [i for i in rows if int(data.ids[i]) not in done]
    print(f"{MODEL} {prompt} K={k}: {len(todo)} of {len(rows)} impressions to call -> {path.name}", flush=True)
    if not todo:
        return
    articles = read_articles(needed_articles(data, todo))
    with path.open("a", encoding="utf-8") as f:
        for c, i in enumerate(todo):
            user, shown = build(data, i, m9, k, prompt, articles, feats)
            error = None
            try:
                raw, stats = call(user, len(shown))
            except requests.RequestException as e:
                raw, stats, error = "", {}, repr(e)
            order, status = parse(raw, len(shown))
            rec = {"impression_id": int(data.ids[i]), "model": MODEL, "prompt": prompt, "k": k,
                   "shown": [int(p) for p in shown], "raw": raw, "order": order,
                   "status": status if error is None else "error", "error": error, **stats}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if c % 25 == 0 or c == len(todo) - 1:
                print(f"  {c + 1}/{len(todo)}  {stats.get('wall_seconds', 0):.1f}s  in {stats.get('prompt_tokens', 0)}"
                      f"  out {stats.get('output_tokens', 0)}  {rec['status']}", flush=True)


# ---------------------------------------------------------------------------------------------------- scores
def reranked_scores(data, m9, cache, rows):
    """Flat scores for the impressions in rows: the LLM order on M9's top K, M9's order below."""
    parts = []
    for i in rows:
        s = m9[data.offsets[i]:data.offsets[i + 1]]
        rec = cache[int(data.ids[i])]
        shown = np.array(rec["shown"])
        new = np.argsort(np.argsort(-s, kind="stable"), kind="stable").astype(np.float64)   # M9 rank, 0 = top
        new = -new                                                                          # higher = better
        top_floor = new[shown].min()
        for r, j in enumerate(rec["order"]):
            new[shown[j]] = top_floor + (len(shown) - r) / (len(shown) + 1)   # LLM order, still above the rest
        parts.append(new)
    return np.concatenate(parts)


def report(prompt, k, rows=None, tag=None):
    data, m9, groups, feats = load()
    cache = read_cache(cache_path(prompt, k))
    rows = np.array([i for i in range(data.n_impressions) if int(data.ids[i]) in cache]) if rows is None else rows
    rows = np.sort(rows)                                   # file order, as npr.subset keeps it
    sub =npr.subset(data, np.isin(np.arange(data.n_impressions), rows), f"val_llm{tag or ''}")
    m9_sub = np.concatenate([m9[data.offsets[i]:data.offsets[i + 1]] for i in rows])
    m1_sub = np.concatenate([feats["cum_ctr"][data.offsets[i]:data.offsets[i + 1]] for i in rows])
    llm_sub = reranked_scores(data, m9, cache, rows)
    name = f"llm_{prompt}_k{k}{TAG}"
    stats = pd.DataFrame([cache[int(data.ids[i])] for i in rows])
    print(f"{len(rows)} impressions; answers: {stats['status'].value_counts().to_dict()}")
    res = {"m1": me.evaluate(sub, m1_sub, name="m1_cum_ctr", notes="M1 popularity on the sample"),
           "m9": me.evaluate(sub, m9_sub, name=BASE_NAME, notes=f"{BASE_NOTE} on the sample"),
           "llm": me.evaluate(sub, llm_sub, name=name, notes=f"{MODEL} reranks the top {k} of {BASE_NAME}, "
                              f"prompt {prompt}" + (f", reasoning {THINK}" if THINK else ""))}
    per = {"M1": me.per_impression_metrics(sub, m1_sub), "Base": me.per_impression_metrics(sub, m9_sub),
           "LLM": me.per_impression_metrics(sub, llm_sub)}
    print(f"base: {BASE_NAME}")
    g = npr.history_group(per["Base"]["history_len"])
    table = pd.DataFrame({grp: {"n": int((g == grp).sum()),
                                **{f"{m} {met}": per[m][met][g == grp].mean() for met in ("AUC", "nDCG@10")
                                   for m in per}} for grp in npr.GROUPS}).T
    print("by history group:\n" + table.to_string(float_format="%.4f"))
    if tag is None:                                            # full runs: paired tests, saved next to the answers
        for other in (BASE_NAME, "m1_cum_ctr") + (("sd_na_l3_mean",) if BASE != "m9" else ()):
            for metric in ("AUC", "nDCG@10"):
                c = npr.compare("val_llm", name, other, metric)
                c.to_csv(OUT / f"compare_{name}_vs_{other}_{metric.replace('@', '')}.csv", index=False)
    tok_in, tok_out = stats["prompt_tokens"].sum(), stats["output_tokens"].sum()
    if MODEL in PRICE:
        p_in, p_out = PRICE[MODEL]
        cost = (tok_in * p_in + tok_out * p_out) / 1e6
        cost_text = f"cost ${cost:.4f} (${cost / len(stats) * 2000:.2f} per 2,000)"
    else:
        cost_text = "cost: no listed price for this model in PRICE"
    print(f"tokens per impression: in {tok_in / len(stats):.0f}, out {tok_out / len(stats):.0f}; "
          f"{cost_text}; seconds per call {stats['wall_seconds'].mean():.2f}")
    return res


# ---------------------------------------------------------------------------------------------------- fusion
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 1)
FUSION_SEED = 42


def fused_scores(data, m9, cache, rows, w):
    """Inside M9's top K: (1 - w) x M9 rank + w x LLM rank (lower = better); ties go to M9. Below: M9's order."""
    parts = []
    for i in rows:
        s = m9[data.offsets[i]:data.offsets[i + 1]]
        rec = cache[int(data.ids[i])]
        shown = np.array(rec["shown"])
        m9_rank = np.argsort(np.argsort(-s, kind="stable"), kind="stable").astype(np.float64)
        new = -m9_rank
        llm_rank = np.empty(len(shown))
        llm_rank[np.array(rec["order"])] = np.arange(len(shown))          # LLM rank of each shown candidate
        mix = (1 - w) * m9_rank[shown] + w * llm_rank
        order = np.lexsort((m9_rank[shown], mix))                          # best first
        top_floor = new[shown].min()
        for r, j in enumerate(order):
            new[shown[j]] = top_floor + (len(shown) - r) / (len(shown) + 1)
        parts.append(new)
    return np.concatenate(parts)


def fusion(prompt, k):
    """Weight chosen on half A of val_llm (by mean AUC), reported on half B, with paired tests against M9."""
    data, m9, groups, feats = load()
    cache = read_cache(cache_path(prompt, k))
    assert len(cache) == data.n_impressions, "fusion needs every val_llm impression answered"
    half = np.random.default_rng(FUSION_SEED).permutation(data.n_impressions) % 2   # 0 = A (choose), 1 = B (report)
    out = {}
    for h, label in ((0, "A"), (1, "B")):
        rows = np.flatnonzero(half == h)
        sub = npr.subset(data, half == h, f"val_llm_half{label}")
        m9_sub = np.concatenate([m9[data.offsets[i]:data.offsets[i + 1]] for i in rows])
        res = {}
        for w in WEIGHTS:
            per = me.per_impression_metrics(sub, fused_scores(data, m9, cache, rows, w))
            res[float(w)] = {m: float(per[m].mean()) for m in me.METRICS}
        out[label] = {"rows": rows, "sub": sub, "m9": m9_sub, "grid": pd.DataFrame(res).T}
    grid_a = out["A"]["grid"]
    w_best = float(grid_a["AUC"].idxmax())
    print(f"{prompt} K={k}: weight grid on half A (w = 0 is {BASE_NAME}, w = 1 is the LLM alone)\n" + grid_a.to_string(float_format="%.4f"))
    print(f"chosen on A: w = {w_best}")
    b = out["B"]
    name = f"llm_{prompt}_k{k}{TAG}_fusion"
    me.evaluate(b["sub"], b["m9"], name=BASE_NAME, notes=f"{BASE_NOTE}, half B of val_llm")
    me.evaluate(b["sub"], fused_scores(data, m9, cache, b["rows"], w_best), name=name,
                notes=f"rank fusion with {BASE_NAME}, w = {w_best} chosen on half A")
    me.evaluate(b["sub"], fused_scores(data, m9, cache, b["rows"], 1.0), name=f"llm_{prompt}_k{k}{TAG}",
                notes=f"LLM order alone on the top K of {BASE_NAME}, half B")
    print("half B grid (for the record, not for choosing)\n" + b["grid"].to_string(float_format="%.4f"))
    for other, short in ((BASE_NAME, BASE),) + ((("sd_na_l3_mean", "m9"),) if BASE != "m9" else ()):
        for metric in ("AUC", "nDCG@10"):
            c = npr.compare(b["sub"].split, name, other, metric)
            c.to_csv(OUT / f"compare_{name}_halfB_vs_{short}_{metric.replace('@', '')}.csv", index=False)
    info = {"prompt": prompt, "k": k, "w_chosen_on_A": w_best, "seed": FUSION_SEED,
            "grid_A": grid_a.to_dict(), "grid_B": b["grid"].to_dict()}
    (OUT / f"fusion_{prompt}_k{k}{TAG}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    prompt = sys.argv[2] if len(sys.argv) > 2 else "r1"
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    if cmd == "show":
        data, m9, groups, feats = load()
        rows = pilot_rows(groups)
        print(build(data, rows[0], m9, k, prompt, read_articles(needed_articles(data, rows[:1])), feats)[0])
        print("\n---- history > 10 ----\n")
        print(build(data, rows[-1], m9, k, prompt, read_articles(needed_articles(data, rows[-1:])), feats)[0])
    elif cmd == "pilot":
        data, m9, groups, feats = load()
        rows = pilot_rows(groups)
        run(prompt, k, rows, data, m9, feats)
        report(prompt, k, rows=rows, tag="_pilot")
    elif cmd == "run":
        data, m9, groups, feats = load()
        n = int(sys.argv[4]) if len(sys.argv) > 4 else data.n_impressions
        run(prompt, k, np.arange(n), data, m9, feats)
    elif cmd == "report":
        report(prompt, k)
    elif cmd == "fusion":
        fusion(prompt, k)
    else:
        sys.exit(__doc__)
