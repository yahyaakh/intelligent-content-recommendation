"""LLM article labels for MIND (doc 22, experiment L1): pilot with local Ollama models.

Two designs:
  A  one article per call, full schema: MIND category and subcategory (predicted blind), entities, and the labels
     MIND does not have (tone, sensitive content, kind, headline style). Used for the check against MIND.
  B  only the labels MIND does not have, BATCH articles per call, short codes. The cheap design for all articles.

Check set: a fixed random 2,000 of the distinct candidate articles of the LLM samples val_llm + dev_llm (seed 42).
The pilot labels the first N of them with both designs, so A and B can be compared on the same articles.

Usage:
  python news/llm_labels.py sample                      # writes output/news/llm_labels/check_articles.csv once
  python news/llm_labels.py run <model> <A|B> [n]       # labels the first n check articles (default 300); cached
  python news/llm_labels.py report <model,...> [n]      # accuracy, tokens and time of the cached labels

Answers are cached per model and design (JSONL, appended); a rerun only labels what is missing.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import tiktoken

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Mind_Large_Data"
PROTOCOL = ROOT / "output" / "news" / "protocol"
OUT = ROOT / "output" / "news" / "llm_labels"
CHECK = OUT / "check_articles.csv"
OLLAMA = "http://localhost:11434/api/chat"
N_CHECK, SEED, BATCH = 2_000, 42, 25

# USD per 1M tokens (input, output) at peak, from https://ollama.com/pricing on 2026-11-28; local models cost 0.
# Token counts are each model's own (Ollama's prompt_eval_count / eval_count), so they are what is billed.
# The five hosted models chosen on 2026-11-28 (doc 22, L1); deepseek is run off-peak (half these prices).
PRICES = {"deepseek-v4.1-flash:cloud": (0.30, 1.20), "mimo-v2.6-flash:cloud": (0.14, 0.28),
          "gemma4:31b-cloud": (0.14, 0.40), "glm-5.3-flash:cloud": (0.15, 0.50),
          "minimax-m3.1-flash:cloud": (0.15, 0.60)}
HOSTED = list(PRICES)
# Thinking settings from /api/show (2026-11-28): glm-5.3-flash offers only low/high/max, so it runs at "low";
# minimax-m3.1-flash has no thinking setting, so the field is left out. All other models: thinking off.
THINK = {"glm-5.3-flash:cloud": "low", "minimax-m3.1-flash:cloud": None}

TONES = ["pos", "neu", "neg"]
SENSITIVE = ["violence", "death", "crime", "disaster", "politics", "sex"]
KINDS = ["news", "feature", "opinion", "service", "celebrity"]
HEADLINES = ["info", "bait", "list", "question"]

DEFINITIONS = """Label definitions:
- t (tone, for a typical reader): pos = good news or pleasant, neu = neutral or mixed, neg = bad news or upsetting.
- s (sensitive content, any number, empty list if none): violence, death, crime, disaster (accidents, storms, fires, \
earthquakes), politics, sex.
- k (kind): news = report of a current event; feature = human interest, background, profile; opinion = opinion, \
analysis, review, commentary; service = advice, how-to, recipes, lists of products or places, weather, prices, deals; \
celebrity = celebrities, gossip, royals.
- h (headline style): info = the title says what happened; bait = the title withholds the key fact so that readers \
click; list = a listicle ("10 ways ..."); question = the title is a question."""

# Several cloud models ignore the JSON schema (they wrap the answer in a code block or rename keys), so the prompt
# also spells out the exact object (prompt version 1; version 0 without it is kept in smoke_prompt_v0/).
FORMAT_A = ("\n\nAnswer with exactly this JSON object and these keys, nothing else:\n"
            '{"category": "...", "subcategory": "...", "entities": ["..."], "t": "pos|neu|neg", "s": ["..."], '
            '"k": "news|feature|opinion|service|celebrity", "h": "info|bait|list|question"}')
FORMAT_B = ("\n\nAnswer with exactly this JSON object and these keys, nothing else:\n"
            '{"items": [{"i": 1, "t": "pos|neu|neg", "s": ["..."], "k": "news|feature|opinion|service|celebrity", '
            '"h": "info|bait|list|question"}, ...]}')


# ---------------------------------------------------------------------------------------------------- data
def news_path(split, name):
    return DATA / f"MINDlarge_{split}" / f"MINDlarge_{split}" / name


def entity_labels(field):
    try:
        return [e["Label"] for e in json.loads(field)] if field else []
    except (ValueError, KeyError, TypeError):
        return []


def read_articles(ids=None):
    """Raw news.tsv rows (first occurrence over train, dev, test), streamed to keep memory low."""
    articles = {}
    for split in ["train", "dev", "test"]:
        with open(news_path(split, "news.tsv"), encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 8 or p[0] in articles or (ids is not None and p[0] not in ids):
                    continue
                names = list(dict.fromkeys(entity_labels(p[6]) + entity_labels(p[7])))
                articles[p[0]] = {"news_id": p[0], "category": p[1], "subcategory": p[2], "title": p[3],
                                  "abstract": p[4], "entities": json.dumps(names)}
    return articles


def sample():
    if CHECK.exists():
        sys.exit(f"{CHECK} exists; it is fixed and is not redrawn")
    cand = set()
    for name, split in [("val_llm", "train"), ("dev_llm", "dev")]:
        with open(PROTOCOL / f"sample_{name}.csv") as f:
            wanted = {int(r["impression_id"]) for r in csv.DictReader(f)}
        with open(news_path(split, "behaviors.tsv"), encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if int(p[0]) in wanted:
                    cand.update(x.split("-")[0] for x in p[4].split())
    pool = sorted(cand)
    pick = np.random.default_rng(SEED).choice(len(pool), N_CHECK, replace=False)
    ids = [pool[i] for i in pick]                     # in drawing order: the pilot takes the first n
    articles = read_articles(set(ids))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([articles[i] for i in ids]).to_csv(CHECK, index=False)
    # the label spaces of MIND, from all articles
    every = read_articles()
    frame = pd.DataFrame(every.values())
    spaces = {"categories": sorted(frame["category"].unique()),
              "subcategories": sorted(frame["subcategory"].unique()),
              "category_share": frame["category"].value_counts(normalize=True).round(6).to_dict(),
              "subcategory_share": frame["subcategory"].value_counts(normalize=True).round(6).to_dict(),
              "subcategory_parent": frame.groupby("subcategory")["category"].agg(lambda x: x.mode()[0]).to_dict()}
    (OUT / "mind_label_space.json").write_text(json.dumps(spaces, indent=1))
    print(f"{len(pool):,} distinct sample candidates; {N_CHECK} drawn -> {CHECK}; "
          f"{len(spaces['categories'])} categories, {len(spaces['subcategories'])} subcategories")


def check_articles(n):
    return pd.read_csv(CHECK, dtype=str, keep_default_na=False).head(n)


def label_space():
    return json.loads((OUT / "mind_label_space.json").read_text())


# ---------------------------------------------------------------------------------------------------- prompts
def article_block(row):
    text = f"Title: {row['title']}"
    return text + (f"\nAbstract: {row['abstract']}" if row["abstract"] else "")


def design_a(space):
    system = ("You label news articles from MSN News (2019). Answer with JSON only.\n\n"
              f"category: one of {', '.join(space['categories'])}.\n"
              f"subcategory: one of these MSN subcategory codes: {', '.join(space['subcategories'])}.\n"
              "entities: up to 5 named entities in the article (people, organisations, places, events, works), "
              "with their usual English names.\n" + DEFINITIONS + FORMAT_A)
    schema = {"type": "object", "required": ["category", "subcategory", "entities", "t", "s", "k", "h"],
              "properties": {"category": {"type": "string", "enum": space["categories"]},
                             "subcategory": {"type": "string", "enum": space["subcategories"]},
                             "entities": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                             "t": {"type": "string", "enum": TONES},
                             "s": {"type": "array", "items": {"type": "string", "enum": SENSITIVE}},
                             "k": {"type": "string", "enum": KINDS},
                             "h": {"type": "string", "enum": HEADLINES}}}
    return system, schema


def design_b(n_items):
    system = ("You label news articles from MSN News (2019). Answer with JSON only: one item per article, in the "
              "given order, with i = the article number.\n\n" + DEFINITIONS + FORMAT_B)
    item = {"type": "object", "required": ["i", "t", "s", "k", "h"],
            "properties": {"i": {"type": "integer"},
                           "t": {"type": "string", "enum": TONES},
                           "s": {"type": "array", "items": {"type": "string", "enum": SENSITIVE}},
                           "k": {"type": "string", "enum": KINDS},
                           "h": {"type": "string", "enum": HEADLINES}}}
    schema = {"type": "object", "required": ["items"],
              "properties": {"items": {"type": "array", "items": item, "minItems": n_items, "maxItems": n_items}}}
    return system, schema


def call(model, system, user, schema, num_ctx):
    payload = {"model": model, "stream": False, "format": schema, "keep_alive": "30m",
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "options": {"temperature": 0, "seed": SEED, "num_ctx": num_ctx}}
    think = THINK.get(model, False)
    if think is not None:
        payload["think"] = think
    t0 = time.time()
    r = requests.post(OLLAMA, json=payload, timeout=600)
    r.raise_for_status()
    out = r.json()
    ns = 1e-9
    return out["message"]["content"], {
        "thinking_chars": len(out["message"].get("thinking") or ""),
        "wall_seconds": round(time.time() - t0, 3),
        "prompt_tokens": out.get("prompt_eval_count", 0), "output_tokens": out.get("eval_count", 0),
        "prompt_seconds": round(out.get("prompt_eval_duration", 0) * ns, 3),
        "output_seconds": round(out.get("eval_duration", 0) * ns, 3),
        "load_seconds": round(out.get("load_duration", 0) * ns, 3)}


# ---------------------------------------------------------------------------------------------------- runs
def cache_path(model, design):
    return OUT / f"{model.replace(':', '_').replace('/', '_')}_{design}.jsonl"


def read_cache(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def run(model, design, n):
    arts = check_articles(n)
    path = cache_path(model, design)
    done = {r["news_id"] for rec in read_cache(path) for r in rec["articles"]}
    todo = arts[~arts["news_id"].isin(done)]
    enc = tiktoken.get_encoding("o200k_base")
    space = label_space()
    print(f"{model} design {design}: {len(todo)} of {len(arts)} articles to label -> {path.name}", flush=True)
    groups = [todo.iloc[i:i + 1] for i in range(len(todo))] if design == "A" else \
             [todo.iloc[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    with path.open("a", encoding="utf-8") as f:
        for g, part in enumerate(groups):
            if design == "A":
                system, schema = design_a(space)
                user = "Label this news article.\n\n" + article_block(part.iloc[0])
                num_ctx = 4096
            else:
                system, schema = design_b(len(part))
                user = f"Label these {len(part)} news articles.\n\n" + "\n\n".join(
                    f"[{k + 1}] " + article_block(row) for k, (_, row) in enumerate(part.iterrows()))
                num_ctx = 8192
            error = None
            try:
                content, stats = call(model, system, user, schema, num_ctx)
            except requests.RequestException as e:
                content, stats, error = "", {}, repr(e)
            stats["o200k_prompt_tokens"] = len(enc.encode(system)) + len(enc.encode(user))
            stats["o200k_output_tokens"] = len(enc.encode(content))
            rec = {"model": model, "design": design, "articles": [{"news_id": a} for a in part["news_id"]],
                   "raw": content, "error": error, **stats}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if g % 10 == 0 or g == len(groups) - 1:
                print(f"  call {g + 1}/{len(groups)}  {stats.get('wall_seconds', 0):.2f}s  "
                      f"in {stats.get('prompt_tokens', 0)} out {stats.get('output_tokens', 0)}", flush=True)


# ---------------------------------------------------------------------------------------------------- report
def strip_fence(raw):
    """Some cloud models wrap the JSON in a markdown code block although a JSON schema is sent."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


def valid(label):
    """True if the four new labels use only the allowed keys and values."""
    s = label.get("s")
    return (label.get("t") in TONES and label.get("k") in KINDS and label.get("h") in HEADLINES
            and isinstance(s, list) and all(x in SENSITIVE for x in s))


def parse(rec):
    """news_id -> label dict for one cached call, and the list of problems found (counted, not raised).
    Labels with keys or values outside the allowed lists are dropped and counted."""
    ids = [a["news_id"] for a in rec["articles"]]
    problems = ["fenced"] if (rec["raw"] or "").strip().startswith("```") else []
    try:
        obj = json.loads(strip_fence(rec["raw"]))
    except (ValueError, TypeError):
        return {}, problems + ["unparsable"]
    if rec["design"] == "A":
        return ({ids[0]: obj}, problems) if isinstance(obj, dict) and valid(obj) else \
               ({}, problems + ["invalid key or value"])
    items = obj.get("items", []) if isinstance(obj, dict) else []
    if len(items) != len(ids):
        return {}, problems + ["wrong item count"]
    labels = {}
    for k, item in enumerate(items):
        if item.get("i") != k + 1:
            problems.append("item numbers out of order")
        if isinstance(item, dict) and valid(item):
            labels[ids[k]] = item
        else:
            problems.append("invalid key or value")
    return labels, problems


def norm(name):
    return " ".join(name.lower().replace(".", "").replace(",", "").split())


def entity_scores(pred, truth):
    p, t = {norm(x) for x in pred if x.strip()}, {norm(x) for x in truth}
    exact = len(p & t)
    loose_p = sum(any(a in b or b in a for b in t) for a in p)
    loose_t = sum(any(a in b or b in a for b in p) for a in t)
    return len(p), len(t), exact, loose_p, loose_t


def sensitive_agreement(a, b, common):
    """Agreement on the sensitive-content sets: share of identical sets (two empty sets agree), mean Jaccard
    (two empty sets = 1), and per flag the share of articles where both say the same."""
    sa = [set(a[i].get("s", [])) for i in common]
    sb = [set(b[i].get("s", [])) for i in common]
    jac = [len(x & y) / len(x | y) if x | y else 1.0 for x, y in zip(sa, sb)]
    out = {"s_same_set": float(np.mean([x == y for x, y in zip(sa, sb)])), "s_jaccard": float(np.mean(jac))}
    for flag in SENSITIVE:
        out[f"s_{flag}_same"] = float(np.mean([(flag in x) == (flag in y) for x, y in zip(sa, sb)]))
    return out


def report(models, n):
    arts = check_articles(n).set_index("news_id")
    space = label_space()
    rows, labels_by = [], {}
    for model in models:
        for design in ["A", "B"]:
            recs = [r for r in read_cache(cache_path(model, design))
                    if any(a["news_id"] in arts.index for a in r["articles"])]
            if not recs:
                continue
            labels, problems = {}, {}
            for rec in recs:
                if rec.get("error"):
                    problems["call error"] = problems.get("call error", 0) + 1
                    continue
                got, found = parse(rec)
                for problem in found:
                    problems[problem] = problems.get(problem, 0) + 1
                labels.update({k: v for k, v in got.items() if k in arts.index})
            labels_by[(model, design)] = labels
            frame = pd.DataFrame(recs)
            n_art = sum(len(r["articles"]) for r in recs)
            row = {"model": model, "design": design, "calls": len(recs), "articles": n_art,
                   "labelled": len(labels), "problems": json.dumps(problems),
                   "wall_s_per_article": frame["wall_seconds"].sum() / n_art,
                   "wall_s_per_call_median": frame["wall_seconds"].median(),
                   "load_s_first_call": frame["load_seconds"].iloc[0],
                   "prompt_tokens_per_article_evaluated": frame["prompt_tokens"].sum() / n_art,
                   "output_tokens_per_article": frame["output_tokens"].sum() / n_art,
                   "output_tokens_per_s": frame["output_tokens"].sum() / max(frame["output_seconds"].sum(), 1e-9),
                   "o200k_prompt_tokens_per_article": frame["o200k_prompt_tokens"].sum() / n_art,
                   "o200k_output_tokens_per_article": frame["o200k_output_tokens"].sum() / n_art}
            row["hours_all_130379"] = row["wall_s_per_article"] * 130_379 / 3600
            row["thinking_chars_per_call"] = frame.get("thinking_chars", pd.Series([0])).fillna(0).mean()
            # cost at the model's own listed price, own token counts, no cache hits assumed (an upper bound)
            price_in, price_out = PRICES.get(model, (0.0, 0.0))
            row["usd_pilot"] = (frame["prompt_tokens"].sum() * price_in + frame["output_tokens"].sum() * price_out) / 1e6
            row["usd_per_1000_articles"] = row["usd_pilot"] / n_art * 1000
            row["usd_all_130379_peak"] = row["usd_per_1000_articles"] * 130.379
            # the same job at DeepSeek Flash prices, from o200k proxy counts (for local models)
            row["deepseek_usd_all_peak_proxy"] = 130_379 * (row["o200k_prompt_tokens_per_article"] * 0.30 +
                                                            row["o200k_output_tokens_per_article"] * 1.20) / 1e6
            if design == "A" and labels:
                ids = list(labels)
                truth_c, truth_s = arts.loc[ids, "category"], arts.loc[ids, "subcategory"]
                pred_c = pd.Series([labels[i].get("category") for i in ids], index=ids)
                pred_s = pd.Series([labels[i].get("subcategory") for i in ids], index=ids)
                row["category_acc"] = float((pred_c == truth_c).mean())
                row["subcategory_acc"] = float((pred_s == truth_s).mean())
                row["subcategory_parent_acc"] = float((pred_s.map(space["subcategory_parent"]) == truth_c).mean())
                row["category_acc_majority"] = float((truth_c == max(space["category_share"],
                                                                     key=space["category_share"].get)).mean())
                row["category_acc_random"] = float(sum(v ** 2 for v in space["category_share"].values()))
                row["subcategory_acc_random"] = float(sum(v ** 2 for v in space["subcategory_share"].values()))
                ent = np.array([entity_scores(labels[i].get("entities", []), json.loads(arts.loc[i, "entities"]))
                                for i in ids])
                has = ent[:, 1] > 0
                row["entity_articles_with_mind_entities"] = int(has.sum())
                row["entity_precision_exact"] = ent[has, 2].sum() / max(ent[has, 0].sum(), 1)
                row["entity_recall_exact"] = ent[has, 2].sum() / max(ent[has, 1].sum(), 1)
                row["entity_precision_loose"] = ent[has, 3].sum() / max(ent[has, 0].sum(), 1)
                row["entity_recall_loose"] = ent[has, 4].sum() / max(ent[has, 1].sum(), 1)
            for key, values in [("t", TONES), ("k", KINDS), ("h", HEADLINES)]:
                counts = pd.Series([labels[i].get(key) for i in labels]).value_counts(normalize=True)
                row[f"{key}_shares"] = json.dumps({v: round(float(counts.get(v, 0)), 3) for v in values})
            s_share = {v: round(float(np.mean([v in labels[i].get("s", []) for i in labels])), 3) for v in SENSITIVE}
            row["s_shares"] = json.dumps(s_share)
            rows.append(row)
    # agreement of design A and design B of the same model on the same articles
    agree = []
    for model in models:
        a, b = labels_by.get((model, "A")), labels_by.get((model, "B"))
        if not a or not b:
            continue
        common = sorted(set(a) & set(b))
        rec = {"model": model, "articles": len(common)}
        for key in ["t", "k", "h"]:
            rec[f"{key}_same"] = float(np.mean([a[i].get(key) == b[i].get(key) for i in common]))
        rec.update(sensitive_agreement(a, b, common))
        agree.append(rec)
    # agreement between models (design A labels)
    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            a, b = labels_by.get((m1, "A")), labels_by.get((m2, "A"))
            if a and b:
                common = sorted(set(a) & set(b))
                agree.append({"model": f"{m1} vs {m2} (A)", "articles": len(common),
                              **{f"{k}_same": float(np.mean([a[x].get(k) == b[x].get(k) for x in common]))
                                 for k in ["category", "subcategory", "t", "k", "h"]},
                              **sensitive_agreement(a, b, common)})
    table = pd.DataFrame(rows)
    stamp = f"n{n}"
    table.to_csv(OUT / f"pilot_report_{stamp}.csv", index=False)
    pd.DataFrame(agree).to_csv(OUT / f"pilot_agreement_{stamp}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 80):
        print(table.T.to_string())
        print()
        print(pd.DataFrame(agree).to_string(index=False))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "sample":
        sample()
    elif mode == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 300)
    elif mode == "report":
        report(sys.argv[2].split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 300)
    else:
        sys.exit(__doc__)
