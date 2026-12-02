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
                   LLM_RERANK_BASE=m1 reranks popularity's top K (cum_ctr, doc 04); suffix _on-m1.
    Other sample   LLM_RERANK_SAMPLE=val_new: 2,000 Nov 14 impressions with an empty history (doc 22 section 15,
                   npr.build_new_samples); cache names get the suffix _val-new, results go to results/val_new/,
                   and reports also evaluate and compare with M9 and the fine-tuned stack on the same impressions.
    Input ladder   (doc 22 section 18) prompt c0 = r3 with two fixes: an abbreviation-aware first sentence (at least
                   5 words, else the first 30 words) and "too few showings to tell" below 20 showings. Add-ons,
                   joined with "+" (e.g. c0+ent, c0+ent+abs):
                       ent   Wikidata entity names of every candidate and history article
                       abs   the full abstract of every candidate (up to 150 words) instead of the first sentence
                       log   the reader's clicks during the logged week strictly before the impression, with how
                             long before, most recent last (at most 20); the history field is labelled "before
                             this week, no dates"
                       h50   the last 50 history articles instead of 20 (doc 22 section 21)
                       prof  a line with the 10 most frequent category / subcategory pairs of the whole history
                       sc    the ranking is a list of {"candidate", "score"} pairs, most likely first, each with a
                             0-10 score; scores do not increase down the list (doc 22 section 22). By default reports
                             and fusion use the ranking; LLM_RERANK_SIGNAL=scores uses the scores instead (ties
                             broken by M9; in fusion tied scores share their mean rank) and adds the suffix _sc
                       score first format of sc, pilot only: a separate "scores" list in candidate order; the model
                             wrote it in ranking order instead, so the scores do not line up with the candidates
                       m9o   the candidates are shown in M9's order (its first choice first), not shuffled, and the
                             prompt says so (doc 22 section 23)
                       ex    before the reader, four real Nov 13 impressions of other readers as examples (doc 22
                             section 24): one per history group, chosen with seed 42 among Nov 13 impressions with
                             exactly 10 candidates and one click, of users not in the sample; each shown in the r3+log
                             format (history and in-week clicks at most 10 each) with its 10 candidates in a shuffled
                             order and the clicked one; the same four examples in every prompt
                       td    a first line with the weekday, date and clock time of the impression (from the MIND log;
                             doc 22 section 25). On val_llm every impression is a Thursday, so only the hour varies
    Cache         output/news/llm_rerank/<model>_<prompt>_k<K>.jsonl, one line per impression; a run only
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
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_eval as me                  # noqa: E402
import news_protocol as npr             # noqa: E402
from llm_labels import read_articles    # noqa: E402

OUT = me.ROOT / "output" / "news" / "llm_rerank"
M9_SCORES = me.ROOT / "output" / "news" / "stack_day" / "level2_noarticle" / "level3" / "mean_d14.npy"
# Base ranking whose top K the LLM reranks: day-split Nov 14 scores, same order as npr.load_val().
BASES = {"m9": (M9_SCORES, "sd_na_l3_mean", "M9 design (doc 19/20)"),
         "sdft": (me.ROOT / "output" / "news" / "stack_ft" / "day" / "add" / "level3" / "scores_d14.npy",
                  "sdft_add_l3_mean", "stack + fine-tuned MiniLM (doc 21)"),
         "m1": (None, "m1_cum_ctr", "M1 popularity (cum_ctr, doc 04)")}         # None: from the features
BASE = os.environ.get("LLM_RERANK_BASE", "m9")             # another base: set LLM_RERANK_BASE=sdft or m1
BASE_SCORES, BASE_NAME, BASE_NOTE = BASES[BASE]
BASE_TAG = "" if BASE == "m9" else f"_on-{BASE}"
SAMPLE = os.environ.get("LLM_RERANK_SAMPLE", "val_llm")    # another sample: set LLM_RERANK_SAMPLE=val_new
SAMPLE_TAG = "" if SAMPLE == "val_llm" else "_" + SAMPLE.replace("_", "-")
OLLAMA = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "deepseek-v4.1-flash:cloud"
MODEL = os.environ.get("LLM_RERANK_MODEL", DEFAULT_MODEL)  # another model: set LLM_RERANK_MODEL=<name>:cloud
THINK = os.environ.get("LLM_RERANK_THINK", "")             # reasoning: "" = off (default), "on", or a level ("low", ...)
THINK_TAG = "" if not THINK else ("_think" if THINK == "on" else f"_think-{THINK}")
SIGNAL = os.environ.get("LLM_RERANK_SIGNAL", "order")      # +score prompts: "order" (the ranking) or "scores"
assert SIGNAL in ("order", "scores"), SIGNAL
TAG = (("" if MODEL == DEFAULT_MODEL else "_" + MODEL.split(":")[0]) + THINK_TAG + BASE_TAG
       + ("_sc" if SIGNAL == "scores" else ""))                                                 # result-name suffix
PRICE = {"deepseek-v4.1-flash:cloud": (0.30, 1.20),       # $ per 1M input / output tokens, listed peak price
         "kimi-k3.1-pro:cloud": (2.00, 10.00),             # ollama.com/library/kimi-k3.1-pro, checked 2026-11-29
         "mimo-v2.6-pro:cloud": (0.435, 0.87),              # ollama.com/pricing, checked 2026-11-29
         "gemma4:31b-cloud": (0.14, 0.40)}                  # as news/llm_labels.py, checked 2026-11-28
SEED = 42
N_HISTORY = 20
THIN_SHOWS = 20          # c0: below this many showings no click rate is shown
ABSTRACT_WORDS = 150     # +abs: the abstract is cut after this many words (0.1% of val_llm candidates are longer)
N_LOG = 20               # +log: at most this many in-week clicks
N_HISTORY_LONG = 50      # +h50: the last 50 history articles instead of N_HISTORY (doc 22 section 21)
N_PROFILE = 10           # +prof: the most frequent subcategories of the whole history, when it is longer than shown
N_EX_LIST = 10           # +ex: at most this many history articles and in-week clicks per example (doc 22 section 24)
EX_DAY = np.datetime64("2019-11-13")
PILOT_PER_GROUP = 5
SYSTEM = ("You are a news recommendation expert for a news website. "
          "You always answer with JSON only.")


# ---------------------------------------------------------------------------------------------------- data
FEATURES = ["cum_clicks", "cum_shows", "age_hours", "cum_ctr"]


def load():
    """The sample's impressions (val_llm unless LLM_RERANK_SAMPLE is set), the base's scores on them (flat, same
    layout), their history groups and the doc 04 popularity features of the sample candidates (dict name -> flat
    array; cum_ctr is M1). Also feats["refs"]: the scores of every base, for the references in report and fusion."""
    train = me.load_impressions("train")
    vmask = npr.val_mask(train)
    val = npr.subset(train, vmask, "val")
    sample = npr.load_sample(SAMPLE)
    keep = np.isin(val.ids, sample.ids)
    slot = np.repeat(keep, val.sizes)
    assert np.array_equal(val.ids[keep], sample.ids)
    groups = npr.history_group(np.diff(sample.history_offsets))
    vslot = np.repeat(vmask, train.sizes)
    feats = {n: np.load(me.ROOT / "output" / "news" / "features" / f"{n}_train.npy")[vslot][slot] for n in FEATURES}
    refs = {}
    for path, name, _ in BASES.values():
        if path is None:
            scores = feats["cum_ctr"]
        else:
            full = np.load(path).astype(np.float64)
            assert len(full) == val.n_candidates
            scores = full[slot]
        assert len(scores) == sample.n_candidates
        refs[name] = scores
    feats["refs"] = refs
    feats["log"] = logged_clicks(train, sample)
    feats["train"], feats["sample_users"] = train, sample.users
    return sample, refs[BASE_NAME], groups, feats


def example_rows(train, sample_users):
    """+ex: the four example impressions (rows of train), one per history group: Nov 13, exactly 10 candidates,
    exactly one click, user not in the sample; chosen with SEED."""
    day = (train.times >= EX_DAY) & (train.times < EX_DAY + np.timedelta64(1, "D"))
    clicks = np.add.reduceat(train.labels, train.offsets[:-1])
    groups = npr.history_group(np.diff(train.history_offsets))
    ok = day & (train.sizes == 10) & (clicks == 1) & ~np.isin(train.users, sample_users)
    rng = np.random.default_rng(SEED)
    return [int(rng.choice(np.flatnonzero(ok & (groups == g)))) for g in npr.GROUPS]


EXAMPLES = {}


def example_block(feats):
    """+ex: the example text (the same for every prompt), built once per process."""
    if "text" in EXAMPLES:
        return EXAMPLES["text"]
    train = feats["train"]
    rows = example_rows(train, feats["sample_users"])
    sub = type("Rows", (), {"users": train.users[rows], "times": train.times[rows]})
    logs = logged_clicks(train, sub)
    ids = set()
    for r, log in zip(rows, logs):
        ids.update(me.news_key(n) for n in train.history_of(r)[-N_EX_LIST:])
        ids.update(me.news_key(n) for _, n in log[-N_EX_LIST:])
        ids.update(me.news_key(n) for n in train.candidates_of(r))
    articles = read_articles(ids)
    tf = {n: np.load(me.ROOT / "output" / "news" / "features" / f"{n}_train.npy") for n in FEATURES}
    lines = [f"First, {len(rows)} real examples of other readers of the site from an earlier day: what each was shown "
             "and which article they clicked.", ""]
    for e, (r, log) in enumerate(zip(rows, logs)):
        hist, log = train.history_of(r)[-N_EX_LIST:], log[-N_EX_LIST:]
        lines.append(f"Example {e + 1}")
        if len(hist):
            lines.append(f"Reading history of this reader from before this week (no dates; oldest first, at most "
                         f"{N_EX_LIST}):")
            lines += [f"- {article_line(articles.get(me.news_key(n)), 'r3', False)}" for n in hist]
        else:
            lines.append("This reader has no reading history from before this week.")
        if log:
            lines.append(f"Articles this reader clicked on the site during the last days (most recent last, at most "
                         f"{N_EX_LIST}):")
            lines += [f"- [{ago(dt)}] {article_line(articles.get(me.news_key(n)), 'r3', False)}" for dt, n in log]
        else:
            lines.append("This reader clicked nothing on the site during the last days.")
        base = train.offsets[r]
        shown = np.random.default_rng(SEED + int(train.ids[r])).permutation(train.sizes[r])
        cands, labels = train.candidates_of(r), train.labels_of(r)
        lines.append("Candidates:")
        lines += [f"[{j + 1}] {article_line(articles.get(me.news_key(cands[q])), 'r3', True)}"
                  + stats_line(tf["cum_clicks"][base + q], tf["cum_shows"][base + q], tf["age_hours"][base + q])
                  for j, q in enumerate(shown)]
        lines += [f"Clicked: [{int(np.flatnonzero(labels[shown] == 1)[0]) + 1}]", ""]
    lines += ["Now the reader to rank.", ""]
    EXAMPLES["text"] = lines
    return lines


def logged_clicks(train, sample):
    """+log (doc 22 section 18): per sample impression, the same user's clicks in train impressions (Nov 9-14) whose
    time is strictly before the impression's time, as (seconds before, news id) in time order (oldest first).
    The impression's own clicks are never included (same time, so not strictly before)."""
    hit = train.labels.astype(bool)
    users, times = np.repeat(train.users, train.sizes)[hit], np.repeat(train.times, train.sizes)[hit]
    news = train.candidates[hit]
    order = np.lexsort((times, users))
    users, times, news = users[order], times[order], news[order]
    out = []
    for u, t in zip(sample.users, sample.times):
        a, b = np.searchsorted(users, u, "left"), np.searchsorted(users, u, "right")
        keep = times[a:b] < t
        dt = (t - times[a:b][keep]).astype("timedelta64[s]").astype(np.int64)
        out.append(list(zip(dt.tolist(), news[a:b][keep].tolist())))
    return out


def ref_rows(data, scores, rows):
    return np.concatenate([scores[data.offsets[i]:data.offsets[i + 1]] for i in rows])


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


ABBREVIATION = re.compile(r"(?:[A-Za-z]\.){2,}|[A-Z][.!]|(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|Inc|Co|Corp|Ltd|No|vs|Vs|Gov|Sen|Rep|"
                          r"Gen|Lt|Col|Sgt|Capt|Mt|Ft|Ave|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.")


def first_sentence_clean(text, max_words=30, min_words=5):
    """c0: the first sentence, not ending after an abbreviation ("U.S.", "Dr.", "E!") and of at least min_words
    words; without such an end, the first max_words words."""
    words = (text or "").split()
    end = len(words)
    for j, w in enumerate(words):
        core = w.rstrip("\"'\u201d\u2019)")
        nxt = words[j + 1][:1] if j + 1 < len(words) else ""
        if (j + 1 >= min_words and core[-1:] in ".!?" and not ABBREVIATION.fullmatch(core)
                and (not nxt or nxt.isupper() or nxt in "\"'\u201c\u2018")):
            end = j + 1
            break
    out = words[:min(end, max_words)]
    return " ".join(out) + (" ..." if len(out) < len(words) and end > max_words else "")


def prompt_parts(prompt):
    """'c0+ent+abs' -> ('c0', {'ent', 'abs'}); r1-r3 -> (prompt, set()); 'r3+log' -> ('r3', {'log'}) (doc 22 section 19:
    the in-week clicks on the uncleaned r3, to separate the clicks from the cleanup)."""
    head, *extra = prompt.split("+")
    assert head in ("r1", "r2", "r3", "c0") and set(extra) <= {"ent", "abs", "log", "h50", "prof", "score", "sc", "m9o", "ex", "td"}, prompt
    assert head == "c0" or not extra or (head == "r3" and set(extra) <= {"log", "h50", "prof", "score", "sc", "m9o", "ex", "td"}), prompt
    return head, set(extra)


def entity_text(a):
    names = json.loads(a["entities"]) if a and a.get("entities") else []
    return f" (entities: {'; '.join(names)})" if names else ""


def article_line(a, prompt, with_abstract):
    head, extra = prompt_parts(prompt)
    title = a["title"] if a else "(unknown article)"
    if head == "r1" or not a:
        return title
    line = f"{title} [{a['category']} / {a['subcategory']}]"
    if head == "c0":
        if "ent" in extra:
            line += entity_text(a)
        if with_abstract and a["abstract"]:
            text = (" ".join(a["abstract"].split()[:ABSTRACT_WORDS]) if "abs" in extra
                    else first_sentence_clean(a["abstract"]))
            line += f" - {text}"
        return line
    if with_abstract and a["abstract"]:
        line += f" - {first_sentence(a['abstract'])}"
    return line


def profile_lines(full, articles, n_shown):
    """+prof: the N_PROFILE most frequent category / subcategory pairs of the whole history (unknown articles left out)."""
    pairs = pd.Series([(a["category"], a["subcategory"]) for a in (articles.get(me.news_key(n)) for n in full) if a])
    top = pairs.value_counts().head(N_PROFILE)
    text = "; ".join(f"{c} / {sc} {int(v)}" for (c, sc), v in top.items())
    return [f"Most frequent topics among all {len(full)} articles of this reader's history from before this week "
            f"(the list above shows only the last {n_shown}; clicks per topic, most first): {text}"]


def ago(seconds):
    if seconds < 3600:
        return f"{max(1, seconds // 60)} minutes earlier"
    if seconds < 48 * 3600:
        return f"{seconds // 3600} hours earlier"
    return f"{seconds // 86400} days earlier"


def stats_line(clicks, shows, age, clean=False):
    """r3: what the site knows about a candidate at impression time. clean (c0): no rate below THIN_SHOWS showings."""
    age_text = f"{age:.0f} hours" if age < 48 else f"{age / 24:.0f} days"
    if shows < 1:
        return f" (new: not shown to readers before; first seen {age_text} ago)"
    if clean and shows < THIN_SHOWS:
        return (f" (too few showings to tell: shown {shows:.0f} time{'s' if shows >= 2 else ''} so far; "
                f"first seen {age_text} ago)")
    return (f" (clicked {clicks:.0f} times in {shows:.0f} showings so far, {100 * clicks / shows:.1f}%; "
            f"first seen {age_text} ago)")


# ---------------------------------------------------------------------------------------------------- prompts
def build(data, i, m9, k, prompt, articles, feats):
    """Prompt and the shown order for impression i: returns (user text, shown positions within the impression)."""
    cands = data.candidates_of(i)
    base = data.offsets[i]
    top = top_k(m9[data.offsets[i]:data.offsets[i + 1]], k)
    rng = np.random.default_rng(SEED + int(data.ids[i]))
    head, extra = prompt_parts(prompt)
    perm = rng.permutation(len(top))                         # drawn always, so the generator's state is as before
    shown = top if "m9o" in extra else top[perm]
    n_hist = N_HISTORY_LONG if "h50" in extra else N_HISTORY
    full = data.history_of(i)
    hist = full[-n_hist:]
    prof = profile_lines(full, articles, n_hist) if "prof" in extra and len(full) > n_hist else []
    log = feats["log"][i][-N_LOG:] if "log" in extra else []
    lines = list(example_block(feats)) if "ex" in extra else []
    if "td" in extra:
        t = pd.Timestamp(data.times[i])
        lines += [f"The reader is on the site on {t.strftime('%A')}, {t.strftime('%B')} {t.day}, at "
                  f"{t.strftime('%H:%M')} (24-hour clock).", ""]
    if "log" in extra and (len(hist) or log):
        if len(hist):
            lines.append(f"Reading history of this reader from before this week (no dates; oldest first, at most "
                         f"{n_hist}):")
            lines += [f"- {article_line(articles.get(me.news_key(n)), prompt, False)}" for n in hist]
            lines += prof
        else:
            lines.append("This reader has no reading history from before this week.")
        if log:
            lines.append(f"Articles this reader clicked on the site during the last days (most recent last, at most "
                         f"{N_LOG}):")
            lines += [f"- [{ago(dt)}] {article_line(articles.get(me.news_key(n)), prompt, False)}" for dt, n in log]
        else:
            lines.append("This reader clicked nothing on the site during the last days.")
        task = "Rank the candidate articles below by how likely this reader is to click each one, most likely first."
    elif len(hist):
        lines.append(f"A reader recently clicked these news articles (oldest first, at most {n_hist}):")
        lines += [f"- {article_line(articles.get(me.news_key(n)), prompt, False)}" for n in hist]
        lines += prof
        task = "Rank the candidate articles below by how likely this reader is to click each one, most likely first."
    else:
        lines.append("This reader has no reading history on the site.")
        task = ("Rank the candidate articles below by how likely a typical reader of the site is to click each one "
                "right now, most likely first.")
    lines += ["", task, "", "Candidates:"]
    if "m9o" in extra:
        lines[-1] = ("Candidates, in the order the site's current recommender ranks them for this reader (its first "
                     "choice first):")
    lines += [f"[{j + 1}] {article_line(articles.get(me.news_key(cands[p])), prompt, True)}"
              + (stats_line(feats["cum_clicks"][base + p], feats["cum_shows"][base + p], feats["age_hours"][base + p],
                            clean=head == "c0")
                 if head in ("r3", "c0") else "")
              for j, p in enumerate(shown)]
    if "score" in extra:
        n = len(shown)
        lines += ["", f'Answer with this JSON object only: {{"ranking": [...], "scores": [...]}}. "ranking" is a list '
                      f"of all {n} candidate numbers (1 to {n}), each exactly once, most likely click first. "
                      f'"scores" is a list of {n} whole numbers from 0 to 10, one per candidate in candidate order '
                      f"([1] first): how likely this reader is to click it (0 = very unlikely, 10 = very likely). "
                      f"Give the same score to candidates you cannot tell apart."]
    elif "sc" in extra:
        n = len(shown)
        lines += ["", f'Answer with this JSON object only: {{"ranking": [{{"candidate": ..., "score": ...}}, ...]}}, '
                      f"all {n} candidates (numbers 1 to {n}), each exactly once, most likely click first, each with a "
                      f"score: a whole number from 0 to 10 for how likely this reader is to click it (0 = very "
                      f"unlikely, 10 = very likely). Scores do not increase down the list. Give the same score to "
                      f"candidates you cannot tell apart."]
    else:
        lines += ["", f'Answer with this JSON object only: {{"ranking": [...]}}, a list of all {len(shown)} candidate '
                      f"numbers (1 to {len(shown)}), each exactly once, most likely click first."]
    return "\n".join(lines), shown


def schema(n, scores=False):
    """scores: False (ranking only), True (+score: a separate "scores" list) or "sc" (pairs in the ranking)."""
    if scores == "sc":
        item = {"type": "object", "required": ["candidate", "score"],
                "properties": {"candidate": {"type": "integer", "minimum": 1, "maximum": n},
                               "score": {"type": "integer", "minimum": 0, "maximum": 10}}}
        return {"type": "object", "required": ["ranking"],
                "properties": {"ranking": {"type": "array", "minItems": n, "maxItems": n, "items": item}}}
    s = {"type": "object", "required": ["ranking"],
         "properties": {"ranking": {"type": "array", "minItems": n, "maxItems": n,
                                    "items": {"type": "integer", "minimum": 1, "maximum": n}}}}
    if scores:
        s["required"].append("scores")
        s["properties"]["scores"] = {"type": "array", "minItems": n, "maxItems": n,
                                     "items": {"type": "integer", "minimum": 0, "maximum": 10}}
    return s


def call(user, n, scores=False):
    think = False if not THINK else (True if THINK == "on" else THINK)
    payload = {"model": MODEL, "stream": False, "format": schema(n, scores), "think": think, "keep_alive": "30m",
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
    salvaged = False
    try:
        ranking = json.loads(text)["ranking"]
        ranking = [int(x["candidate"]) if isinstance(x, dict) else int(x) for x in ranking]   # +sc: pairs
    except (ValueError, KeyError, TypeError):
        # Long lists (K = 50, doc 22 section 15): the answer is sometimes complete but broken JSON (a missing "]").
        # Take the numbers after "ranking"; status "salvaged". No such answer occurred before section 15.
        m = re.search(r'"ranking"\s*:\s*\[?([\d,\s]*)', text)
        if not m or not re.findall(r"\d+", m.group(1)):
            return list(range(n)), "unreadable"
        ranking, salvaged = [int(x) for x in re.findall(r"\d+", m.group(1))], True
    seen, order = set(), []
    for x in ranking:
        if 1 <= x <= n and x - 1 not in seen:
            seen.add(x - 1)
            order.append(x - 1)
    status = "salvaged" if salvaged else ("ok" if len(order) == n and len(ranking) == n else "repaired")
    order += [j for j in range(n) if j not in seen]
    return order, status


def parse_scores(raw, n):
    """+score / +sc answers -> (n scores in shown order, status). Status "ok"; "repaired" if a score is missing or
    outside 0-10 (+score: cut / padded with 5; +sc: a missing candidate gets the lowest score given; clipped);
    "missing" if there are no readable scores (all 5, so that with SIGNAL=scores M9's order decides)."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    try:
        answer = json.loads(text)
        if "scores" not in answer:                                          # +sc: pairs in the ranking
            given = {}
            for x in answer["ranking"]:
                c = int(x["candidate"])
                if 1 <= c <= n and c not in given:
                    given[c] = float(x["score"])
            if not given:
                return [5.0] * n, "missing"
            ok = len(given) == n and all(0 <= v <= 10 for v in given.values())
            low = min(given.values())
            return [min(10.0, max(0.0, given.get(c, low))) for c in range(1, n + 1)], "ok" if ok else "repaired"
        scores = [float(x) for x in answer["scores"]]
    except (ValueError, KeyError, TypeError, AttributeError):
        return [5.0] * n, "missing"
    ok = len(scores) == n and all(0 <= x <= 10 for x in scores)
    scores = [min(10.0, max(0.0, x)) for x in scores[:n]] + [5.0] * max(0, n - len(scores))
    return scores, "ok" if ok else "repaired"


# ---------------------------------------------------------------------------------------------------- runs
def cache_path(prompt, k):
    return OUT / f"{MODEL.replace(':', '_')}_{prompt}_k{k}{THINK_TAG}{BASE_TAG}{SAMPLE_TAG}.jsonl"


def read_cache(path):
    """Cached answers by impression id. Answers stored as "unreadable" are parsed again in memory (the file is not
    changed), so a later parser fix applies to them; the status then shows what the parser did. A failed call
    ("error") is retried by the next run, which appends a new line; the last line of an impression counts."""
    cache = {} if not path.exists() else {r["impression_id"]: r for r in map(json.loads, path.open(encoding="utf-8"))}
    for r in cache.values():
        if r["status"] == "unreadable" and r.get("raw"):
            r["order"], r["status"] = parse(r["raw"], len(r["shown"]))
    if SIGNAL == "scores":
        for r in cache.values():
            assert "scores" in r, "LLM_RERANK_SIGNAL=scores needs a +score prompt"
    return cache


def llm_sequence(rec, m9_rank_shown):
    """Shown indices, best first: the LLM ranking, or (SIGNAL=scores) the scores with ties broken by M9."""
    if SIGNAL == "order":
        return rec["order"]
    return list(np.lexsort((m9_rank_shown, -np.array(rec["scores"]))))


def llm_rank(rec):
    """Rank of each shown candidate, 0 = best: from the ranking, or (SIGNAL=scores) from the scores, tied scores
    sharing their mean rank so that M9 decides between them in fusion."""
    n = len(rec["shown"])
    if SIGNAL == "order":
        rank = np.empty(n)
        rank[np.array(rec["order"])] = np.arange(n)
        return rank
    return rankdata(-np.array(rec["scores"]), method="average") - 1


def pilot_rows(groups):
    if SAMPLE != "val_llm":                                  # one history group only: the first 20 impressions
        return np.arange(4 * PILOT_PER_GROUP)
    return np.concatenate([np.flatnonzero(groups == g)[:PILOT_PER_GROUP] for g in npr.GROUPS])


def needed_articles(data, rows, log=None):
    ids = set()
    for i in rows:
        if log is not None:
            ids.update(me.news_key(n) for _, n in log[i][-N_LOG:])
        ids.update(me.news_key(n) for n in data.history_of(i))         # whole history (+prof needs it)
        ids.update(me.news_key(n) for n in data.candidates_of(i))
    return ids


def run(prompt, k, rows, data, m9, feats):
    OUT.mkdir(parents=True, exist_ok=True)
    path = cache_path(prompt, k)
    done = read_cache(path)
    todo = [i for i in rows if int(data.ids[i]) not in done or done[int(data.ids[i])]["status"] == "error"]   # errors: retried, appended
    print(f"{MODEL} {prompt} K={k}: {len(todo)} of {len(rows)} impressions to call -> {path.name}", flush=True)
    if not todo:
        return
    articles = read_articles(needed_articles(data, todo, feats["log"]))
    with path.open("a", encoding="utf-8") as f:
        for c, i in enumerate(todo):
            user, shown = build(data, i, m9, k, prompt, articles, feats)
            error = None
            extra = prompt_parts(prompt)[1]
            with_scores = "sc" if "sc" in extra else ("score" in extra)
            try:
                raw, stats = call(user, len(shown), with_scores)
            except requests.RequestException as e:
                raw, stats, error = "", {}, repr(e)
            order, status = parse(raw, len(shown))
            rec = {"impression_id": int(data.ids[i]), "model": MODEL, "prompt": prompt, "k": k,
                   "shown": [int(p) for p in shown], "raw": raw, "order": order,
                   "status": status if error is None else "error", "error": error, **stats}
            if with_scores:
                rec["scores"], rec["score_status"] = parse_scores(raw, len(shown))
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
        for r, j in enumerate(llm_sequence(rec, -new[shown])):
            new[shown[j]] = top_floor + (len(shown) - r) / (len(shown) + 1)   # LLM order, still above the rest
        parts.append(new)
    return np.concatenate(parts)


def report(prompt, k, rows=None, tag=None):
    data, m9, groups, feats = load()
    cache = read_cache(cache_path(prompt, k))
    rows = np.array([i for i in range(data.n_impressions) if int(data.ids[i]) in cache]) if rows is None else rows
    rows = np.sort(rows)                                   # file order, as npr.subset keeps it
    sub = npr.subset(data, np.isin(np.arange(data.n_impressions), rows), f"{SAMPLE}{tag or ''}")
    m9_sub = np.concatenate([m9[data.offsets[i]:data.offsets[i + 1]] for i in rows])
    m1_sub = np.concatenate([feats["cum_ctr"][data.offsets[i]:data.offsets[i + 1]] for i in rows])
    llm_sub = reranked_scores(data, m9, cache, rows)
    name = f"llm_{prompt}_k{k}{TAG}"
    stats = pd.DataFrame([cache[int(data.ids[i])] for i in rows])
    print(f"{len(rows)} impressions; answers: {stats['status'].value_counts().to_dict()}")
    if "scores" in stats:
        distinct = stats["scores"].map(lambda s: len(set(s)))
        def agreement(r):                    # Spearman correlation of the scores with the ranking (1 = same order)
            if len(set(r["scores"])) < 2:
                return np.nan
            place = np.empty(len(r["order"]))
            place[np.array(r["order"])] = np.arange(len(r["order"]))       # 0 = ranked first
            return spearmanr(r["scores"], -place)[0]
        agree = stats.apply(agreement, axis=1)
        def monotone(r):                     # scores do not increase down the ranking
            s = np.array(r["scores"])[np.array(r["order"])]
            return bool(np.all(np.diff(s) <= 0))
        print(f"scores not increasing down the ranking in {stats.apply(monotone, axis=1).mean():.1%} of impressions")
        print(f"scores: {stats['score_status'].value_counts().to_dict()}; distinct values per impression: mean "
              f"{distinct.mean():.2f}, all equal in {(distinct == 1).mean():.1%}; correlation of scores with the "
              f"ranking (mean over impressions with more than one value): {agree.mean():.3f}")
    res = {"m1": me.evaluate(sub, m1_sub, name="m1_cum_ctr", notes="M1 popularity on the sample"),
           "m9": me.evaluate(sub, m9_sub, name=BASE_NAME, notes=f"{BASE_NOTE} on the sample"),
           **{n: me.evaluate(sub, ref_rows(data, feats["refs"][n], rows), name=n, notes=f"{note} on the sample")
              for _, n, note in BASES.values() if SAMPLE != "val_llm" and n not in (BASE_NAME, "m1_cum_ctr")},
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
        others = [BASE_NAME, "m1_cum_ctr"] + (["sd_na_l3_mean"] if BASE != "m9" else [])
        others += [n for _, n, _ in BASES.values() if SAMPLE != "val_llm"]
        for other in dict.fromkeys(others):                    # each once, in order
            for metric in ("AUC", "nDCG@10"):
                c = npr.compare(SAMPLE, name, other, metric)
                c.to_csv(OUT / f"compare_{name}{SAMPLE_TAG}_vs_{other}_{metric.replace('@', '')}.csv", index=False)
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
        mix = (1 - w) * m9_rank[shown] + w * llm_rank(rec)                # LLM rank of each shown candidate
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
    assert len(cache) == data.n_impressions, f"fusion needs every {SAMPLE} impression answered"
    half = np.random.default_rng(FUSION_SEED).permutation(data.n_impressions) % 2   # 0 = A (choose), 1 = B (report)
    out = {}
    for h, label in ((0, "A"), (1, "B")):
        rows = np.flatnonzero(half == h)
        sub = npr.subset(data, half == h, f"{SAMPLE}_half{label}")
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
    me.evaluate(b["sub"], b["m9"], name=BASE_NAME, notes=f"{BASE_NOTE}, half B of {SAMPLE}")
    for _, n, note in BASES.values():                          # the other bases on the same half B (val_new)
        if SAMPLE != "val_llm" and n != BASE_NAME:
            me.evaluate(b["sub"], ref_rows(data, feats["refs"][n], b["rows"]), name=n, notes=f"{note}, half B of {SAMPLE}")
    me.evaluate(b["sub"], fused_scores(data, m9, cache, b["rows"], w_best), name=name,
                notes=f"rank fusion with {BASE_NAME}, w = {w_best} chosen on half A")
    me.evaluate(b["sub"], fused_scores(data, m9, cache, b["rows"], 1.0), name=f"llm_{prompt}_k{k}{TAG}",
                notes=f"LLM order alone on the top K of {BASE_NAME}, half B")
    print("half B grid (for the record, not for choosing)\n" + b["grid"].to_string(float_format="%.4f"))
    pairs = [(BASE_NAME, BASE)] + ([("sd_na_l3_mean", "m9")] if BASE != "m9" else [])
    pairs += [(n, key) for key, (_, n, _) in BASES.items() if SAMPLE != "val_llm" and n != BASE_NAME]
    for other, short in dict.fromkeys(pairs):
        for metric in ("AUC", "nDCG@10"):
            c = npr.compare(b["sub"].split, name, other, metric)
            c.to_csv(OUT / f"compare_{name}{SAMPLE_TAG}_halfB_vs_{short}_{metric.replace('@', '')}.csv", index=False)
    info = {"prompt": prompt, "k": k, "w_chosen_on_A": w_best, "seed": FUSION_SEED,
            "grid_A": grid_a.to_dict(), "grid_B": b["grid"].to_dict()}
    (OUT / f"fusion_{prompt}_k{k}{TAG}{SAMPLE_TAG}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    prompt = sys.argv[2] if len(sys.argv) > 2 else "r1"
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    if cmd == "show":
        data, m9, groups, feats = load()
        rows = pilot_rows(groups)
        print(build(data, rows[0], m9, k, prompt, read_articles(needed_articles(data, rows[:1], feats["log"])), feats)[0])
        print("\n---- history > 10 ----\n" if SAMPLE == "val_llm" else "\n---- last pilot impression ----\n")
        print(build(data, rows[-1], m9, k, prompt, read_articles(needed_articles(data, rows[-1:], feats["log"])), feats)[0])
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
