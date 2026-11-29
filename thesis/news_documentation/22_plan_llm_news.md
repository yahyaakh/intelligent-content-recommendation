# 22. Plan: LLM methods on MIND (draft)

**Date:** 2026-11-28 · **Status:** draft, nothing run · **Builds on:** doc 05 (N3–N5, N8, N9), doc 06 (LLM samples), pre-registration §3 row M10+ (LLM methods left out of the final test, to get their own pre-registration)

## 1. Starting point

- **The reference is much stronger than in the movie study.** The no-article stack M9 has val AUC 0.7007 and dev AUC 0.6970 (doc 20); the neural model M8 has 0.6996 on val. In the movie study, the LLM rerankers were compared with Hybrid E and stayed below it (−0.008 to −0.014 on the final test, movie doc 36).
- **Article text is already used well.** MiniLM vectors enter M2–M9, and fine-tuning MiniLM is under way (doc 21). MIND itself gives a category, a subcategory and Wikidata entities for every article.
- **What MIND gives the LLM for free:** every impression is a real candidate list (mean about 40 candidates, up to 290), and the new users are real (history groups 0 / 1–3 / 4–10 / >10).
- **Fixed samples (doc 06, seed 42):**

  | Sample | Impressions | Candidate slots | Lists ≤ 10 | 11–30 | > 30 |
  |---|---|---|---|---|---|
  | `val_llm` (Nov 14) | 2,000 (500 per group) | 78,490 | 476 | 666 | 858 |
  | `dev_llm` (Nov 15) | 10,000 (2,500 per group) | 359,139 | 2,707 | 3,451 | 3,842 |

- **Expectation, from the movie study:** an LLM alone will not beat M9. The open questions are where it adds something: fused with M9, for short lists, for empty histories, for never-seen articles, and for constraints, which no click model can handle.

## 2. Research questions

| # | Question | Experiment |
|---|---|---|
| Q1 | Are LLM article labels correct, and do they say anything MIND's own metadata does not? | L1 |
| Q2 | Do LLM labels improve the best model? | L2 |
| Q3 | Can an LLM rerank an impression, alone or fused with M9? By list length and history group | L3 |
| Q4 | Can an LLM handle typed constraints ("no politics", "nothing sad")? At what accuracy cost? | L4 |
| Q5 | What do the LLM methods cost, and how long do they take? | L5 |

Free generation (N6) is left out: an LLM cannot know articles published after its training, and the thesis says this as a property of news.

## 3. Experiments

### L1 — Article labels and how they are verified (N4)

**Labels** (code: `news/llm_labels.py`; temperature 0; JSON schema with fixed values)
- **Labels MIND does not have,** the reason for labelling:
  - tone `t`: pos / neu / neg;
  - sensitive content `s`: violence, death, crime, disaster, politics, sex (any number);
  - kind `k`: news / feature / opinion / service / celebrity;
  - headline style `h`: info / bait / list / question.
- **Labels MIND has, predicted blind for the check only** (design A):
  - category (18);
  - subcategory (293);
  - up to 5 entities.
- **Two designs:**
  - A: one article per call, all labels;
  - B: 25 articles per call, the four new labels only, as short codes. B is the design for all articles.

**Models** (chosen 2026-11-28):
- **Hosted, through Ollama cloud:**
  - deepseek-v4.1-flash, run off-peak, since peak only changes the price;
  - mimo-v2.6-flash;
  - gemma4 (cloud);
  - glm-5.3-flash;
  - minimax-m3.1-flash.
- **Local, as a free reference:** gemma4:e4b.

**What the literature says about checking LLM labels:**
- **LLM labels must be checked against human labels for each task;** quality varies by task and prompt (Pangakis et al. 2023; Törnberg 2024).
- **Agreement between LLMs is not a check.** In Said & Villaneau (2026), a Dawid–Skene consensus of several LLMs estimated one model's valence accuracy at 90.7%, against 71.0% on an expert gold set, because the models share errors. Agreement between models is therefore reported only as a description.
- **Repeated runs and small prompt changes can change labels** (Reiss 2023), so stability is measured too.
- **Batching:** 25 items and several variables per call cut cost by more than 80%, with accuracy within 2% of one item per call (Pipal et al. 2026). Batching and order can still matter for some models (Zendel et al.), so design B is checked against design A.
- **Downstream use:** errors in LLM labels bias later estimates even at high accuracy. A gold sample can correct this (design-based supervised learning, Egami et al. 2023). That matters if the labels are used in analyses, not if they are only ranking features.

**Checks, in order of strength:**

| # | Check | Ground truth | Labels | Measure |
|---|---|---|---|---|
| V1 | **Hand-labelled gold set** | 300 articles from the check set labelled by hand **before** any model output is seen: articles 1–100 as the codebook set (definitions may be refined on them), 101–300 as the test set (no change after seeing them) | t, s, k, h | accuracy, macro F1 and Cohen's κ per label, with bootstrap 95% intervals; models compared pairwise on the same articles (McNemar) |
| V2 | **MIND's own metadata** | MIND category, subcategory, entities (2,000 check articles) | category, subcategory, entities (design A) | accuracy against majority-class and random baselines; entity precision and recall, exact and loose |
| V3 | **Known groups in MIND** | MIND subcategories that imply a label: `newscrime` → crime, `newspolitics` → politics, `newsopinion` → opinion, `weathertopstories` / `recipes` / `tipsandtricks` / `traveltips` / `shop-*` → service, `*celebrity*` / `lifestyleroyals` → celebrity | s, k (design B) | share of the label inside the group vs outside (recall and lift); no hand labels needed |
| V4 | **External human-labelled benchmarks** (optional; needs two downloads) | SemEval-2007 Task 14 "Affective Text" (1,250 news headlines, valence by 6 annotators); Webis Clickbait Corpus 2017 (news posts, clickbait by 5 annotators) | t, h | accuracy / F1 on 500 items each |
| V5 | **Stability** | none | all | (a) A vs B on the same articles (does batching change labels?); (b) design B with the article order reversed (position effect); (c) the same run repeated once (test–retest) |
| V6 | **Agreement between models** (description only, see above) | none | all | Fleiss κ / Krippendorff α over the models |
| V7 | **Usefulness** (before L2) | clicks on Nov 9–13 | t, s, k, h | does a label explain the click rate of an article beyond its subcategory (regression with subcategory fixed effects)? |

**Human ceiling.**
- **The problem:** a single annotator gives no measure of how hard the labels are. Tone and clickbait are known to be ambiguous even for humans; agreement on sentiment between human raters can be only fair.
- **The plan:** if a second person can label 100 of the 300 articles, human–human κ is the ceiling to compare the models with.
- **The full test is out of reach:** the alt-test of Calderon et al. (2025), which decides whether an LLM can replace humans, needs at least three human annotators per item.

**Choice of model, fixed before the pilot:**
- **The winner is** the model with the highest mean macro F1 over t, s, k, h on the V1 test set (design B).
- **Conditions:**
  - under 1% unusable answers;
  - design B within 3 points of design A in V1 macro F1;
  - cost for all articles under $10.
- **Tie rule:** when the difference to the best model is not significant (paired bootstrap), the cheaper model wins.
- **Report:** V2–V7 are reported for every model.

**Scope:**
- **Pilot:** the first 300 check articles; design A and design B; every model.
- **Then:** design B for the sample candidates (4,976 articles).
- **All articles (130,379)** only if V7 and L2 justify it.

**Ground truth for L4:** the V1 sensitive-content labels.

### L2 — LLM labels as features (N3)

- **New inputs:**
  - match between the candidate's labels and the label distribution of the user's history (tone, kind, sensitive);
  - the label share among the candidates in the impression.
- **Where:** as new level-2 inputs of the stack, with the same day split and seeds as doc 19.
- **Adoption rule:** as in the movie study, adopt only with ≥ +0.005 val AUC; otherwise report as "no gain".
- **Cost condition:** this needs labels for every candidate on Nov 9–15 and Nov 16–22 (all about 130,000 articles). So L2 runs only if L1 shows the labels carry information beyond MIND's category, subcategory and entities, for example if tone or kind is not predicted by subcategory.
- **Prior:** in the movie study, LLM labels added about 0 to the learned ranker (movie docs 15, 16).

### L3 — LLM reranking (N5, TDK question F2)

- **What is reranked:** M9's top K of the impression, K = 10 and K = 20. The rest keeps M9's order below them. This answers the TDK question on shorter lists directly; lists ≤ K are reranked whole.
- **Prompts:**

  | Version | User side | Candidate side |
  |---|---|---|
  | r1 | titles of the last 20 history clicks | titles |
  | r2 | as r1 + category/subcategory | + category/subcategory + first sentence of the abstract |
  | r3 | as r2 | + click rate so far, article age (as movie p5) |

- **Empty histories:** the LLM sees no user, so the question becomes "which of these is the most clickable right now?". This is where M8 and M9 lose to popularity (doc 20, H9); the LLM is compared with M1 there.
- **Fusion:** a weighted rank fusion of the LLM order and M9, with the weight chosen on one half of `val_llm` and checked on the other half.
- **Order of runs:**
  1. 20-impression pilot: tokens, cost, parse failures;
  2. r1–r3 at K = 10 on `val_llm`;
  3. the best prompt at K = 20;
  4. one second model and one run with reasoning, for the best setting only.
- **Metrics:** AUC, MRR and nDCG@5/10 of the whole impression, per history group and per list length; paired Wilcoxon against M9 and M1 on the same impressions.

### L4 — Typed constraints (N8)

- **Requests:** 50 typed requests written before testing (topic: "only sports"; avoidance: "no politics", "nothing violent or sad"; kind: "no gossip").
- **Methods:**
  - the LLM parses each request into a filter on the L1 labels, and the filter is applied as a hard constraint to M9's ranking;
  - baseline: a rule on MIND's category plus keywords (as the old movie rule).
- **Metrics:**
  - constraint satisfaction on the hand-labelled articles (precision and recall of removed articles);
  - parse accuracy of the requests;
  - the accuracy cost (nDCG@10 of M9 before and after the filter, on `val_llm`).

### L5 — Cost and latency (N9)

- **Per method:** tokens, dollars and seconds per article (L1), per impression (L3) and per request (L4).
- **Compared with:** M9's scoring cost (dev: 376,471 impressions in 5.4 minutes, doc 20).

## 4. Protocol

- **All choices on `val_llm` only:** prompt, K, model, fusion weight and constraint rules.
- **One new pre-registration**, frozen and committed before any LLM call on dev. It lists the chosen methods and hypotheses (for example: fusion > M9; LLM ≥ M1 for empty histories; LLM filter > rule filter in satisfaction). It is scored once on `dev_llm` and reported as a separate test after doc 20.
- **Caveat to state:** M9's and M1's dev scores are already known (doc 20). The LLM outputs on dev are not, so the test of the LLM methods is still fresh; the reference numbers on `dev_llm` are computed from the stored dev scores.
- **Caches:** one JSONL cache per model and prompt; runs never overwrite earlier outputs (as the movie code).
- **Memorisation:** MIND articles (2019) may be in an LLM's training data. A model may know the article, but it cannot know the clicks. For empty histories, check whether answers follow known headline popularity by comparing with M1.

## 5. Cost of the labels (checked 2026-11-28; the pilot replaces the assumptions)

**Measured inputs:**
- **Articles:** 130,379 unique articles in train + dev + test.
- **Text per article** (title, abstract and entity labels, o200k tokenizer as a proxy): mean 76 tokens, p50 62, p99 162.
- **MIND's subcategory list:** 1,127 tokens.
- **Distinct candidates in the samples:** `val_llm` + `dev_llm` have 4,976 distinct candidate articles, and 21,333 with the history articles.
- **Movie run as the reference:** DeepSeek Flash prompt v5 took 1,561 input and 94 output tokens per film (1,957 films; recomputed at peak prices: $1.14, the same as doc 14).

**Prices (per 1M tokens, DeepSeek's page and Ollama's page, 2026-11-28):**
- **DeepSeek Flash:** input $0.30, cached input $0.006, output $1.20 at peak.
- **Off-peak is half price:** DeepSeek's peak is weekdays 01:00–04:00 and 06:00–10:00 UTC. Ollama states its own window: "outside 12:00 and 18:00 UTC on weekdays".
- **Ollama cloud:** charges the same per-token prices. Ollama Pro includes $60 of credit per month.

**Three designs:**

| Design | All 130,379 articles (peak / off-peak) | 4,976 sample candidates |
|---|---|---|
| A: one article per call, full schema including the subcategory list (the movie design) | $75.91 / $37.96 | $2.90 / $1.45 |
| A with the fixed prompt as a cache hit | $19.18 / $9.59 | $0.73 / $0.37 |
| **B: only the labels MIND lacks (tone, sensitive content, kind), 25 articles per call, short codes as output** | **$7.74 / $3.87** | $0.30 / $0.15 |

**Why B is the plan:**
- **Most of design A's cost is the subcategory list,** repeated in every call (1,127 of about 1,560 input tokens), plus the output.
- **MIND already gives category, subcategory and entities.** The LLM only needs to predict them for the **check** (L1), on a fixed sample of 2,000 articles with design A: $1.16 at peak.
- **Every other article gets design B.**
- **Output tokens are the largest remaining cost** (4× the input price), so the output uses short codes (for example `{"id":17,"t":"neg","s":["crime"],"k":"brk"}`).

**Local alternative (gemma4:e4b, installed):**
- **No API cost.** But at the movie speed (1,957 films in about 1 h), all articles with design A take about 67 h; design B should take a fraction of that (to measure).
- **It holds the GPU and RAM** that the neural models need.
- **Its labels were worse in the movie study:** theme precision 0.625 vs 0.673 and mood 0.692 vs 0.767 against the Tag Genome, movie doc 14.
- **Use:** as a second labeller for the check, not as the main one.

**Free non-LLM baseline:**
- **What:** a zero-shot NLI classifier (BART-MNLI) for tone and sensitive content, run locally. The TDK abstract names a BART classification baseline.
- **Purpose:** it shows what the LLM adds over a classical classifier.

**Other jobs (DeepSeek Flash, peak):**

| Job | Scale | Estimate |
|---|---|---|
| L3, one prompt, K = 10 | 2,000 calls on val | about $1 |
| L3 final, `dev_llm` | 10,000 calls per method | about $5–7 per method |
| L4 | 50 requests | under $0.10 |

These come from the movie runs and are replaced after the 20-impression pilot.

## 6. Code

- `news/llm_labels.py`: L1 labels, cache, check against MIND.
- `news/llm_rerank.py`: L3 prompts r1–r3, top-K from M9's stored val scores, cache, parse, fusion.
- `news/llm_constraints.py`: L4.
- **Reuse from the movie code:**
  - `src/llm_enricher.py`: providers and the JSON-schema call;
  - `src/llm_rerank_experiment.py`: `call_model`, `parse_ranking`, retries;
  - `news/news_protocol.py`: `load_sample`, `compare`.
- **Needs M9's score on `val_llm`:** the stack's Nov 14 scores come from the day split (doc 19), so the top K is taken from out-of-day level-2 scores, not in-sample ones.

## 7. Open decisions

1. **Model and budget.** Recommendation: DeepSeek V4.1 Flash as the main model (best value in the movie study; key in `.env`), plus one second model for robustness (a free Groq model or an Ollama cloud model).
2. **Scope.** Recommendation: L1 (samples) + L3 + L5 first. Then L4, with L2 only if L1 shows new information.
3. **Labels for all articles:** design B, about $4–8 (§5), or only the sampled ones. Recommendation: the 2,000-article check and the sample candidates first; label all articles with design B only if L2 goes ahead.

## 8. References for the label checks

- Calderon, Reichart, Dror (2025). The Alternative Annotator Test for LLM-as-a-Judge. https://scispace.com/papers/the-alternative-annotator-test-for-llm-as-a-judge-how-to-7h5kqtbfl1i2
- Egami, Hinck, Stewart, Wei (2023). Using LLM annotations for valid downstream statistical inference (DSL). https://scispace.com/papers/using-large-language-model-annotations-for-valid-downstream-23danxs9
- Pangakis, Wolken, Fasching (2023). Automated annotation with generative AI requires validation. https://scispace.com/papers/automated-annotation-with-generative-ai-requires-validation-2sjzqbss
- Pipal, Vogel, Wack (2026). Researchers waste 80% of LLM annotation costs by classifying one text at a time. https://scispace.com/papers/researchers-waste-80-of-llm-annotation-costs-by-classifying-lwvjvd86xzwg
- Potthast et al. (2018). Crowdsourcing a large corpus of clickbait on Twitter (Webis-Clickbait-17). https://scispace.com/papers/crowdsourcing-a-large-corpus-of-clickbait-on-twitter-34n7dgifsr
- Reiss (2023). Testing the reliability of ChatGPT for text annotation and classification. https://scispace.com/papers/testing-the-reliability-of-chatgpt-for-text-annotation-and-gelnj4ho
- Said, Villaneau (2026). Multi-source emotion annotation: when LLM consensus diverges from human judgment. https://scispace.com/papers/multi-source-emotion-annotation-in-childrens-language-when-haikd4adk1ua
- Strapparava, Mihalcea (2007). SemEval-2007 Task 14: Affective Text. https://scispace.com/papers/semeval-2007-task-14-affective-text-2zpbh8hohg
- Törnberg (2024). Best practices for text annotation with large language models. https://scispace.com/papers/best-practices-for-text-annotation-with-large-language-4lc4xpiam4
- Zendel, Culpepper, Scholer. Enhancing human annotation: LLMs and efficient batch processing. https://scispace.com/papers/enhancing-human-annotation-leveraging-large-language-models-jnk3r6mrum

## 9. Label pilot results (2026-11-28; first 300 check articles; prompt version 1)

**Files:**
- report: `output/news/llm_labels/pilot_report_n300.csv` and `pilot_agreement_n300.csv`;
- answers: `output/news/llm_labels/<model>_<A|B>.jsonl`;
- run script: `output/news/llm_labels/run_pilot.sh`.

**Run conditions:** the four lanes ran at the same time (three cloud, one local), so the times are under load. Cost is billed tokens × Ollama's listed peak price. DeepSeek ran on a Saturday, so it was billed at the off-peak half price.

**Usable answers, cost and time:**

| Model | Usable answers, A / B (of 300) | Problems | Output tokens per article, B | Cost, all 130,379 articles, B | Hours, all articles, B (one request at a time) |
|---|---|---|---|---|---|
| deepseek-v4.1-flash | 300 / 300 | none | 29.9 | $7.59 (off-peak $3.80) | 5.5 |
| mimo-v2.6-flash | 299 / 300 | 1 invalid value; 2 fenced | 31.2 | $2.53 | 8.4 |
| gemma4:31b (cloud) | 300 / 300 | every answer fenced (code block), all readable | 32.8 | $3.12 | 5.5 |
| glm-5.3-flash | 296 / 293 | 10 invalid values, 1 unreadable (1.8%) | 24.5 | $3.05 | 5.4 |
| minimax-m3.1-flash | 299 / 300 | 1 unreadable; **reasoning cannot be switched off** | 565.7 | **$45.82** | 112 |
| gemma4:e4b (local) | 300 / 300 | none | 29.6 | $0 | 17.5 |

The pilot itself cost under $0.70 at listed prices.

**Check V2, against MIND's own labels** (design A, 300 articles):

| Model | Category accuracy | Subcategory accuracy | Entity precision / recall (exact) | Entity precision / recall (loose) |
|---|---|---|---|---|
| deepseek-v4.1-flash | **0.707** | **0.390** | 0.479 / 0.525 | 0.649 / 0.727 |
| minimax-m3.1-flash | 0.689 | 0.308 | 0.479 / **0.547** | 0.637 / **0.729** |
| glm-5.3-flash | 0.682 | 0.287 | **0.498** / 0.504 | 0.666 / 0.685 |
| gemma4:31b (cloud) | 0.670 | 0.253 | 0.476 / 0.455 | 0.679 / 0.671 |
| mimo-v2.6-flash | 0.652 | 0.284 | 0.470 / 0.506 | 0.631 / 0.694 |
| gemma4:e4b (local) | 0.650 | 0.160 | 0.456 / 0.334 | **0.707** / 0.534 |
| *baselines* | *majority 0.153, random 0.208* | *random 0.051* | | |

MIND's categories are partly site sections ("video", "kids", "lifestyle"), so a model that is right about the topic can still miss the section. These numbers rank the models; they do not measure label quality in absolute terms.

**Check V5a, design A vs design B of the same model** (same 300 articles; agreement, not accuracy):

| Model | Tone | Kind | Headline | Sensitive set identical |
|---|---|---|---|---|
| deepseek-v4.1-flash | 0.893 | 0.853 | 0.937 | **0.930** |
| mimo-v2.6-flash | 0.890 | **0.890** | **0.957** | 0.866 |
| gemma4:31b (cloud) | 0.877 | 0.883 | 0.917 | 0.857 |
| glm-5.3-flash | 0.824 | 0.830 | 0.855 | 0.862 |
| minimax-m3.1-flash | 0.866 | 0.819 | 0.933 | 0.900 |
| gemma4:e4b (local) | 0.843 | 0.810 | 0.930 | 0.817 |

**What the pilot shows:**
- **10–18% of the tone and kind labels change** between labelling an article alone (A) and in a batch of 25 (B), for every model. This is more than the 2% accuracy loss Pipal et al. (2026) report for batching, but a changed label is not necessarily a worse label. The gold set decides which design is right.
- **minimax-m3.1-flash fails the cost condition:** about $46 and 112 hours for all articles, because its reasoning cannot be switched off.
- **glm-5.3-flash fails the reliability condition** (1.8% unusable answers; the rule is under 1%).
- **DeepSeek leads on every MIND-based check** and has no unusable answers. It is also the dearest of the remaining models, at $3.80 off-peak for all articles.
- **The choice is not made yet.** The rule (§L1) is decided by the hand-labelled gold set, which is not done. Label shares and per-article labels are kept from the annotator until it is.

## 10. L3 reranking: set-up (written 2026-11-29, before the full runs were scored)

**Code:** `news/llm_rerank.py`. **Answers:** `output/news/llm_rerank/<model>_<prompt>_k<K>.jsonl`, one line per impression, never overwritten.

**Design choices, fixed before the full runs:**
- **Base ranking:** M9's design on Nov 14 (`sd_na_l3_mean`, doc 19: level 1 Nov 9–12, level 2 trained on Nov 13), so the top K comes from out-of-day scores (§6). M9 on all 2,000 `val_llm` impressions: AUC 0.6602, nDCG@10 0.4032. The sample is stratified by history group, so this is lower than on all of Nov 14 (0.7007).
- **Reranked:** M9's top K (K = 10 first). Lists of K or fewer are reranked whole. The other candidates keep M9's order below the top K, and the metrics are over the whole impression.
- **Shown order:** the K candidates are shown in a fixed random order per impression (seed 42 + impression id), not in M9's order. The LLM's order is therefore its own judgment; combining it with M9 is the fusion step.
- **Empty histories:** the prompt asks which candidates "a typical reader of the site" is most likely to click right now.
- **Prompts:** r1 = history titles (last 20) and candidate titles; r2 = r1 + category / subcategory on both sides + the abstract's first sentence of each candidate; r3 = r2 + each candidate's clicks and showings so far and when it was first seen (doc 04 features, known at impression time).
- **Model:** deepseek-v4.1-flash through Ollama cloud, temperature 0, thinking off, JSON schema `{"ranking": [...]}`.
- **Parsing:** repeated or out-of-range numbers are dropped and missing ones appended in shown order; each answer is marked ok / repaired / unreadable.
- **References on the same impressions:** M9 and M1 (`cum_ctr`).
- **Fusion (next step):** a weighted rank fusion of the LLM order and M9's order inside the top K, weight on a grid 0–1 in steps of 0.1, chosen on one half of `val_llm` (split by impression, fixed seed) and reported on the other half.

**Pilot (20 impressions, 5 per history group, K = 10):**

| Prompt | Usable answers | Input / output tokens per impression | Cost per 2,000 impressions (listed peak price) | Seconds per call |
|---|---|---|---|---|
| r1 | 20 / 20 | 418 / 33 | $0.33 | 2.51 |
| r2 | 20 / 20 | 744 / 33 | $0.53 | 2.73 |
| r3 | 20 / 20 | 987 / 33 | $0.67 | 2.49 |

The pilot's accuracy numbers (20 impressions) are too few to read and are not reported.

## 11. L3 reranking: results at K = 10 (2026-11-29)

**Runs:** r1, r2 and r3 on all 2,000 `val_llm` impressions. Every answer was readable (2,000 / 2,000 "ok" per prompt, no repairs). Cost at the listed peak price: $0.31 (r1), $0.49 (r2), $0.63 (r3), 2.5 seconds per call. Numbers below are from `output/news/results/val_llm_summary.csv`, `val_llm_halfB_summary.csv` and the compare files in `output/news/llm_rerank/`.

**All 2,000 impressions:**

| Run | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| M1 (`cum_ctr`) | 0.6002 | 0.2628 | 0.2735 | 0.3358 |
| M9 (`sd_na_l3_mean`) | **0.6602** | **0.3172** | **0.3384** | **0.4032** |
| LLM r1 | 0.6512 | 0.3034 | 0.3257 | 0.3920 |
| LLM r2 | 0.6495 | 0.3030 | 0.3254 | 0.3917 |
| LLM r3 | 0.6588 | 0.3003 | 0.3219 | 0.3892 |

**AUC by history group (500 impressions each):**

| Group | M1 | M9 | r1 | r2 | r3 |
|---|---|---|---|---|---|
| 0 | 0.6197 | 0.5994 | 0.5809 | 0.5885 | 0.6148 |
| 1–3 | 0.5942 | 0.6478 | 0.6508 | 0.6472 | 0.6479 |
| 4–10 | 0.5854 | 0.6688 | 0.6641 | 0.6688 | 0.6709 |
| >10 | 0.6016 | 0.7248 | 0.7090 | 0.6937 | 0.7015 |

**LLM alone against M9 (paired, all 2,000):**
- AUC: r1 −0.0090 (CI −0.0191 to 0.0011, p = 0.17); r2 −0.0107 (−0.0205 to −0.0009, p = 0.074); r3 −0.0014 (−0.0103 to 0.0075, p = 0.24).
- nDCG@10: r1 −0.0112 (p = 0.021); r2 −0.0115 (p = 0.023); r3 −0.0140 (p = 0.0053). All three CIs are below 0.
- The loss is in the >10 group: AUC r1 −0.0159 (p = 0.054), r2 −0.0311 (p = 0.0005), r3 −0.0233 (p = 0.0003). In the 1–3 and 4–10 groups no prompt differs from M9 (all p > 0.4 on AUC).

**LLM alone against M1 (paired, all 2,000):** every prompt is far above popularity (AUC +0.0510 / +0.0493 / +0.0586, all p < 1e-11), and in every group with a history.

**Empty histories (group 0) against M1:** r1 −0.0388 AUC (p = 0.035) and r2 −0.0313 (p = 0.074) lose to popularity. r3, which sees the click counts and article age, does not differ from M1 (−0.0049, CI −0.0252 to 0.0155, p = 0.68) and is above M9 by +0.0154 (CI −0.0024 to 0.0332, p = 0.26).

**Fusion with M9 (weight chosen on half A by AUC, reported on half B, 1,000 impressions):**

| Prompt | w chosen on A | AUC fusion | AUC LLM alone | AUC M9 | nDCG@10 fusion | nDCG@10 M9 |
|---|---|---|---|---|---|---|
| r1 | 0.5 | 0.6661 | 0.6560 | 0.6678 | 0.3983 | 0.4064 |
| r2 | 0.3 | 0.6681 | 0.6551 | 0.6678 | 0.4013 | 0.4064 |
| r3 | 0.7 | 0.6679 | 0.6634 | 0.6678 | 0.3967 | 0.4064 |

- Fusion minus M9 on half B, AUC: r1 −0.0017 (p = 0.72), r2 +0.0003 (p = 0.73), r3 +0.0001 (CI −0.0112 to 0.0113, p = 0.86). nDCG@10: r1 −0.0080 (CI −0.0157 to −0.0004), r2 −0.0051, r3 −0.0096.
- w = 0.1 gives M9's order exactly (one M9 place outweighs any LLM difference at that weight).
- The half-B grids are saved in `fusion_r{1,2,3}_k10.json` for the record; they were not used for choosing.

**Reading:**
- The LLM's own order of M9's top 10 is about as good as M9 for users with 1–10 history clicks and worse for long histories, where it sees only the last 20 titles while M9 uses the whole history.
- Adding category and abstract (r2) did not help. Adding popularity and age (r3) helped only where there is no history, where it brings the LLM level with popularity.
- Rank fusion does not beat M9 on AUC and loses a little on nDCG@10. At K = 10, the LLM adds nothing that M9 does not already have.
- By AUC, the primary metric, r3 is the best prompt and goes on to K = 20 (step 3 of the run order). Choosing it on all of `val_llm` touches half B; the dev test of §4 is the real check.
- **Not yet done:** results by list length (§3 L3 metrics).

## 12. L3 reranking: r3 at K = 20, and the second model (2026-11-29)

**Run:** r3 with M9's top 20, DeepSeek V4.1 Flash, all 2,000 `val_llm` impressions; 2,000 / 2,000 answers "ok". 1,410 input / 51 output tokens per impression, $0.97 per 2,000, 2.6 seconds per call.

| Run | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| M9 (`sd_na_l3_mean`) | **0.6602** | **0.3172** | **0.3384** | **0.4032** |
| LLM r3, K = 10 | 0.6588 | 0.3003 | 0.3219 | 0.3892 |
| LLM r3, K = 20 | 0.6476 | 0.2955 | 0.3113 | 0.3738 |

- **K = 20 against K = 10 (paired, same impressions):** AUC −0.0112 (CI −0.0174 to −0.0050, p = 2e-9), nDCG@10 −0.0154 (p = 1e-7). K = 20 is worse in every group with a history (1–3, 4–10 and >10, all p < 0.001 on AUC) and equal for empty histories (+0.0033, p = 0.61).
- **K = 20 against M9:** AUC −0.0126 (CI −0.0235 to −0.0017, p = 0.001), nDCG@10 −0.0294 (p = 2e-6); the loss is largest for >10 histories (AUC −0.0434). For empty histories it is level with M1 (−0.0016, p = 0.73) and above M9 by +0.0187 (CI −0.0041 to 0.0414, p = 0.24), as r3 at K = 10.
- **Fusion with M9 (w chosen on half A, reported on half B):** w = 0.4; half B AUC 0.6715 against M9 0.6678 (+0.0037, CI −0.0018 to 0.0092, p = 0.25); nDCG@10 0.4014 against 0.4064 (−0.0050, p = 0.95). This is the largest fusion gain so far but not significant, and the half-A grid is flat up to w = 0.4 (AUC 0.6526 at w = 0, 0.6527 at w = 0.4), so the chosen weight is close to arbitrary.
- **Reading:** the LLM orders 10 candidates better than 20; a longer list does not help it find clicks that M9 ranked 11–20. The question from the TDK talk ("would a shorter list work better for the LLM?") is answered for news: yes, K = 10 beats K = 20 when the LLM's order is used alone.
- **Setting carried forward:** r3 at K = 10 (better AUC and nDCG@10 alone). The K = 20 fusion result is kept as a candidate for the pre-registration only if a second model shows the same pattern.

**Second model.** Kimi K3.1 Pro was piloted (20 / 20 ok, 3.3 s per call) and dropped on cost: $5.03 per 2,000 impressions at $2.00 / $10.00 per 1M tokens. MiMo V2.6 Pro (Xiaomi, 1.02T parameters, 42B active; $0.435 / $0.87 per 1M tokens) was piloted instead: 20 / 20 ok, 1,011 / 34 tokens per impression, 2.6 seconds per call, $0.94 per 2,000. Its full run (r3, K = 10) is in progress; it will be compared paired with DeepSeek r3 K = 10, M9 and M1, then fused with M9. The pilots' accuracy (20 impressions) is not reported. Script: the model is set with the environment variable `LLM_RERANK_MODEL`; result names of models other than DeepSeek get the suffix `_<model>`.

**Second model, full run (r3, K = 10, MiMo V2.6 Pro):** 2,000 / 2,000 answers "ok"; 951 input / 32 output tokens per impression, $0.88 per 2,000, 2.7 seconds per call.

| Run | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| M1 (`cum_ctr`) | 0.6002 | 0.2628 | 0.2735 | 0.3358 |
| M9 (`sd_na_l3_mean`) | 0.6602 | **0.3172** | **0.3384** | **0.4032** |
| DeepSeek V4.1 Flash, r3 K = 10 | 0.6588 | 0.3003 | 0.3219 | 0.3892 |
| MiMo V2.6 Pro, r3 K = 10 | **0.6606** | 0.3097 | 0.3282 | 0.3968 |

| Group | M1 AUC | M9 AUC | DeepSeek AUC | MiMo AUC |
|---|---|---|---|---|
| 0 | 0.6197 | 0.5994 | 0.6148 | 0.6147 |
| 1–3 | 0.5942 | 0.6478 | 0.6479 | 0.6550 |
| 4–10 | 0.5854 | 0.6688 | 0.6709 | 0.6693 |
| >10 | 0.6016 | 0.7248 | 0.7015 | 0.7033 |

- **MiMo against M9:** AUC +0.0004 (CI −0.0082 to 0.0089, p = 0.41), nDCG@10 −0.0065 (CI −0.0145 to 0.0016, p = 0.10). The first LLM order that is level with M9 on both metrics; it still loses for >10 histories (AUC −0.0216, p = 0.003; nDCG@10 −0.0216, p = 0.003).
- **MiMo against DeepSeek (same prompt, K and shown order):** AUC +0.0018 (CI −0.0040 to 0.0076, p = 0.36), nDCG@10 +0.0076 (CI +0.0016 to +0.0136, p = 0.043). The larger model ranks the top of the list somewhat better (>10 group nDCG@10 +0.0178, p = 0.018) but does not separate clicks from non-clicks better overall.
- **MiMo against M1:** AUC +0.0604 (p = 4e-21); level for empty histories (−0.0050, p = 0.75), like DeepSeek r3.
- **Fusion with M9:** w = 0.6 chosen on half A (half-A AUC 0.6572 against 0.6526 at w = 0); half B AUC 0.6680 against M9 0.6678 (+0.0002, p = 0.93), nDCG@10 0.4010 against 0.4064 (−0.0054, p = 0.41). No gain: the half-A gain did not carry over to half B.
- **Reading:** a stronger model at similar cost closes the gap to M9 when used alone, but neither model adds information that M9 lacks: no fusion beats M9 on half B (r1–r3 at K = 10, r3 at K = 20, MiMo r3 at K = 10). For the pre-registration (§4), the honest LLM hypotheses are therefore equivalence-type ("LLM r3 K = 10 is not worse than M9 by more than a margin") and "LLM r3 ≥ M1 for empty histories", not "LLM beats M9".
- **Not yet run:** one run with reasoning on (§3, run order step 4).

## 13. Second base ranking: the stack with the fine-tuned MiniLM (set-up, written 2026-11-29 before the run was scored)

- **Why:** M9 is the pre-registered, tested model (doc 20), but the strongest model found since is the stack with the fine-tuned MiniLM (`sdft_add_l3_mean`, doc 21: val AUC 0.7020 against 0.7007; leaderboard 0.7053). To answer "would the LLM help the strongest model?", the best LLM setting is also run on its top 10.
- **Scores:** `output/news/stack_ft/day/add/level3/scores_d14.npy` (day split: level 1 Nov 9–12, level 2 trained on Nov 13), checked to reproduce AUC 0.7020 on all of Nov 14.
- **On the 2,000 `val_llm` impressions:** AUC 0.6569 against M9's 0.6602 (the sample is stratified by history group, so it weights empty and short histories far more than Nov 14 does). Its top 10 equals M9's top 10 as a set in 702 of 2,000 impressions; mean overlap 0.88.
- **Setting:** MiMo V2.6 Pro, r3, K = 10, reasoning off: the best LLM setting on M9 (§12). Same shown-order rule, report and fusion; compared with its own base, with M9 and with M1. Script: `LLM_RERANK_BASE=sdft`; names get the suffix `_on-sdft`.

**Results (MiMo V2.6 Pro, r3, K = 10, on the fine-tuned stack's top 10):** 1,999 answers "ok", 1 "repaired"; 945 / 32 tokens per impression, $0.88 per 2,000, 2.6 seconds per call.

| Run | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| M1 (`cum_ctr`) | 0.6002 | 0.2628 | 0.2735 | 0.3358 |
| M9 (`sd_na_l3_mean`) | **0.6602** | 0.3172 | 0.3384 | **0.4032** |
| Fine-tuned stack (`sdft_add_l3_mean`) | 0.6569 | **0.3175** | **0.3428** | 0.4009 |
| MiMo on the fine-tuned stack | 0.6597 | 0.3084 | 0.3290 | 0.3932 |
| MiMo on M9 (§12) | 0.6606 | 0.3097 | 0.3282 | 0.3968 |

| Group | M1 AUC | Fine-tuned stack AUC | MiMo on it AUC |
|---|---|---|---|
| 0 | 0.6197 | 0.5830 | 0.6137 |
| 1–3 | 0.5942 | 0.6607 | 0.6539 |
| 4–10 | 0.5854 | 0.6671 | 0.6708 |
| >10 | 0.6016 | 0.7167 | 0.7003 |

- **MiMo against its base:** AUC +0.0028 (CI −0.0064 to 0.0120, p = 0.82), nDCG@10 −0.0077 (CI −0.0162 to 0.0008, p = 0.13): level overall, as on M9. By group: better for empty histories (AUC +0.0306, CI +0.0100 to +0.0512, p = 0.017), worse for >10 histories (AUC −0.0164, p = 0.014; nDCG@10 −0.0225, p = 0.003).
- **Against M9:** AUC −0.0005 (p = 0.27); nDCG@10 −0.0100 (CI −0.0191 to −0.0009, p = 0.024).
- **Against M1:** AUC +0.0594 (p = 3e-21); level for empty histories (−0.0060, p = 0.82).
- **Fusion with the fine-tuned stack:** w = 0.6 chosen on half A (half-A AUC 0.6572 against 0.6481 at w = 0). Half B: AUC 0.6696 against the base's 0.6657 (+0.0039, CI −0.0060 to 0.0138, p = 0.061), nDCG@10 0.4032 against 0.4041 (−0.0009, p = 0.41). Against M9 on half B: AUC +0.0018 (p = 0.63), nDCG@10 −0.0031 (p = 0.51).
- **Reading:** the result does not depend on which strong model is the base. On both M9 and the fine-tuned stack the LLM's own order of the top 10 is level with the base overall, better than the base where the base is weakest (empty histories) and worse for long histories; fusion does not beat either base significantly on half B. The fine-tuned stack is the stronger model on all of Nov 14 (doc 21) but not on this stratified sample (AUC 0.6569 against 0.6602), mainly because it is weaker for empty histories (0.5830 against 0.5994).

## 14. L3 reranking: reasoning on (MiMo V2.6 Pro, r3, K = 10, on M9; 2026-11-29)

**Run:** the setting of §12 with reasoning on (`LLM_RERANK_THINK=on`); 2,000 / 2,000 answers "ok". 949 input / 536 output tokens per impression (reasoning included), $1.76 per 2,000 (against $0.88 without reasoning), 4.2 seconds per call (against 2.7). The reasoning text is stored with each answer in `mimo-v2.6-pro_cloud_r3_k10_think.jsonl`.

| Run | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| M9 (`sd_na_l3_mean`) | **0.6602** | **0.3172** | **0.3384** | **0.4032** |
| MiMo, reasoning off (§12) | 0.6606 | 0.3097 | 0.3282 | 0.3968 |
| MiMo, reasoning on | 0.6577 | 0.3068 | 0.3280 | 0.3949 |

- **Reasoning on against off (paired, same impressions and shown order):** AUC −0.0029 (CI −0.0072 to 0.0014, p = 0.93), nDCG@10 −0.0018 (CI −0.0061 to 0.0024, p = 0.79). No group differs (all p > 0.08). Reasoning doubles the cost and adds 1.5 seconds per impression for no gain.
- **Against M9:** AUC −0.0025 (p = 0.47), nDCG@10 −0.0083 (CI −0.0164 to −0.0002, p = 0.085); worse for >10 histories (AUC −0.0209, p = 0.011), as without reasoning.
- **Against M1:** AUC +0.0575 (p = 4e-19); level for empty histories (−0.0120, p = 0.46).
- **Fusion with M9:** w = 0.7 chosen on half A (half-A AUC 0.6541 against 0.6526 at w = 0); half B AUC 0.6659 against M9's 0.6678 (−0.0019, p = 0.96), nDCG@10 −0.0076 (p = 0.36). No gain.
- **Reading:** as in the movie study's reranking of a strong base (doc 13 there: thinking helped only when reranking popularity), reasoning does not help an LLM reorder a strong model's top 10 for news. The L3 run order of §3 is complete; the setting for the pre-registration is MiMo V2.6 Pro, r3, K = 10, reasoning off.
