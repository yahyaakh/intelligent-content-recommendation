# 22. Plan: LLM methods on MIND (draft)

**Date:** 2026-11-28 · **Status:** label pilot (§9) and L3 reranking (§10–14) run; new-user plan (§15) run, results in §17; LLMs-in-the-stack plan (§16) not run; input ladder (§18) steps 0–3 run, results in §19–25 (with a control without an LLM and a run-to-run noise check) · **Builds on:** doc 05 (N3–N5, N8, N9), doc 06 (LLM samples), pre-registration §3 row M10+ (LLM methods left out of the final test, to get their own pre-registration)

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

**Dropped (decision of 2026-11-30):** typed requests are covered in the movie study, and the news study does not have to repeat every part of it. L4 is not run; the plan below is kept as a record.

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

## 15. Plan: the LLM for readers with no history (written 2026-11-29; run, results in §17)

**Why:** in every L3 run, the LLM was level with or better than its base for empty histories and worse for histories > 10 (§11–14). With 500 empty-history impressions per run, this group's comparisons are too small to settle the question. This section tests that group on its own.

**What "no history" means here:**
- **It means an empty history field, not a fully new reader.** 80.2% of the 11,393 empty-history impressions on Nov 14 belong to users who clicked something in Nov 9–13 impressions (80.5% on dev).
- **So the thesis says "empty history field", not "new user".**

**Sample (`val_new`):**
- **Size:** 2,000 of the 11,393 empty-history impressions of Nov 14, drawn with seed 42. All 11,393 are evaluable.
- **Overlap:** drawn by `npr.build_new_samples` into `output/news/protocol/sample_val_new.csv`. It contains all 500 empty-history impressions of `val_llm`: same seed, same pool, and numpy's draw without replacement keeps the first 500. Both samples are val, so this does no harm. The existing `val_llm` answers are on M9's top 10, not M1's, so none are reused.
- **Lists:** mean length 39.9 candidates, median 26.

**Base ranking:**
- **The base is popularity M1 (`cum_ctr`),** the strongest model for empty histories (§11).
- **The LLM reranks M1's top K,** shown in random order (seed 42 + impression id), as in §10.

**K is a factor: K = 10, 20 and 50.**
- **Why:** at K = 10 the LLM cannot reach most clicks. The clicks inside M1's top K, over the 17,828 clicks of the 11,393 Nov 14 empty-history impressions:

  | K | Clicks inside M1's top K | Lists of K or fewer candidates |
  |---|---|---|
  | 10 | 47.1% | 22.2% |
  | 20 | 66.5% | 41.8% |
  | 50 | 88.8% | 72.6% |

- **Why the K = 20 result on M9 (§12) does not settle it:** there, K = 20 was worse than K = 10 (AUC −0.0112, p = 2e-9), but the base was strong. M1 is weak for empty histories (AUC 0.6197 in group 0, §13), so there is more to fix deeper in its list.
- **The counter-risk:** longer lists are harder for the LLM (attention to items deep in the list, position bias, more ids to return). The parse status is reported per K.
- **At K = 50,** the LLM sees the whole list for 72.6% of impressions, with 28.1 candidates shown on average.

**Prompts** (reasoning off):

| Version | Candidate side |
|---|---|
| n1 | title, category / subcategory, first sentence of the abstract (r2 without the user part) |
| n2 | as n1 + click rate so far and article age (r3 without the user part) |

- **n1** asks what the LLM knows about news value on its own.
- **n2** asks whether it adds anything to the numbers popularity already uses.
- **In code,** these are r2 and r3 of §10 on impressions with an empty history, which already get no user part.

**Models:**
- **MiMo V2.6 Pro, the full grid:** n1 and n2 × K = 10 / 20 / 50. It is the chosen setting (§12).
- **DeepSeek V4.1 Flash, second model:** the better prompt × K = 10 / 20 / 50. It checks that the K effect is not one model's.
- **gemma4:31b (cloud), third model, optional:** the better prompt × K = 10 / 20 / 50.
  - **Why it:** another maker (Google), and a smaller model.
  - **Pilot record:** all 300 answers readable in the label pilot (§9; they come in code fences, which `parse` removes).
- **Not used:** Kimi K3.1 Pro would cost $37.73 for the full grid, against $7.27 for MiMo.

**Compared on `val_new`:**
- **Bases:** M1, M9, and the fine-tuned stack (`sdft_add_l3_mean`).
- **LLM:** the LLM's order with n1 and with n2.
- **Fusion with M1:** weight chosen on half A by AUC, reported on half B (as §10).
- **Metrics:** AUC, MRR and nDCG@5/10, with the same paired test (`npr.compare`).

**Slice: new candidates:**
- **Definition:** candidates never shown before the impression (`cum_shows` = 0).
- **How common they are** in empty-history impressions on Nov 14:
  - 6.4% of the candidate slots and 7.9% of the clicks;
  - 5,251 of the 11,393 impressions contain one, and 1,219 have a click on one.
- **Why this slice:** popularity knows nothing about these articles, but the LLM can read their text.
- **Reported:**
  - the rank of the new candidates under M1 and under the LLM;
  - AUC within the impressions that have a click on a new candidate.

**Free generation stays out (as §2):**
- MIND can only score the candidates in the impression list.
- An LLM cannot know articles published after its training.
- The thesis states this as a limit of offline news evaluation, not as an idea left untested.

**Cost estimate** (per 2,000 impressions, listed prices; `news/llm_new_user_cost.py`, output in `output/news/llm_rerank/new_user_cost_estimate_2026-11-29.txt`):
- **How it is estimated:** billed tokens per shown candidate, fitted on the 500 empty-history rows of the existing caches. For MiMo, in = 70 + 80.9 per candidate and out = 3.3 + 3.19 per candidate. DeepSeek's K = 10 and K = 20 fits agree (77.1 and 75.1 input tokens per candidate).
- **The pilot replaces these numbers.**

| Model | K = 10, n2 / n1 | K = 20, n2 / n1 | K = 50, n2 / n1 |
|---|---|---|---|
| MiMo V2.6 Pro | $0.75 / $0.56 | $1.27 / $0.92 | $2.20 / $1.57 |
| DeepSeek V4.1 Flash | $0.53 / $0.40 | $0.88 / $0.66 | $1.52 / $1.12 |
| gemma4:31b (cloud) | $0.25 / $0.19 | $0.42 / $0.31 | $0.73 / $0.53 |

**Totals:**
- **MiMo full grid:** $7.27.
- **DeepSeek, the better prompt, three K:** at most $2.93 (n2).
- **gemma4, the same:** at most $1.40.
- **All three:** under $12, plus the pilots.

**Pilot (2026-11-29; n2 = `r3`, K = 50, M1's top list, the first 20 impressions of `val_new`):**
- **Run:**
  - `LLM_RERANK_SAMPLE=val_new LLM_RERANK_BASE=m1 LLM_RERANK_MODEL=<model> python news/llm_rerank.py pilot r3 50`
  - log: `output/news/llm_rerank/pilot_val-new_r3_k50.log`
- **Lists:** 23.6 candidates shown on average (2 to 50).
- **Answers:** 20 / 20 "ok" for every model; none repaired or unreadable at K = 50.

| Model | Tokens in / out per impression | Cost per 2,000 (pilot rate) | Seconds per call |
|---|---|---|---|
| MiMo V2.6 Pro | 1,864 / 91 | $1.78 | 2.77 |
| DeepSeek V4.1 Flash | 1,786 / 70 | $1.24 | 2.59 |
| gemma4:31b (cloud) | 1,875 / 119 | $0.62 | 2.66 |

- **The cost estimate holds, slightly high:** the pilot lists are shorter than the sample's mean of 28.1 shown, and the tokens per shown candidate are close to the fit.
- **Metrics on 20 impressions are not a result.** They only show that the scoring runs end to end:
  - AUC: M1 0.7133, MiMo 0.7224, DeepSeek 0.7225, gemma4 0.6977;
  - M9 0.5245 and the fine-tuned stack 0.5697 on the same 20.

**Order:**
1. a 20-impression pilot per model and K = 50 (tokens, parse status);
2. MiMo n1 and n2 × K = 10 / 20 / 50 on `val_new`;
3. choose the better prompt (AUC on half A), then run DeepSeek and gemma4 with it;
4. fusion with M1 for every run;
5. the new-candidate slice.

**Into the pre-registration:**
- **The better prompt and K** (chosen on half A, reported on half B).
- **One hypothesis:** "the LLM, or the LLM fused with M1, beats M1 for empty histories". It is tested on the 2,500 empty-history impressions of `dev_llm`.

## 16. Plan: LLMs inside the stack, levels 1–3 (written 2026-11-29, nothing run)

**Aim:**
- **So far the LLM has only reranked the stack's output.** This plan tests it as a part of the stack, at each level.
- **The level or levels are chosen at the end,** from val results only, and frozen in the LLM pre-registration before any `dev_llm` call.

**What scales and what does not:**
- **Cost per impression:** about $0.00044 (MiMo, r3, K = 10; $0.88 per 2,000, §12).
- **Sizes:** from `news/llm_plan_counts.py`; the output is in `output/news/llm_rerank/plan_counts_2026-11-29.txt`.

| What gets an LLM call | Count | Estimate |
|---|---|---|
| Every article (labels or an article score, design B of §5) | 130,379 articles | $3.87–7.74 |
| Every impression of Nov 13 + Nov 14 + dev + test | 453,494 + 431,517 + 376,471 + 2,370,727 | about $1,600 |
| Of these, test alone (needed for the leaderboard) | 2,370,727 | about $1,040 |
| Empty-history impressions only, same four days | 11,008 + 11,393 + 11,270 + 29,108 | about $28 |
| Fixed samples only (`val_llm`, `dev_llm`, a Nov 13 sample for training) | 2,000 + 10,000 + about 10,000 | about $10 |

- **Per-article methods** fit every level and can go to the leaderboard.
- **Per-impression methods** can go to the leaderboard only for empty histories. For all users, they can be tested on the fixed samples only.

**Level 1: new level-1 inputs from per-article LLM output:**
- **1a, labels as features:**
  - The L1 labels become inputs of the tree models (`lgbm15`, `lgbm_binary`, `lgbm_mono`, `xgb_rank`). These are tone, sensitive content, kind and headline style, from design B.
  - They come with a user–label match, from the label share of the user's history, as in L2.
  - **Prior:** about 0 in the movie study (§3 L2).
- **1b, LLM article score, as a new level-1 model:**
  - **The call:** one per article, asking how likely a general reader is to click it (0–10), from the title and abstract only, with no user.
  - **Why:** it can help where popularity knows nothing, for new candidates and empty histories.
  - **Fit:** it is fit and scored like the other level-1 models (fit on Nov 9–12, scores on Nov 13 and Nov 14).
- **Check before using either:** do the inputs add information beyond category, subcategory and popularity? Measured by the level-1 model's own val AUC and its correlation with `pop` and `content`.

**Level 2: the LLM's order as a level-2 input:**
- **2a, LLM rank of the top 10 as a feature:**
  - **The feature:** "not in the top 10" is its own value. It sits next to the level-1 scores and the history group.
  - **Training needs Nov 13 answers:** level 2 is trained on Nov 13. The base there is the top 10 of the day-split level-2 stack, scored without the LLM.
  - **Scope (a), empty histories only:** about $28 for the four days, so a leaderboard run is possible.
  - **Scope (b), all groups, on the fixed samples only:**
    - train on a 10,000-impression Nov 13 sample;
    - val and dev come from `val_llm` and `dev_llm`.
  - **Why level 2:** it can learn the finding of §11–14 by itself, trusting the LLM for short or empty histories and not for long ones.
- **2b, labels as level-2 inputs:** this is L2 of §3, with its cost condition unchanged.

**Level 3: the LLM's order as one more member of the final combination:**
- **3a, one weight for all impressions:** the fusion of §10–14 is already this test. No fusion beat its base on half B.
- **3b, a weight per history group:**
  - **How:** the fusion weight is chosen on half A separately for each history group, then checked on half B.
  - **Cost:** no new LLM calls; it reuses the existing caches (MiMo r3 K = 10 on M9 and on the fine-tuned stack).
  - **Order:** it runs first.
- **3c, a switch:** the LLM order for empty histories only, the base order otherwise. It is the special case of 3b with w = 0 outside group 0.

**Order of experiments** (cheapest first; each uses val only):
1. 3b and 3c on the existing caches ($0).
2. The new-user plan (§15, under $12 with three models).
3. 1b and 1a on the 4,976 sample candidates (about $0.15–0.30, §5). On all articles only if the sample shows information beyond MIND.
4. 2a scope (a), empty histories (about $28).
5. 2a scope (b), only if (a) or 3b shows a gain.

**Rule for adding an LLM to a level:**
- **Threshold, as in L2:** adopted only with ≥ +0.005 val AUC over the same stack without it, on held-out data:
  - half B of the fixed samples for levels 2–3;
  - Nov 14 for level 1.
- **No group may lose:** it must not be significantly worse for any history group.
- **More than one level:** if several pass, their combination is tested on val as one more run before the freeze.
- **If none passes:** "no LLM in the stack" is the frozen setting, and the thesis reports it as the result.
- **Freeze and test:** the chosen levels and hypotheses go into the one LLM pre-registration (§4) and are scored once on `dev_llm`.
- **Leaderboard:** any leaderboard version (per-article methods, or empty histories only) is submitted after that, by the user.

## 17. Results: the LLM for readers with no history (`val_new`, 2026-11-29)

**Runs:** the plan of §15, with MiMo V2.6 Pro reranking M1's top K (`LLM_RERANK_SAMPLE=val_new LLM_RERANK_BASE=m1`).
- **Logs:**
  - `output/news/llm_rerank/run_mimo_val-new_<prompt>_k<K>.log`;
  - `report_mimo_val-new.log`.
- **Names:** results are under `output/news/results/val_new/` and `val_new_halfB/`. Names are `llm_<prompt>_k<K>_mimo-v2.6-pro_on-m1`, where n1 = `r2` and n2 = `r3`.

**Answers, cost and time:**

| Run | ok / repaired / salvaged (of 2,000) | Tokens in / out | Cost per 2,000 | Seconds per call |
|---|---|---|---|---|
| n1, K = 10 | 2,000 / 0 / 0 | 553 / 32 | $0.54 | 3.08 |
| n1, K = 20 | 1,998 / 2 / 0 | 881 / 59 | $0.87 | 3.15 |
| n1, K = 50 | 1,990 / 4 / 6 | 1,449 / 107 | $1.45 | 3.27 |
| n2, K = 10 | 2,000 / 0 / 0 | 805 / 32 | $0.76 | 3.08 |
| n2, K = 20 | 1,998 / 2 / 0 | 1,320 / 59 | $1.25 | 3.14 |
| n2, K = 50 | 1,967 / 7 / 26 | 2,213 / 108 | $2.11 | 3.28 |

- **"Salvaged":** the answer was broken JSON, almost always a missing closing `]`, and the numbers were read from the text (`parse`).
- **Where it happens:** only at K = 50, in 0.3% (n1) and 1.3% (n2) of the answers.
- **Total cost:** MiMo's grid cost $6.97, against the estimate of $7.27 (§15).

**All 2,000 impressions (LLM order on M1's top K; paired test against M1):**

| Run | AUC | nDCG@10 | AUC vs M1 (CI; p) | nDCG@10 vs M1 (p) |
|---|---|---|---|---|
| M1 (`cum_ctr`, the base) | **0.6045** | 0.3222 | | |
| M9 (`sd_na_l3_mean`) | 0.5975 | 0.3274 | | |
| Fine-tuned stack (`sdft_add_l3_mean`) | 0.5977 | **0.3299** | | |
| n1, K = 10 | 0.5909 | 0.3147 | −0.0136 (−0.0249 to −0.0023; p = 0.011) | −0.0076 (p = 0.040) |
| n1, K = 20 | 0.5838 | 0.3079 | −0.0207 (−0.0344 to −0.0070; p = 3e-4) | −0.0143 (p = 0.004) |
| n1, K = 50 | 0.5653 | 0.2963 | −0.0392 (−0.0550 to −0.0233; p = 2e-8) | −0.0259 (p = 8e-6) |
| n2, K = 10 | 0.6059 | 0.3205 | +0.0015 (−0.0049 to +0.0079; p = 0.26) | −0.0018 (p = 0.071) |
| n2, K = 20 | **0.6093** | 0.3207 | +0.0049 (−0.0029 to +0.0126; p = 0.41) | −0.0015 (p = 0.24) |
| n2, K = 50 | 0.6042 | 0.3188 | −0.0003 (−0.0094 to +0.0088; p = 0.19) | −0.0034 (p = 0.20) |

**Choice on half A** (LLM alone, w = 1 of the fusion grid):

| | K = 10 | K = 20 | K = 50 |
|---|---|---|---|
| n1 | 0.5961 | 0.5966 | 0.5730 |
| n2 | 0.6014 | **0.6027** | 0.5981 |

- **The choice:** n2 at K = 20. M1 as ranks (w = 0) is 0.5918 on half A.
- **Half A and half B disagree in size.** On half B, the same n2 K = 20 order has 0.6160 against M1-as-ranks 0.6167. A 1,000-impression half moves this difference by about 0.01, so only the paired tests on all 2,000 count.
- **Ties:** M1 as ranks breaks ties between equal click rates in file order. That costs 0.0017 AUC on half B (0.6167 against M1's own 0.6184), and the paired tests use M1's own scores.

**Fusion with M1** (w chosen on half A, reported on half B):

| Run | w | Half-B AUC | vs M1 0.6184 (p) | Half-B nDCG@10 | vs M1 0.3232 (p) |
|---|---|---|---|---|---|
| n1, K = 10 | 0.7 | 0.5931 | −0.0253 (p = 0.001) | 0.3115 | −0.0116 (p = 0.032) |
| n1, K = 20 | 0.6 | 0.5947 | −0.0237 (p = 0.001) | 0.3126 | −0.0106 (p = 0.13) |
| n1, K = 50 | 0.4 | 0.6121 | −0.0063 (p = 0.22) | 0.3204 | −0.0028 (p = 0.57) |
| n2, K = 10 | 0.7 | 0.6116 | −0.0068 (p = 0.12) | 0.3211 | −0.0021 (p = 0.24) |
| n2, K = 20 | 0.6 | **0.6195** | +0.0011 (p = 0.93) | 0.3226 | −0.0006 (p = 0.77) |
| n2, K = 50 | 0.6 | 0.6174 | −0.0010 (p = 0.54) | 0.3223 | −0.0008 (p = 0.71) |

**New candidates** (never shown before; `news/llm_new_user_slice.py`, `slice_new_candidates_mimo-v2.6-pro.csv`):
- **Size:** 4,854 of the candidate slots (6.1%) are new, with 240 clicks in 211 impressions. The slice is small, so it is indicative only.
- **Rank percentile:** 0 is the top of the impression, 1 the bottom.

| Method | Clicked new: rank percentile | Clicked new: share in top 10 | AUC on the 211 impressions | vs M1 (p) |
|---|---|---|---|---|
| M1 (base) | 0.286 | 0.525 | 0.6829 | |
| M9 | 0.321 | 0.579 | 0.6361 | −0.0468 (p = 0.14) |
| Fine-tuned stack | 0.303 | **0.604** | 0.6542 | −0.0287 (p = 0.90) |
| n1, K = 10 | 0.363 | 0.525 | 0.6036 | −0.0793 (p = 0.018) |
| n1, K = 20 | 0.403 | 0.467 | 0.5749 | −0.1080 (p = 3e-4) |
| n1, K = 50 | 0.477 | 0.458 | 0.5106 | −0.1723 (p = 3e-8) |
| n2, K = 10 | **0.274** | 0.525 | **0.6884** | +0.0054 (p = 0.39) |
| n2, K = 20 | 0.291 | 0.529 | 0.6726 | −0.0103 (p = 0.58) |
| n2, K = 50 | 0.350 | 0.517 | 0.6208 | −0.0621 (p = 0.003) |

**Reading (MiMo):**
- **For empty histories, the LLM does not beat popularity.** At best, n2 at K = 20 is level with M1 (+0.0049 AUC, p = 0.41), and its fusion with M1 is level on half B (+0.0011, p = 0.93). The stacks (M9, fine-tuned) are not better than M1 here either.
- **From the text alone (n1), the LLM is worse than popularity, and worse the more it sees:** −0.0136 at K = 10, −0.0207 at K = 20, −0.0392 at K = 50. A longer list gives it more room to move clicked articles down.
- **With the click counts in the prompt (n2), it is level with M1 at every K.** Its answer stays close to the numbers it is given. So what it adds is the numbers, not its own judgement of news value.
- **The idea that a longer list lets the LLM find what popularity missed is not supported.**
  - At K = 50 the LLM sees 88.8% of the clicks (§15), but neither prompt gains.
  - On new articles, the text-only LLM pushes clicked new articles down: rank percentile 0.286 under M1 against 0.477 at K = 50.
  - With the counts (n2), it keeps them where M1 had them at K = 10 and 20, and pushes them down at K = 50 (slice AUC −0.0621, p = 0.003).
- **With the earlier runs:** "the LLM is level with popularity for empty histories" (§11–14) holds on a sample four times larger and with popularity as the base. It is level, not better.

### Second and third model: DeepSeek V4.1 Flash and gemma4:31b (n2, K = 10 / 20 / 50)

**Runs:** the same setting with n2 only. They ran at the same time as MiMo's grid (12 lanes), with no failed calls.
- **Logs:**
  - `run_<model>_val-new_r3_k<K>.log`;
  - `report_deepseek_gemma4_val-new.log`;
  - `report_gemma4_k50_val-new.log`.
- **Names:** `llm_r3_k<K>_on-m1` (DeepSeek) and `llm_r3_k<K>_gemma4_on-m1`.

**Answers, cost and time:**

| Run | ok / repaired / salvaged (of 2,000) | Tokens in / out | Cost per 2,000 | Seconds per call |
|---|---|---|---|---|
| DeepSeek, K = 10 | 2,000 / 0 / 0 | 773 / 31 | $0.54 | 3.00 |
| DeepSeek, K = 20 | 1,999 / 1 / 0 | 1,268 / 52 | $0.88 | 3.04 |
| DeepSeek, K = 50 | 1,997 / 3 / 0 | 2,124 / 83 | $1.47 | 3.08 |
| gemma4, K = 10 | 2,000 / 0 / 0 | 814 / 40 | $0.26 | 2.98 |
| gemma4, K = 20 | 1,981 / 1 / 18 | 1,330 / 74 | $0.43 | 3.03 |
| gemma4, K = 50 | 1,885 / 94 / 21 | 2,221 / 917 | $1.36 | 4.23 |

- **gemma4 fails the reliability rule at K = 50:** 5.8% of its answers needed repair or salvage, against the < 1% rule of §9.
- **Runaway answers:** 12 of its K = 50 answers ran away, repeating numbers for more than 1,000 output tokens. The longest was 258,499 tokens and took 465 seconds. These 12 answers are 85% of the run's output tokens; the median answer is 123 tokens.
- **DeepSeek is the cleanest model** at every K: 4 repaired answers in 6,000.
- **Total cost of §17:** $2.90 (DeepSeek) + $2.05 (gemma4) + $6.97 (MiMo) = $11.92, plus under $0.04 for the pilots.

**All 2,000 impressions (paired test against M1 0.6045):**

| Run | AUC | nDCG@10 | AUC vs M1 (CI; p) | nDCG@10 vs M1 (p) | Half A, LLM alone |
|---|---|---|---|---|---|
| MiMo n2, K = 10 | 0.6059 | 0.3205 | +0.0015 (−0.0049 to +0.0079; p = 0.26) | −0.0018 (p = 0.071) | 0.6014 |
| MiMo n2, K = 20 | **0.6093** | 0.3207 | +0.0049 (−0.0029 to +0.0126; p = 0.41) | −0.0015 (p = 0.24) | **0.6027** |
| MiMo n2, K = 50 | 0.6042 | 0.3188 | −0.0003 (−0.0094 to +0.0088; p = 0.19) | −0.0034 (p = 0.20) | 0.5981 |
| DeepSeek, K = 10 | 0.6040 | 0.3201 | −0.0005 (−0.0074 to +0.0064; p = 0.11) | −0.0021 (p = 0.022) | 0.5994 |
| DeepSeek, K = 20 | 0.6050 | 0.3192 | +0.0006 (−0.0079 to +0.0090; p = 0.26) | −0.0030 (p = 0.25) | 0.6006 |
| DeepSeek, K = 50 | 0.5975 | 0.3179 | −0.0069 (−0.0167 to +0.0028; p = 0.023) | −0.0043 (p = 0.26) | 0.5921 |
| gemma4, K = 10 | 0.6045 | 0.3209 | +0.0001 (−0.0060 to +0.0062; p = 0.17) | −0.0013 (p = 0.017) | 0.5993 |
| gemma4, K = 20 | 0.6014 | 0.3198 | −0.0030 (−0.0101 to +0.0041; p = 0.12) | −0.0024 (p = 0.047) | 0.5920 |
| gemma4, K = 50 | 0.5971 | **0.3227** | −0.0074 (−0.0155 to +0.0008; p = 0.067) | +0.0004 (p = 0.34) | 0.5849 |

The Wilcoxon p and the interval can disagree (for example DeepSeek K = 10 nDCG@10: p = 0.022, interval around 0). The test counts which impressions differ, not by how much. Neither shows a gain.

**Fusion with M1 on half B** (M1 0.6184): every fusion is level with or below M1.
- **DeepSeek:** −0.0074 (p = 0.45), −0.0035 (p = 0.66), −0.0057 (p = 0.37) at K = 10 / 20 / 50.
- **gemma4:** −0.0059 (p = 0.058), −0.0067 (p = 0.11), −0.0058 (p = 0.60).

**New candidates** (`slice_new_candidates_<model>.csv`; 240 clicks in 211 impressions, as above):

| Run | Clicked new: rank percentile | Share in top 10 | Slice AUC | vs M1 0.6829 (p) |
|---|---|---|---|---|
| DeepSeek, K = 10 | **0.264** | 0.525 | **0.6985** | +0.0155 (p = 0.43) |
| DeepSeek, K = 20 | 0.266 | **0.592** | 0.6946 | +0.0116 (p = 0.64) |
| DeepSeek, K = 50 | 0.308 | 0.550 | 0.6524 | −0.0305 (p = 0.085) |
| gemma4, K = 10 | 0.266 | 0.525 | 0.6948 | +0.0119 (p = 0.60) |
| gemma4, K = 20 | 0.296 | 0.533 | 0.6683 | −0.0146 (p = 0.20) |
| gemma4, K = 50 | 0.346 | 0.483 | 0.6244 | −0.0585 (p = 0.0013) |

**Reading (three models):**
- **The result does not depend on the model.** With the click counts (n2), every model is level with popularity at K = 10 and 20. At K = 50 every model is at or below popularity, significantly so for DeepSeek (p = 0.023).
- **No fusion beats M1 on half B** for any model or K.
- **K = 50 is worse than K = 20 for all three models.** The longer list reaches more clicks (§15) but the LLMs order it worse. For gemma4 it also breaks the answer format.
- **New candidates:** at K = 10–20, the models keep clicked new articles about where popularity has them (rank percentile 0.264–0.296 against 0.286; slice AUC differences −0.0146 to +0.0155), and no difference is significant on 211 impressions. At K = 50 every model pushes them down (significantly for MiMo and gemma4).
- **For the pre-registration (chosen on half A):**
  - the setting is MiMo n2 at K = 20, the best LLM-alone order on half A (0.6027); DeepSeek's best is also K = 20 (0.6006), gemma4's is K = 10 (0.5993);
  - the hypothesis to test on the 2,500 empty-history impressions of `dev_llm` is "level with M1", not "better than M1".

## 18. Plan: the input ladder (written 2026-11-30, before any run; results in §19–25)

**Why:**
- **The input is the variable we have tested least.** Across models, bases, K and reasoning, the only change that clearly helped was an input change: the click numbers of r3.
- **So, before closing L3:** the LLM gets more input, one step at a time, and each step is measured.

**What the prompts lacked, and three problems in what they had** (measured on `val_llm`):
- **In-week clicks were never shown.**
  - MIND's history field is the same for every impression of a user (0.00% of train users have two history lengths) and has no times: it holds the clicks before the logged week.
  - The clicks a user made during the logged week (Nov 9 until the impression) do have times, and no prompt showed them.
  - Share of `val_llm` impressions with at least one such earlier click: 88.4% in history group 0 (median 4 clicks), 76.8% in 1–3, 68.8% in 4–10, 94.4% in >10 (median 6).
  - So most "empty-history" readers did read something this week, and the prompt told the LLM they had no history.
  - As far as docs 17–21 show, no model in the stack uses these clicks either. A gain from them would partly be a gain from new data, not from the LLM; the thesis has to say so, and the stack could be given the same data later.
- **Abstracts are cut.** The first-sentence cutter breaks at abbreviations ("a U.S." becomes the whole sentence). 5.3% of the 2,705 candidate articles get a first sentence of 4 words or fewer from a longer abstract, and 4.9% have no abstract.
- **Thin click rates.** 16.0% of candidate slots show a rate from 1–9 showings (for example "0 times in 1 showings, 0.0%"); 6.5% were never shown.
- **Long histories are cut.** The prompt shows the last 20 clicks. 18.4% of `val_llm` impressions have more than 20; the median history in group >10 is 34.
- **Entities are never shown,** although 79.2% of candidates have at least one (mean 2.0).
- **Abstracts are shown only up to the first sentence** (at most 30 words). The median abstract has 22 words, the 90th percentile 71, and 0.1% have more than 150.

**Fixed setting for every step:**
- MiMo V2.6 Pro, M9's top 10, `val_llm` (2,000 impressions), shown order and seed as §10, reasoning off.
- One change per step, so a difference is caused by that change.
- Prompt names: `c0`, `c0+ent`, and so on. r1–r3 and their caches stay as they are.

**Step 0, cleaned r3 (`c0`)** = r3 with the two fixes agreed on 2026-11-30:
- **Sentence cutter:** a sentence does not end after an abbreviation ("U.S.", "Dr.", single capitals) and has at least 5 words; otherwise the first 30 words are used.
- **Thin rates:** below 20 showings the prompt says "too few showings to tell (shown N times so far)" instead of a rate.
- **Compared with:** r3 (`llm_r3_k10_mimo-v2.6-pro`). This step is the reference for step 1.

**Step 1, one input added to `c0` at a time** (each compared with `c0`):

| Variant | What is added |
|---|---|
| `c0+ent` | Wikidata entity names (title and abstract entities) for every candidate and history article |
| `c0+abs` | the full abstract of every candidate (up to 150 words) instead of the first sentence |
| `c0+log` | the reader's clicks during the logged week before the impression, with how long before (for example "3 hours earlier"), most recent last, at most 20; shown next to the history field, which is labelled "before this week, no dates" |

**Step 2 and later (decided after step 1):**
- **Cumulative prompt:** the step-1 inputs that help are combined into one prompt.
- **Then one at a time on top of it, in this order:**
  1. a longer history or a category profile for long histories;
  2. a 0–10 score per candidate instead of an order;
  3. three or four real Nov 13 impressions with their clicks as examples;
  4. the time and day of the impression;
  5. M9's order, unshuffled.

**Rule for keeping an input:**
- **Choice:** an input is kept if the LLM alone has a higher AUC than the step's reference on half A of `val_llm`. (From step 3c on, replaced by a paired test on all 2,000; see §23.)
- **Report:** the paired test on all 2,000, by history group, and fusion with M9 on half B, as in §10.
- **Multiple tests:** with several variants, one p below 0.05 can be chance. The write-up gives the number of variants tried.
- **The bar for the stack is unchanged:** an LLM input enters the stack only under §16's rule (+0.005 val AUC).

**Leakage check for `c0+log`:**
- Only clicks from impressions strictly before the impression's time, by the same user, are shown; the impression's own clicks never are.
- On dev (Nov 15) the same holds with the train-week clicks.
- On the test set (Nov 16–22) the test labels are hidden, so only clicks up to Nov 15 could be shown.

**Cost:**
- **Measured reference:** r3 cost $0.88 per 2,000 (§12).
- **Step-1 prompts are longer:** entities add a few tokens per article; full abstracts add about 25 tokens per candidate; logged clicks add up to 20 lines.
- **Estimate:** about $1–1.30 per run, so about $4–5 for steps 0–1. A 20-impression pilot per variant comes first.

## 19. Results: the input ladder, step 0 and step 1 (MiMo V2.6 Pro, M9's top 10, `val_llm`; 2026-11-30)

**Runs:**
- Four prompts (`c0`, `c0+ent`, `c0+abs`, `c0+log`) on all 2,000 impressions, setting as §18.
- **Answers:** all 8,000 ok; none repaired, salvaged or failed.
- **Files:**
  - logs `run_mimo_ladder_<p>_k10.log`, `report_mimo_ladder_<p>_k10.log`, `fusion_mimo_ladder_<p>_k10.log`, `ladder_step1_compare.log`;
  - paired tests `ladder_compare_<a>_vs_<b>[_halfB]_<metric>.csv`;
  - results `llm_<p>_k10_mimo-v2.6-pro`.

**Cost:**

| Prompt | Tokens in / out | Cost per 2,000 |
|---|---|---|
| `c0` | 955 / 32 | $0.89 |
| `c0+ent` | 1,127 / 32 | $1.04 |
| `c0+abs` | 1,032 / 32 | $0.95 |
| `c0+log` | 1,108 / 32 | $1.02 |

The four runs cost $3.90 in total; seconds per call were 2.89–2.90.

**The choice (half A, LLM order alone; M9 on half A is 0.6526):**

| Prompt | Half A AUC | Reference | Kept by §18's rule? |
|---|---|---|---|
| r3 (§10) | 0.6539 | – | – |
| `c0` | 0.6476 | r3 0.6539 | step 0: lower than r3 |
| `c0+ent` | 0.6504 | `c0` 0.6476 | yes |
| `c0+abs` | 0.6496 | `c0` 0.6476 | yes |
| `c0+log` | **0.6546** | `c0` 0.6476 | yes |

**All 2,000 impressions, paired tests (LLM order alone):**

| Comparison | AUC diff (CI; p) | nDCG@10 diff (CI; p) |
|---|---|---|
| `c0` − r3 | −0.0019 (−0.0068 to +0.0030; p = 0.57) | −0.0017 (−0.0066 to +0.0031; p = 0.90) |
| `c0+ent` − `c0` | +0.0019 (−0.0015 to +0.0053; p = 0.41) | −0.0002 (−0.0040 to +0.0037; p = 0.88) |
| `c0+abs` − `c0` | +0.0018 (−0.0021 to +0.0056; p = 0.56) | +0.0017 (−0.0021 to +0.0054; p = 0.63) |
| `c0+log` − `c0` | **+0.0054** (−0.0004 to +0.0113; p = 0.12) | **+0.0095** (+0.0029 to +0.0161; p = 0.093) |

**Against M9 (0.6602 on all 2,000; 0.6678 on half B):**

| Prompt | AUC, all 2,000 | vs M9 AUC (p) | Fusion on half B (w) | Fusion vs M9 AUC (CI; p) | Fusion vs M9 nDCG@10 (p) |
|---|---|---|---|---|---|
| r3 (§10) | 0.6606 | +0.0004 (p = 0.41) | 0.6680 (0.6) | +0.0002 (p = 0.93) | – |
| `c0` | 0.6587 | −0.0015 (p = 0.40) | 0.6713 (0.4) | +0.0035 (−0.0004 to +0.0075; p = 0.046) | −0.0005 (p = 0.22) |
| `c0+ent` | 0.6605 | +0.0003 (p = 0.61) | 0.6692 (0.6) | +0.0014 (−0.0082 to +0.0110; p = 0.38) | −0.0033 (p = 0.76) |
| `c0+abs` | 0.6604 | +0.0002 (p = 0.48) | 0.6719 (0.6) | +0.0041 (−0.0055 to +0.0137; p = 0.28) | −0.0022 (p = 0.56) |
| `c0+log` | **0.6641** | +0.0039 (p = 0.90) | **0.6754** (0.6) | **+0.0076** (−0.0021 to +0.0173; p = 0.020) | **+0.0076** (p = 0.0090) |

**By history group (AUC, LLM order alone, all 2,000; diff vs M9 with p):**

| Group | M9 | `c0` | `c0+ent` | `c0+abs` | `c0+log` |
|---|---|---|---|---|---|
| 0 | 0.5994 | 0.6143 (+0.0149; p = 0.54) | 0.6138 (+0.0144; p = 0.85) | 0.6127 (+0.0133; p = 0.81) | **0.6257 (+0.0263; p = 0.035)** |
| 1–3 | 0.6478 | 0.6505 (+0.0027; p = 0.69) | 0.6508 (+0.0030; p = 0.91) | 0.6554 (+0.0076; p = 0.85) | 0.6600 (+0.0122; p = 0.49) |
| 4–10 | 0.6688 | 0.6650 (−0.0038; p = 0.92) | 0.6713 (+0.0026; p = 0.44) | 0.6685 (−0.0003; p = 0.78) | 0.6666 (−0.0021; p = 0.92) |
| >10 | 0.7248 | 0.7048 (−0.0200; p = 0.057) | 0.7062 (−0.0186; p = 0.057) | 0.7052 (−0.0196; p = 0.024) | 0.7041 (−0.0207; p = 0.0045) |

- **`c0+log` against `c0` by group (AUC):** 0 +0.0114 (p = 0.093), 1–3 +0.0094 (p = 0.33), 4–10 +0.0016 (p = 0.65), >10 −0.0007 (p = 0.74).
- **Its fusion on half B against M9 by group (AUC):** 0 +0.0122 (p = 0.071), 1–3 +0.0204 (p = 0.18), 4–10 +0.0073 (p = 0.078), >10 −0.0080 (p = 0.85).

**Reading:**
- **The cleanup (step 0) did not help.** `c0` is level with r3 on all 2,000 (p = 0.57) and lower on half A (0.6476 against 0.6539). Neither fix is measurably useful on its own. Since the two fixes were made together, it is not known whether one helped and the other hurt.
- **Entities and full abstracts help little.** Each is about +0.002 AUC over `c0` (p = 0.41 and 0.56). Both pass §18's rule on half A, but only because `c0` is low: neither is above r3 on half A.
- **This week's clicks are the one input that clearly moves the result.**
  - On all 2,000, `c0+log` vs `c0` is +0.0054 AUC and +0.0095 nDCG@10 (the nDCG interval excludes 0; the Wilcoxon p is 0.093).
  - The gain is in the short histories: +0.011 in group 0 and +0.009 in 1–3, about 0 in 4–10 and >10. This is where the in-week clicks add the most to what the prompt knew.
  - Alone, `c0+log` is the first LLM order above M9 in group 0 by a significant margin (+0.0263, p = 0.035).
  - Fused with M9 on half B, it is the first fusion in this document clearly above M9: +0.0076 AUC (p = 0.020; the interval −0.0021 to +0.0173 still includes 0) and +0.0076 nDCG@10 (p = 0.0090).
- **The long histories stay a weakness.** Every prompt is about −0.02 below M9 in group >10 when the LLM order is used alone; fusion halves this to −0.0080 (p = 0.85).
- **Caution:**
  - **Multiple tests:** four variants in step 1, after the L3 runs of §10–17; one p near 0.02 can be chance.
  - **The data is new, not only the LLM.** No model in the stack sees in-week clicks (§18). The fusion gain may come from the clicks rather than from the LLM. The test is a control without an LLM: give M9 the same clicks as a feature (for example the MiniLM similarity and the category match between a candidate and the reader's in-week clicks) and see whether it gains as much.
  - **Not yet §16's bar.** +0.0076 is above +0.005, and no group is significantly worse, but this is half B of a 2,000-impression sample chosen among four prompts, not val AUC of the stack.

**Step 2 (by §18's rule):**
- **The combined prompt is `c0+ent+abs+log`,** since all three inputs beat `c0` on half A.
- **Estimated cost:** about $1.2 per 2,000. Entities, abstracts and clicks add 172, 77 and 153 tokens over `c0` (955), so the prompt is about 1,360 tokens in.
- **Run with it:** `r3+log`, the same in-week clicks on top of the uncleaned r3. It separates "the clicks help" from "the cleanup hurt".
- **The non-LLM control above** costs nothing in API calls and decides how the `c0+log` gain is to be read.

## 20. Input ladder, step 2, and the control without an LLM (2026-11-30)

### 20a. Control: the same in-week clicks, no LLM

**Question:** §19's `c0+log` fusion beat M9 on half B. Is that because of the LLM, or because the in-week clicks are information no stack model uses?

**Setting** (`news/llm_click_control.py`):
- **Same as the LLM:** `val_llm`, M9's top 10, the same clicks (the last 20 strictly before the impression, the list `+log` shows), and the same fusion code.
- **The order** is set by a score instead of the LLM. Ties, and readers with no in-week clicks, keep M9's order. Four scorers:
  - `cos_mean`: the cosine to the mean MiniLM vector of the clicks (title + abstract + entities, the vectors of M2–M9);
  - `cos_max`: the largest cosine to any one click;
  - `cat`: the share of clicks in the candidate's category;
  - `sub`: the share of clicks in its subcategory.
- **Choice on half A:** the scorer and the weight together, so the control chooses among 44 settings against the LLM's 11. This favours the control.
- **Files:** log `ctl_inweek_k10.log` and `ctl_inweek_k10_perscorer.log`; grid `ctl_inweek_k10.json`; tests `ctl_compare_*.csv`.

**Half A (AUC; M9 0.6526):**

| Scorer | Order alone (w = 1) | Best fusion (w) |
|---|---|---|
| `cos_mean` | 0.6433 | **0.6563 (0.3), chosen** |
| `cos_max` | 0.6420 | 0.6545 (0.3) |
| `cat` | 0.6487 | 0.6530 (0.4) |
| `sub` | 0.6558 | 0.6560 (0.6) |
| LLM `c0+log` (§19) | 0.6546 | 0.6579 (0.6) |

**All 2,000, the order alone (AUC):**

| Order | AUC | nDCG@10 |
|---|---|---|
| M9 | 0.6602 | 0.4032 |
| `cos_mean` | 0.6432 | 0.3868 |
| `cos_max` | 0.6408 | 0.3860 |
| `cat` | 0.6533 | 0.3936 |
| `sub` | 0.6596 | 0.3997 |
| LLM `c0+log` | **0.6641** | **0.4046** |

- **The chosen control order against M9:** −0.0170 AUC (p = 0.0041). By group: 0 −0.0044, 1–3 −0.0080, 4–10 −0.0139, >10 −0.0417 (p = 6e-06).
- **LLM `c0+log` against the chosen control order:** +0.0209 AUC (+0.0102 to +0.0316; p = 0.00043) and +0.0178 nDCG@10 (p = 0.00011). The LLM is ahead in every group: 0 +0.0307, 1–3 +0.0201, 4–10 +0.0118, >10 +0.0210.

**Half B, fusion with M9 (M9 0.6678 AUC, 0.4064 nDCG@10):**

| Fusion | AUC | vs M9 AUC (p) | vs M9 nDCG@10 (p) | LLM `c0+log` fusion minus this, AUC (CI; p) | same, nDCG@10 (p) |
|---|---|---|---|---|---|
| `cos_mean`, w = 0.3 (chosen) | 0.6683 | +0.0005 (p = 0.58) | +0.0012 (p = 0.52) | +0.0071 (−0.0025 to +0.0168; p = 0.0095) | +0.0064 (p = 0.017) |
| `cos_max`, w = 0.3 | 0.6678 | −0.0000 (p = 0.84) | +0.0005 (p = 0.70) | +0.0076 (−0.0020 to +0.0173; p = 0.012) | +0.0071 (p = 0.0070) |
| `cat`, w = 0.4 | 0.6673 | −0.0005 (p = 0.54) | −0.0043 (p = 0.48) | +0.0081 (−0.0013 to +0.0175; p = 0.0081) | +0.0118 (p = 0.0016) |
| `sub`, w = 0.6 | 0.6656 | −0.0022 (p = 0.12) | −0.0010 (p = 0.68) | +0.0099 (+0.0000 to +0.0197; p = 0.010) | +0.0086 (p = 0.019) |
| LLM `c0+log`, w = 0.6 (§19) | **0.6754** | +0.0076 (p = 0.020) | +0.0076 (p = 0.0090) | – | – |

- The rows other than the chosen one are for the record. They were not chosen on half A.
- **The chosen control fusion against the LLM fusion, by group (AUC):** 0 +0.0120 (p = 0.11), 1–3 +0.0229 (p = 0.038), 4–10 +0.0032 (p = 0.20), >10 −0.0080 (p = 0.87), always the LLM minus the control.

**Reading:**
- **A similarity rule does not get the gain out of the in-week clicks.** No control fusion is above M9 on half B (−0.0022 to +0.0005). The LLM fusion is above every one of them, by +0.0071 to +0.0099 AUC (p = 0.008–0.012).
- **The control's half-A gain did not hold.** Its best half-A fusion (0.6563) was close to the LLM's (0.6579), but it fell to M9's level on half B. Choosing among 44 settings on 1,000 impressions overfits.
- **So the `c0+log` gain is not explained by the new data alone,** as far as simple similarity rules on the same clicks can tell. The LLM reads the clicks in a way these rules do not.
- **Not tested:**
  - a learned model, for example M9's stack retrained with in-week-click features (similarity, category share, recency). That would be a stronger control;
  - recency: the LLM sees how long ago each click was, and the rules ignore it.

### 20b. Step 2: all inputs together, and the clicks on the uncleaned r3

**Runs:**
- **`c0+ent+abs+log`:** the cumulative prompt §18's rule gave after step 1.
- **`r3+log`:** the in-week clicks on the uncleaned r3. It separates "the clicks help" from "the cleanup hurt".
  - `prompt_parts` now accepts `r3+log`.
  - Its prompt differs from r3 only in the click block, the history label and the task line. This was checked on the two `show` impressions.
- **Setting:** as §19. All 4,000 answers ok; 20-impression pilots first.
- **Files:**
  - logs `run_`, `report_` and `fusion_mimo_ladder_<p>_k10.log`, and `ladder_step2_compare.log`;
  - tests `ladder_compare_<a>_vs_<b>[_halfB]_<metric>.csv`.

| Prompt | Tokens in / out | Cost per 2,000 |
|---|---|---|
| `c0+ent+abs+log` | 1,407 / 32 | $1.28 |
| `r3+log` | 1,104 / 32 | $1.02 |

**The choice (half A, AUC; M9 0.6526):**

| Prompt | LLM order alone | Best fusion (w) |
|---|---|---|
| r3 | 0.6539 | 0.6572 (0.6) |
| `c0` | 0.6476 | 0.6533 (0.4) |
| `c0+log` (step-2 reference) | 0.6546 | 0.6579 (0.6) |
| `c0+ent+abs+log` | 0.6507 | 0.6548 (0.4) |
| **`r3+log`** | **0.6595** | **0.6618 (0.6)** |

- **By §18's rule (LLM alone on half A),** `c0+ent+abs+log` is not kept (0.6507 < 0.6546).
- **`r3+log` is the best prompt on half A so far.** It is the reference for step 3.

**All 2,000, paired tests (LLM order alone):**

| Comparison | AUC diff (CI; p) | nDCG@10 diff (CI; p) |
|---|---|---|
| `c0+ent+abs+log` − `c0+log` | −0.0008 (−0.0051 to +0.0036; p = 0.83) | −0.0007 (−0.0052 to +0.0037; p = 0.75) |
| `r3+log` − r3 | **+0.0053** (−0.0003 to +0.0108; p = 0.025) | **+0.0074** (+0.0015 to +0.0133; p = 0.022) |
| `r3+log` − `c0+log` | +0.0017 (−0.0030 to +0.0064; p = 0.41) | −0.0004 (−0.0052 to +0.0044; p = 0.69) |

**Against M9 (all 2,000 for the order alone; half B for fusion):**

| Prompt | AUC, all 2,000 | vs M9 (p) | Fusion on half B (w) | Fusion vs M9 AUC (CI; p) | Fusion vs M9 nDCG@10 (CI; p) |
|---|---|---|---|---|---|
| `c0+log` (§19) | 0.6641 | +0.0039 (p = 0.90) | 0.6754 (0.6) | +0.0076 (−0.0021 to +0.0173; p = 0.020) | +0.0076 (−0.0021 to +0.0172; p = 0.0090) |
| `c0+ent+abs+log` | 0.6634 | +0.0031 (p = 0.65) | 0.6746 (0.4) | **+0.0068 (+0.0022 to +0.0113; p = 0.0013)** | **+0.0046 (−0.0019 to +0.0110; p = 0.0014)** |
| `r3+log` | **0.6659** | +0.0056 (p = 0.28) | 0.6740 (0.6) | +0.0062 (−0.0034 to +0.0158; p = 0.067) | +0.0043 (−0.0050 to +0.0136; p = 0.071) |

**By history group (AUC, against M9; p):**

| Group | `r3+log` alone | `r3+log` fusion (half B) | `c0+ent+abs+log` alone | `c0+ent+abs+log` fusion (half B) |
|---|---|---|---|---|
| 0 | +0.0333 (p = 0.0020) | +0.0166 (p = 0.0044) | +0.0293 (p = 0.027) | +0.0089 (p = 0.027) |
| 1–3 | +0.0103 (p = 0.48) | +0.0209 (p = 0.23) | +0.0018 (p = 0.93) | +0.0040 (p = 0.50) |
| 4–10 | +0.0018 (p = 0.35) | +0.0004 (p = 0.33) | −0.0011 (p = 0.48) | +0.0116 (p = 0.015) |
| >10 | −0.0229 (p = 0.0066) | −0.0115 (p = 0.22) | −0.0174 (p = 0.029) | +0.0025 (p = 0.27) |

**Reading:**
- **The in-week clicks help on a second prompt.** On r3, adding them gives +0.0053 AUC and +0.0074 nDCG@10 (p = 0.025 and 0.022), almost the same as on `c0` (+0.0054, +0.0095). The gain is again in group 0: +0.018 over r3 (p = 0.012).
- **The cleanup did not hurt or help measurably.** `r3+log` vs `c0+log` is +0.0017 (p = 0.41). Half A prefers `r3+log`, so the step-3 prompts build on it.
- **Entities and full abstracts add nothing once the clicks are there.** `c0+ent+abs+log` vs `c0+log` is −0.0008 (p = 0.83), at 27% more tokens.
- **All three prompts with clicks fuse above M9 on half B; no prompt without them does:**
  - +0.0076 (p = 0.020), +0.0068 (p = 0.0013, the interval +0.0022 to +0.0113 excludes 0) and +0.0062 (p = 0.067);
  - every earlier fusion with M9 was −0.0019 to +0.0041 (§10–14, §19), and every control −0.0022 to +0.0005 (§20a).
  - Three prompts sharing one input are not independent tests, but the sign is the same each time.
- **Long histories are still the weakness.** The order alone is below M9 in group >10 for every prompt (`r3+log` −0.0229, p = 0.0066). Fusion reduces it, and the combined prompt's fusion is level there (+0.0025, p = 0.27).
- **Still a val result, chosen among many settings** (see §19's caution). Under the decision of 2026-11-30, experiments continue on `val_llm`. One setting is frozen later, checked once on a fresh val sample, and then tested once on `dev_llm`.

**Cost of §19–20:** $3.90 (step 0–1) + $2.30 (step 2) + about $0.03 (step-2 pilots) = about $6.2; the control made no API calls.

**Next (step 3, on `r3+log`, one at a time, chosen on half A):**
1. a longer history or a category profile, aimed at group >10;
2. a 0–10 score per candidate;
3. Nov 13 examples;
4. the time and day of the impression;
5. M9's order, unshuffled.

The in-week clicks for empty-history readers on `val_new` (with M1 as the base) is a separate run.

## 21. Input ladder, step 3a: a longer history or a topic profile (2026-11-30)

**Question:** in group >10 the LLM order is still below M9 (§20b; `r3+log` −0.0229, p = 0.0066). The prompt shows only the last 20 history titles. Does showing more of the history close the gap?

**Runs, both on `r3+log`:**
- **`r3+log+h50`:** the last 50 history articles instead of the last 20.
- **`r3+log+prof`:** the last 20, plus one line with the 10 most frequent category / subcategory pairs of the whole history, with counts (for example "news / newsus 14; autos / autosenthusiasts 7; …").
- **Which prompts change:** both options take effect only when the history is longer than the number shown. So only the 367 impressions with more than 20 history articles get a different prompt, all in group >10; 153 of them have more than 50. The other 1,633 prompts are the `r3+log` prompts. This was checked: their prompt token counts are equal.
- **Code:**
  - `prompt_parts` accepts `h50` and `prof` on `r3+log`;
  - `needed_articles` now loads the whole history;
  - the r3 and `r3+log` prompts are byte-identical to before (checked on the two `show` impressions).
- **Setting:** as §19. All 4,000 answers ok; 20-impression pilots first.
- **Files:**
  - logs `run_`, `report_` and `fusion_mimo_ladder_<p>_k10.log`, `ladder_step3_compare.log` and `ladder_step3_noise.log`;
  - tests `ladder_compare_<a>_vs_r3+log[_halfB]_<metric>.csv`.

| Prompt | Tokens in / out | Cost per 2,000 |
|---|---|---|
| `r3+log` (§20b) | 1,104 / 32 | $1.02 |
| `r3+log+h50` | 1,189 / 32 | $1.09 |
| `r3+log+prof` | 1,126 / 32 | $1.03 |

**The choice (half A, AUC; M9 0.6526):**

| Prompt | LLM order alone | Best fusion (w) |
|---|---|---|
| `r3+log` (reference) | 0.6595 | 0.6618 (0.6) |
| `r3+log+h50` | 0.6599 | 0.6623 (0.7) |
| `r3+log+prof` | 0.6596 | 0.6621 (0.6) |

**All 2,000 and half B, against `r3+log`:**

| Comparison | AUC diff (CI; p) | nDCG@10 diff (CI; p) |
|---|---|---|
| `r3+log+h50` − `r3+log`, order alone, all 2,000 | −0.0001 (−0.0032 to +0.0030; p = 0.75) | −0.0008 (−0.0043 to +0.0028; p = 0.93) |
| `r3+log+prof` − `r3+log`, order alone, all 2,000 | +0.0008 (−0.0017 to +0.0034; p = 0.62) | +0.0007 (−0.0021 to +0.0035; p = 0.71) |
| `r3+log+h50` − `r3+log`, fusion, half B | −0.0005 (−0.0055 to +0.0046; p = 0.45) | +0.0026 (−0.0036 to +0.0087; p = 0.49) |
| `r3+log+prof` − `r3+log`, fusion, half B | +0.0010 (−0.0024 to +0.0045; p = 0.73) | +0.0001 (−0.0039 to +0.0040; p = 0.97) |

**Only the 367 impressions whose prompt changed (LLM order alone):**

| Comparison | AUC | AUC diff (CI; p) | nDCG@10 diff (CI; p) |
|---|---|---|---|
| `r3+log+h50` − `r3+log` | 0.7149 vs 0.7132 | +0.0017 (−0.0079 to +0.0112; p = 0.53) | +0.0006 (−0.0109 to +0.0122; p = 0.52) |
| `r3+log+prof` − `r3+log` | 0.7110 vs 0.7132 | −0.0022 (−0.0128 to +0.0083; p = 0.69) | −0.0023 (−0.0129 to +0.0082; p = 0.68) |
| `r3+log+h50` − M9 | 0.7149 vs 0.7308 | −0.0159 (−0.0341 to +0.0022; p = 0.41) | −0.0211 (−0.0430 to +0.0008; p = 0.051) |
| `r3+log+prof` − M9 | 0.7110 vs 0.7308 | −0.0198 (−0.0360 to −0.0037; p = 0.042) | −0.0241 (−0.0449 to −0.0033; p = 0.013) |

**Against M9:**
- **The order alone, all 2,000:** `r3+log+h50` 0.6658 (+0.0056, p = 0.16) and `r3+log+prof` 0.6667 (+0.0065, p = 0.41).
- **In group >10:** −0.0207 (p = 0.046) and −0.0248 (p = 0.00097), against −0.0229 for `r3+log`.
- **Fusion on half B:** 0.6735 (w = 0.7; +0.0057, p = 0.068) and 0.6750 (w = 0.6; +0.0072, p = 0.070), against 0.6740 for `r3+log`.

**Run-to-run noise (a by-product).** On the 1,633 impressions with an unchanged prompt, the new runs repeat `r3+log` with the same prompt and the same shown order:

| Repeat of the same prompt | Identical full order | AUC diff (CI; p) | Impressions whose AUC differs |
|---|---|---|---|
| `h50` run vs `r3+log` run | 476 of 1,633 (29.1%) | −0.0005 (−0.0036 to +0.0027; p = 0.95) | 20.5% |
| `prof` run vs `r3+log` run | 850 of 1,633 (52.1%) | +0.0015 (−0.0006 to +0.0036; p = 0.30) | 12.5% |

- **The top item** is the same in 1,450 (`h50`) and 1,538 (`prof`) of the 1,633. All three runs agree on the full order in 369.
- **The cause:** the model is not deterministic through the API with these settings. The mean AUC moves by up to 0.0015 between repeats, with a CI of about ±0.003.

**Reading:**
- **Neither a longer history nor a topic profile helps.**
  - On the 367 impressions where the prompt changed, the differences against `r3+log` are +0.0017 and −0.0022 AUC (p = 0.53 and 0.69). That is the same size as the repeat noise.
  - Group >10 stays about 0.02 AUC below M9.
- **So the gap in long histories is not about how much history the prompt shows.** The LLM sees 50 titles, or a summary of all of them, and still ranks below M9. M9 learns from the whole history and from click data across all users; one read of the titles does not match that.
- **The §18 rule taken literally keeps both** (0.6599 and 0.6596 > 0.6595). But the margins, 0.0004 and 0.0001, are far below the run-to-run noise above. They are treated as ties, and the reference stays `r3+log`, which is the cheapest of the three.
  - **For the rest of step 3,** an input counts as better only if its half-A gain is larger than this noise. This rule is set now, before steps 3b–3e are run.
- **The noise also bears on earlier comparisons.**
  - Differences between prompts of about 0.002 AUC or less (§19–21) are within repeat noise.
  - The in-week-click gains (+0.0053 and +0.0054 AUC, p = 0.025 for r3) are about three times the largest repeat difference. The control comparison (§20a, +0.007 to +0.010) is larger still.
  - For the pre-registration, the frozen setting should be run more than once, or the test should state that it is one draw.

**Cost of step 3a:** $1.09 + $1.03 = $2.12, plus the pilots.

**Next (step 3, still on `r3+log`):**
1. a 0–10 score per candidate;
2. Nov 13 examples;
3. the time and day of the impression;
4. M9's order, unshuffled.

## 22. Input ladder, step 3b: a 0–10 score per candidate (2026-11-30)

**Question:** the LLM currently returns only an order, so fusion gives it the same weight on every impression. Would scores let it signal confidence (one clear favourite vs a guess), and would scores alone rank better?

**Format:**
- **The first format failed in the pilot.** It was `+score`: the ranking plus a separate `"scores"` list in candidate order. The model wrote the scores in its ranking order instead (8, 7, 6, 5, …), so they did not line up with the candidates. The correlation with the ranking was 0.358, from `pilot_ladder_step3b_r3+log+score.log`. That format is kept in the code only so the pilot cache can be reproduced.
- **The format used is `+sc`.** The ranking is a list of `{"candidate", "score"}` pairs, most likely first, with a whole-number score from 0 to 10.
  - The prompt says scores do not increase down the list, and to give the same score to candidates the model cannot tell apart.
  - The JSON schema enforces the pairs.
  - The rest of the prompt is `r3+log`; the r3 and `r3+log` prompts are byte-identical to before.

**Scoring two ways from the same 2,000 answers:**
- **Ranking** (`llm_r3+log+sc_k10_mimo-v2.6-pro`): as every earlier prompt.
- **Scores** (`LLM_RERANK_SIGNAL=scores`, suffix `_sc`): candidates sorted by score, with ties in M9's order. In fusion, tied scores share their mean rank, so M9 decides between them.

**Setting:** as §19. All 2,000 answers ok.
- The scores never increase down the ranking.
- On average 6.64 distinct values per impression; all equal in 0.1%.
- Correlation with the ranking 0.989.
- Tokens in / out 1,167 / 145 (the model pretty-prints the JSON).
- $1.27 per 2,000 (with the `+sc` pilot), plus $0.01 for the `+score` pilot.

**Files:**
- logs `report_`, `fusion_mimo_ladder_r3+log+sc[_sc]_k10.log` and `ladder_step3b_compare.log`;
- tests `ladder_compare_r3+log+sc[-scores]_vs_<b>[_halfB]_<metric>.csv`.

**The choice (half A, AUC; M9 0.6526):**

| Prompt / signal | LLM alone | Best fusion (w) |
|---|---|---|
| `r3+log` (reference) | 0.6595 | 0.6618 (0.6) |
| `r3+log+sc`, ranking | 0.6620 | 0.6640 (0.7) |
| `r3+log+sc`, scores | 0.6626 | 0.6646 (0.7) |

**All 2,000 and half B:**

| Comparison | AUC diff (CI; p) | nDCG@10 diff (CI; p) |
|---|---|---|
| ranking − `r3+log`, alone, all 2,000 | −0.0013 (−0.0052 to +0.0027; p = 0.83) | +0.0012 (−0.0025 to +0.0049; p = 0.78) |
| scores − `r3+log`, alone, all 2,000 | −0.0000 (−0.0041 to +0.0040; p = 0.26) | +0.0026 (−0.0011 to +0.0062; p = 0.19) |
| ranking − `r3+log`, fusion, half B | −0.0047 (−0.0111 to +0.0017; p = 0.90) | +0.0011 (−0.0051 to +0.0072; p = 0.80) |
| scores − `r3+log`, fusion, half B | −0.0036 (−0.0101 to +0.0029; p = 0.72) | +0.0021 (−0.0041 to +0.0082; p = 0.48) |
| **scores − ranking (same answers), alone, all 2,000** | **+0.0012 (+0.0000 to +0.0024; p = 0.0067)** | **+0.0014 (+0.0005 to +0.0022; p = 0.0013)** |
| scores − ranking (same answers), fusion, half B | +0.0012 (−0.0005 to +0.0028; p = 0.27) | +0.0010 (−0.0010 to +0.0029; p = 0.46) |

**Against M9:**

| | Alone, all 2,000 (p) | Group >10, alone (p) | Fusion, half B (w; p) |
|---|---|---|---|
| `r3+log` (§20b) | 0.6659 (+0.0056; p = 0.28) | −0.0229 (p = 0.0066) | 0.6740 (0.6; +0.0062, p = 0.067) |
| ranking | 0.6646 (+0.0044; p = 0.21) | −0.0240 (p = 0.0027) | 0.6693 (0.7; +0.0015, p = 0.17) |
| scores | 0.6658 (+0.0056; p = 0.17) | −0.0222 (p = 0.0062) | 0.6704 (0.7; +0.0026, p = 0.10) |

**Do the scores carry confidence?** (descriptive, no tests; `ladder_step3b_compare.log`)
- **The scores are a countdown more than a judgment.**
  - The top score is 8 in 53.6% of impressions, and 7–9 in 85.8%.
  - The gap between the first and second score is 1 in 70.6% and 0 in 5.2%.
- **They do not flag the weak group.**
  - Group >10, where the LLM is furthest below M9, has the highest mean top score (7.99, against 7.10–7.64 in the other groups).
  - Its gaps are about as large as elsewhere (mean 1.20, against 1.26–1.37).
- **A larger gap goes with a better LLM, but weakly.** Over all impressions, LLM minus M9 is:

  | Gap | n | LLM minus M9 |
  |---|---|---|
  | 0 | 103 | +0.0147 |
  | 1 | 1,413 | −0.0028 |
  | 2 | 372 | +0.0172 |
  | 3 or more | 61 | +0.0768 |

  - In group >10 it is −0.0323 at gap 1 (n = 350) and −0.0042 at gap 2 (n = 89).
  - The cells are small and the pattern is not regular across groups.

**Reading:**
- **Not kept.** Half A favours `+sc` (+0.0025 for the ranking, +0.0031 for the scores), but neither gain holds:
  - on all 2,000 the differences against `r3+log` are −0.0013 and −0.0000;
  - on half B the fusions are 0.0047 and 0.0036 below `r3+log`'s.
- **The half-A gain is itself a sign of noise.** The `+sc` ranking differs from `r3+log` only in the answer format, yet it moved half A by +0.0025. Half-A differences of this size can come from a new run alone, so the §21 rule (beat the reference by more than the noise) should be read with that in mind. The reference stays `r3+log`.
- **Scores beat the ranking from the same answers, by a little.** +0.0012 AUC and +0.0014 nDCG@10 (p = 0.0067 and 0.0013). This comparison is free of run noise, because both come from the same answers. The gain comes from ties, where M9 decides; it is too small to matter on its own.
- **The hoped-for confidence signal is mostly not there.** The model gives about the same top score and gap everywhere, including where it is weakest. Score-weighted fusion does no better than rank fusion on half B (+0.0012, p = 0.27).

**Cost of step 3b:** $1.27 + $0.01 = $1.28. Steps 0–3b together: about $9.6 (§19–20 about $6.2, §21 $2.12, §22 $1.28, plus pilots).

**Next (step 3, still on `r3+log`):**
1. Nov 13 examples;
2. the time and day of the impression;
3. M9's order, unshuffled.

## 23. Input ladder, step 3e: M9's order shown, unshuffled (2026-12-01)

**Question:** the LLM is below M9 in group >10, where M9 is strongest. Every earlier prompt shows the 10 candidates in a shuffled order, so the LLM never learns what M9 thinks. If it sees M9's order and is told so, does it defer to M9 where M9 is strong and change the order only where it has a reason?

**Prompt `+m9o`:**
- The candidates are listed in M9's order (its first choice first), not shuffled.
- The candidate header reads "Candidates, in the order the site's current recommender ranks them for this reader (its first choice first):".
- The rest is `r3+log`.
- The shuffle is still drawn, so the random generator's state is as before; the r3 and `r3+log` prompts are byte-identical to before.

**Setting:** as §19.
- All 2,000 answers ok, after one retry of 7 impressions that failed with a server error (502) in the first run.
- Tokens in / out 1,124 / 32; 2.86 s per call; $1.03 per 2,000.

**Files:**
- logs `run_mimo_ladder_r3+log+m9o_k10[_retry].log`, `report_` and `fusion_mimo_ladder_r3+log+m9o_k10.log`, `ladder_step3e_compare.log`, `ladder_step3e_halfB_alone.log`;
- tests `ladder_compare_r3+log+m9o_vs_r3+log[_halfB|_halfB_alone]_<metric>.csv`.

**The choice (half A, AUC; M9 0.6526):**

| Prompt | LLM alone | Best fusion (w) |
|---|---|---|
| `r3+log` (reference) | 0.6595 | 0.6618 (0.6) |
| `r3+log+m9o` | 0.6667 | 0.6670 (0.7) |

**Against `r3+log`, outside half A:**

| Comparison | AUC diff (CI; p) | nDCG@10 diff (CI; p) |
|---|---|---|
| alone, all 2,000 | +0.0026 (−0.0024 to +0.0077; p = 0.35) | +0.0040 (−0.0015 to +0.0095; p = 0.11) |
| alone, half B | −0.0019 (−0.0080 to +0.0042; p = 0.92) | −0.0010 (−0.0090 to +0.0070; p = 0.89) |
| fusion, half B | −0.0044 (−0.0107 to +0.0018; p = 0.27) | −0.0021 (−0.0095 to +0.0054; p = 0.55) |

By group, alone, all 2,000 (AUC, `+m9o` minus `r3+log`): 0 −0.0095 (p = 0.37), 1–3 +0.0037 (p = 0.42), 4–10 +0.0097 (p = 0.33), >10 +0.0066 (p = 0.41).

**Against M9:**

| | Alone, all 2,000 (p) | Group 0, alone (p) | Group >10, alone (p) | Fusion, half B (w; p) |
|---|---|---|---|---|
| `r3+log` (§20b) | 0.6659 (+0.0056; p = 0.28) | – | −0.0229 (p = 0.0066) | 0.6740 (0.6; +0.0062, p = 0.067) |
| `r3+log+m9o` | 0.6685 (+0.0083; p = 0.14) | +0.0238 (p = 0.0059) | −0.0162 (p = 0.0078) | 0.6696 (0.7; +0.0018, p = 0.53) |

**Does the LLM follow M9 more?** (descriptive, `ladder_step3e_compare.log`; ranks among the 10 shown)

| | First pick = M9's first | Mean Kendall tau with M9 | Identical order | M9 rank of the LLM's first pick |
|---|---|---|---|---|
| `r3+log` (shuffled) | 0.378 | 0.305 | 0.052 | 3.26 |
| `r3+log+m9o` | 0.436 | 0.428 | 0.056 | 2.71 |

By group, the mean tau rises from 0.233 to 0.346 (group 0), 0.311 to 0.421 (1–3), 0.353 to 0.481 (4–10) and 0.325 to 0.465 (>10).

**Reading:**
- **The model does not copy M9.** It keeps M9's exact order in 5.6% of impressions and M9's first choice first in 43.6%. Seeing M9's order moves it towards M9 by about the same amount in every group (tau +0.11 to +0.14). It does not defer more where M9 is strongest.
- **Group >10 narrows a little but stays below M9.** −0.0162 (p = 0.0078), against −0.0229 for `r3+log`; the change against `r3+log` there is +0.0066 (p = 0.41), not significant. Group 0, where M9 is weakest, loses −0.0095 against `r3+log` (p = 0.37), so the hint costs a little where the LLM was most useful.
- **The half-A gain does not hold.** Half A gives +0.0072 over `r3+log`, about three times the run-to-run noise of §21. So `+m9o` passes the letter of the §21 rule. But:
  - on all 2,000 the gain is +0.0026 (p = 0.35);
  - on half B it is −0.0019 alone and −0.0044 in fusion;
  - its fusion on half B is no longer above M9 (+0.0018, p = 0.53; `r3+log` +0.0062, p = 0.067).
- **What this says about the keep rule.** The §21 rule only covers run noise on the same impressions. Half A and half B are different impressions, and on 1,000 impressions a paired AUC difference has a CI of about ±0.006 (the half-B rows above). So half A alone cannot separate two prompts that differ by less than about 0.006. This is the second step in a row (after §22) where a half-A gain was gone on half B.
- **Recommendation: not kept; the reference stays `r3+log`.** Whether to keep it, and whether to change the keep rule for the rest of step 3, is the user's decision (see below).

**Cost of step 3e:** $1.03 (the pilot included; the 7 failed calls cost nothing). Steps 0–3e together: about $10.6.

**Decision (user, 2026-12-01): the keep rule from step 3c on.**
- **Choice:** an input is kept if the LLM order alone beats `r3+log` on all 2,000 `val_llm` impressions in AUC, with a paired Wilcoxon p below 0.05.
- **Report:** as before, by history group, and fusion with M9 on half B (the weight still chosen on half A).
- **Held-out check:** half B was used for choosing in this rule, so it is no longer untouched for the input choice. The fresh val sample before the freeze (§18) is the held-out check for whatever prompt is frozen.
- **Not applied backwards:** steps 0–3e keep their recorded decisions. Under this rule none of the step-3 inputs would have been kept either (3a: −0.0001 and +0.0008; 3b: −0.0013; 3e: +0.0026, p = 0.35).

**Next (step 3, still on `r3+log`):**
1. Nov 13 examples;
2. the time and day of the impression.

## 24. Input ladder, step 3c: four Nov 13 impressions as examples (2026-12-01)

**Question:** the prompt describes the task but never shows what a click looks like on this site. Do a few real impressions of other readers, with the article each one clicked, help the LLM rank?

**Prompt `+ex`:**
- Before the reader, the prompt shows four real Nov 13 impressions of other readers as examples, the same four in every prompt.
- **Selection** (`example_rows`, seed 42): one impression per history group (0, 1–3, 4–10, >10), among Nov 13 impressions with exactly 10 candidates and exactly one click, from users who are not in `val_llm`. Nov 13 is a training day, so nothing from Nov 14 is shown.
- **Each example** is in the `r3+log` format: the history (at most 10 articles) and the in-week clicks before it (at most 10), then its 10 candidates in a shuffled order (seed 42 + impression id) with title, category, first sentence and click counts, then "Clicked: [n]".
- The rest is `r3+log`; the r3 and `r3+log` prompts are byte-identical to before.

**Setting:** as §19, judged by the §23 rule (all 2,000 against `r3+log`, paired test).
- All 2,000 answers ok.
- Tokens in / out 5,241 / 32 (the examples add about 4,100 tokens); 2.67 s per call; $4.62 per 2,000, the pilot included.

**Files:**
- logs `pilot_ladder_step3c_r3+log+ex.log`, `run_`, `report_` and `fusion_mimo_ladder_r3+log+ex_k10.log`, `ladder_step3c_compare.log`;
- tests `ladder_compare_r3+log+ex_vs_r3+log[_halfB|_halfB_alone]_<metric>.csv`.

**Against `r3+log` (the keep rule):**

| Comparison | AUC diff (CI; p) | nDCG@10 diff (CI; p) |
|---|---|---|
| **alone, all 2,000** | **−0.0035 (−0.0086 to +0.0015; p = 0.56)** | −0.0023 (−0.0074 to +0.0029; p = 0.36) |
| alone, half B | −0.0057 (−0.0132 to +0.0018; p = 0.54) | −0.0057 (−0.0135 to +0.0021; p = 0.14) |
| fusion, half B | −0.0065 (−0.0141 to +0.0011; p = 0.50) | −0.0042 (−0.0119 to +0.0035; p = 0.15) |

By group, alone, all 2,000 (AUC): 0 −0.0119 (p = 0.47), 1–3 −0.0003 (p = 0.97), 4–10 −0.0030 (p = 0.90), >10 +0.0010 (p = 0.76).

Half A, for the record: alone 0.6581 (`r3+log` 0.6595), best fusion 0.6602 at w = 0.7 (`r3+log` 0.6618 at 0.6).

**Against M9:**

| | Alone, all 2,000 (p) | Group 0, alone (p) | Group >10, alone (p) | Fusion, half B (w; p) |
|---|---|---|---|---|
| `r3+log` (§20b) | 0.6659 (+0.0056; p = 0.28) | – | −0.0229 (p = 0.0066) | 0.6740 (0.6; +0.0062, p = 0.067) |
| `r3+log+ex` | 0.6623 (+0.0021; p = 0.36) | +0.0214 (p = 0.0075) | −0.0218 (p = 0.0087) | 0.6675 (0.7; −0.0003, p = 0.24) |

**Does the model copy the examples?** (descriptive, `ladder_step3c_compare.log`)
- The four examples have 30 distinct candidate articles: 3 clicked and 27 shown but not clicked. Of the 17,922 candidate slots the LLM ranks, 122 are one of these articles (0.7%), so copying cannot explain the result.
- Where they appear, the model moves them up a little, both the clicked ones (mean rank 5.67 to 3.67, 3 slots) and the ones not clicked (4.63 to 4.26 over 119 slots; paired over 114 impressions, −0.37). Merely appearing in the prompt seems to make an article look more likely; whether it was clicked plays no visible part.

**Reading:**
- **Not kept.** The examples make the LLM slightly worse than `r3+log` on every overall measure (all 2,000 −0.0035, half B −0.0057, fusion −0.0065), none of it significant. The fusion on half B falls back to M9's level (−0.0003).
- **The loss is in readers with no history** (−0.0119 against `r3+log`), the group where the LLM was most useful; the long-history gap to M9 is unchanged (−0.0218).
- **Four examples are a very thin signal.** Each shows one click among 10 articles, so the model can learn little about this site's readers from them. They take about 80% of the prompt, which may dilute the reader's own history and clicks.
- **The most expensive input so far** ($4.62 per 2,000, against $1.02 for `r3+log`) and the only one that pushed every measure below the reference.

**Cost of step 3c:** $4.62. Steps 0–3e together: about $15.2.

**Next (step 3, still on `r3+log`):** the time and day of the impression (step 3d), the last item of step 3.

## 25. Input ladder, step 3d: the time and day of the impression; step 3 closed (2026-12-01)

**Question:** news interest changes over the day (morning headlines, evening entertainment). Does the LLM rank better if it knows when the reader is on the site?

**Prompt `+td`:**
- A first line gives the weekday, date and clock time of the impression from the MIND log, for example "The reader is on the site on Thursday, November 14, at 06:59 (24-hour clock)."
- The log does not give a time zone, so the prompt gives none.
- On `val_llm` every impression is on Thursday, Nov 14, so only the hour varies. The hours cover the whole day, with most impressions between 08:00 and 15:00.
- The rest is `r3+log`; the r3 and `r3+log` prompts are byte-identical to before.

**Setting:** as §19, judged by the §23 rule. All 2,000 answers ok. Tokens in / out 1,131 / 32; 2.72 s per call; $1.04 per 2,000, the pilot included.

**Files:**
- logs `pilot_ladder_step3d_r3+log+td.log`, `run_`, `report_` and `fusion_mimo_ladder_r3+log+td_k10.log`, `ladder_step3d_compare.log`;
- tests `ladder_compare_r3+log+td_vs_r3+log[_halfB|_halfB_alone]_<metric>.csv`.

**Against `r3+log` (the keep rule):**

| Comparison | AUC diff (CI; p) | nDCG@10 diff (CI; p) |
|---|---|---|
| **alone, all 2,000** | **−0.0000 (−0.0037 to +0.0036; p = 0.39)** | −0.0013 (−0.0054 to +0.0027; p = 0.18) |
| alone, half B | +0.0006 (−0.0038 to +0.0050; p = 0.40) | −0.0008 (−0.0065 to +0.0050; p = 0.32) |
| fusion, half B | +0.0009 (−0.0043 to +0.0061; p = 0.80) | +0.0019 (−0.0043 to +0.0080; p = 0.96) |

- **By group** (alone, all 2,000, AUC): 0 −0.0009, 1–3 +0.0035, 4–10 −0.0011, >10 −0.0017; no p below 0.4.
- **The one line changes the answers less than any earlier input.** The LLM order is better than `r3+log`'s in 13.0% of impressions and worse in 14.0%; for `+ex` and `+m9o` it was 18–21% each way.
- **Half A, for the record:** alone 0.6589 (`r3+log` 0.6595), best fusion 0.6611 at w = 0.7 (`r3+log` 0.6618 at 0.6).

**Against M9:**
- Alone, all 2,000: 0.6658 (+0.0056, p = 0.49).
- Group 0: +0.0324 (p = 0.0060). Group >10: −0.0245 (p = 0.0033).
- Fusion on half B: 0.6749 (w = 0.7; +0.0071, p = 0.14), close to `r3+log`'s +0.0062.

**By the hour of the impression** (descriptive, `ladder_step3d_compare.log`; AUC, `+td` minus `r3+log`):

| Hours | n | `+td` minus `r3+log` | `+td` minus M9 |
|---|---|---|---|
| 00–05 | 217 | −0.0078 | +0.0037 |
| 06–11 | 879 | −0.0043 | −0.0022 |
| 12–17 | 703 | +0.0055 | +0.0075 |
| 18–23 | 201 | +0.0075 | +0.0352 |

The night and evening cells are small, and the sign changes over the day without a clear reason. Not a finding.

**Reading:**
- **Not kept.** Knowing the time does not change the ranking in any measurable way (−0.0000 on all 2,000).
- **One day only.** A weekday effect cannot be seen on a single Thursday; dev (Friday, Nov 15) would not show one either. If time matters, it would have to come from the hour, and the model does not use it.

**Cost of step 3d:** $1.04. Steps 0–3 together: about $16.2.

### Step 3 in one table (each input added to `r3+log`, LLM order alone, all 2,000; AUC)

| Step | Input | vs `r3+log` (p) | Kept |
|---|---|---|---|
| 3a | last 50 history articles (`+h50`) | −0.0001 (0.75) | no |
| 3a | topic profile of the whole history (`+prof`) | +0.0008 (0.62) | no |
| 3b | 0–10 score per candidate (`+sc`), ranking / scores | −0.0013 (0.83) / −0.0000 (0.26) | no |
| 3c | four Nov 13 impressions as examples (`+ex`) | −0.0035 (0.56) | no |
| 3d | time and day of the impression (`+td`) | −0.0000 (0.39) | no |
| 3e | M9's order, unshuffled (`+m9o`) | +0.0026 (0.35) | no |

**Step 3 closed. `r3+log` stays the prompt.** Of all inputs tried in §19–25, only the reader's in-week clicks moved the results. Long histories (group >10) stay about 0.02 below M9 whatever is added.

**Next (outside the ladder, before the freeze; §18):**
1. A stronger learned control: M9 retrained with in-week-click features. Is the clicks' gain the LLM's or the data's?
2. A fresh val sample to check `r3+log` and its fusion.
3. The LLM pre-registration: repeated runs or "one draw"; then one `dev_llm` run.
