# 23. Semantic IDs for news: what the movie study teaches, where MIND could use them, and the plan

**Date:** 2026-12-01 · **Status:** analysis (§3) run; plan (§4–6) written before any semantic-ID model was built; S1 done (§7); S2 run (§8–9): no variant kept, S3 not run; S4 run (§10–11): no semantic-ID prior kept, the raw-vector prior passes; S5 pre-registration frozen and run on dev (§12): neither hypothesis confirmed, the prior is level with popularity; plan A, IDs as the only article input, run (§13–14): IDs lose about 0.01 AUC against the MiniLM vector and are level with the MIND categories; audit (§15, 2026-12-02): two statements corrected, no result changes; the "both" design (article vectors + semantic-ID prefixes) planned (§16) and run (§17): semantic IDs pass against article vectors and the random control, but the article vectors cost 0.011 AUC, so no variant beats the reference · **Code:** `news/sid_analysis.py` · **Outputs:** `output/news/analysis/sid/` (`A_structure.csv`, `B_coverage.csv`, `C_cold_prior_metrics.csv`, `C_cold_prior_slot_auc_by_band.csv`, `D_reader_groups.csv`, `sid_analysis.log`, cluster assignments) · **Builds on:** movie docs 19, 27–34 and report chapter 8; news docs 05 (N7), 07, 16, 19, 22

---

## 1. What the movie study found (docs 27–34, report ch. 8)

| Use of the IDs | Movie result | Lesson for news |
|---|---|---|
| Similarity measure (use 1) | content IDs 0.396 NDCG@10, below the embedding they come from (0.400) and below popularity (0.559) | an ID is a compressed copy of a vector; the vector itself is at least as good |
| Features of the learned ranker (use 2) | no gain from any source (−0.009 to +0.004) | the ranker already has the full vectors; the news stack already has MiniLM similarities |
| Item representation in a trained model (use 3) | IDs alone far below atomic IDs; atomic + IDs ≈ atomic; all below popularity | weak models; the comparison must be made in a model that is already strong |
| New items (doc 31) | content IDs 0.264 vs random 0.088, below the raw embedding (0.309) | new items need content; IDs alone do not beat the vector |
| **Rating prediction, rare films (doc 34, pre-registered)** | **atomic + ID tokens (the "both" design) −0.021 RMSE on films with 0–20 ratings, no loss on popular films** | **the one positive result: items with little data inherit what their group's tokens learned** |
| Source of the vectors (docs 30, 33) | rating-based IDs beat content IDs by about 0.10, but only for films with data | click-based IDs cannot cover new articles |
| Hierarchy (doc 33) | flat clusters at least as good as residual codes | test flat clusterings next to the residual code |
| Seeds | the k-means seed alone moved NDCG@10 by up to 0.04 | several k-means seeds per setting |

**In one sentence:** semantic IDs did not help as a similarity or as extra features next to the vectors they come from, but they did help a learned model share what it learns between items with little data.

## 2. Why news is a better case than movies

- **News is the extreme case of items with little data.** On Nov 14, 36.5% of candidate slots are articles with no clicks on earlier days (doc 07), and articles live one or two days. Movies had a fixed catalog of 1,957 films.
- **A hand-made two-level ID already worked here.** MIND's category and subcategory are a two-level semantic ID written by editors. In doc 16 a learned vector for each of them was the biggest single-model gain since popularity: +0.0073 AUC, 3–5 times the seed spread. That is exactly the movie "both" design: per-article inputs plus shared group tokens.
- **Open question:** do data-driven groups from the article text carry more than the editors' 18 categories and 293 subcategories?

## 3. Analysis of MIND (Nov 14, before any model; `news/sid_analysis.py`)

**Set-up:**
- **Groupings:**
  - MIND category (18 groups) and subcategory (293);
  - flat k-means of the MiniLM article vectors with k = 64, 256, 1024 and 4096 (faiss, spherical, seed 42), fitted on the 101,527 articles of the train split;
  - a random assignment into 1,024 groups as the chance reference.
- **Group statistics** come from the fit days (Nov 9–13: 66.1 million showings, click rate 0.0410), with the article itself left out.
- **Scope:** read-only analysis of Nov 14; no model is trained, and dev is not touched.
- **One k-means seed only.** The movie study saw large seed effects, so the cluster rows are indicative.

### 3A. Do content groups carry click rates?

Weighted correlation between an article's own click rate and its group's click rate (the article left out), for the 6,044 fit-day articles with at least 200 showings:

| Grouping | Groups | Median articles per group | Correlation |
|---|---|---|---|
| category | 18 | 3,685 | 0.136 |
| subcategory | 293 | 20 | 0.262 |
| k-means 64 | 64 | 1,916 | 0.161 |
| k-means 256 | 256 | 476.5 | 0.498 |
| **k-means 1024** | 1,024 | 117 | **0.516** |
| k-means 4096 | 4,096 | 27 | 0.409 |
| random 1024 | 1,024 | 127 | −0.080 |

**Content clusters of a few hundred to a thousand groups explain an article's click rate about twice as well as the editors' subcategories** (0.50–0.52 against 0.26), and far above chance. This is the information a learned group token could pick up for new articles.

### 3B. Coverage

- With k ≤ 1024, almost every Nov 14 candidate's group has clicks on the fit days: at least 98% in every band, including never-seen articles.
- At k = 4096 it is 92–97%.
- So a new article can always inherit something, except at the finest level.

### 3C. The group as the popularity prior of a new article (single-feature rankers, all 431,517 Nov 14 impressions)

`cum_ctr` pulls an article's click rate towards the overall rate with 10 fake showings. Here the overall rate is replaced by the group's rate, or by the similarity-weighted rate of the 20 nearest fit-day articles (the raw-vector reference).

| Score | AUC | nDCG@10 | AUC, empty histories |
|---|---|---|---|
| `cum_ctr` (M1) | 0.6076 | 0.3309 | 0.6049 |
| prior: category | 0.6118 | 0.3326 | 0.6092 |
| prior: subcategory | 0.6103 | 0.3318 | 0.6089 |
| prior: k-means 64 | 0.6134 | 0.3336 | 0.6112 |
| prior: k-means 256 | 0.6025 | 0.3280 | 0.6009 |
| prior: k-means 1024 | 0.6079 | 0.3319 | 0.6048 |
| prior: k-means 4096 | 0.6103 | 0.3313 | 0.6078 |
| prior: random 1024 | 0.5930 | 0.3168 | 0.5895 |
| **prior: 20 nearest vectors** | **0.6138** | **0.3347** | **0.6121** |
| M9 (three-level stack), for reference | 0.7007 | 0.4292 | 0.6003 |

Slot AUC of clicked articles, by how much the article itself had been seen (share of the impression's non-clicked candidates ranked below it):

| Score | never seen (7.5% of clicks) | shown, never clicked (27.4%) | 1–4 clicks (30.5%) | 5–19 (6.5%) | 20+ (28.1%) |
|---|---|---|---|---|---|
| `cum_ctr` | 0.7231 | 0.3300 | 0.6988 | 0.8043 | 0.6986 |
| prior: k-means 1024 | 0.5366 | 0.3805 | 0.6989 | 0.7991 | 0.7022 |
| prior: 20 nearest vectors | 0.6605 | 0.3637 | 0.7017 | 0.8030 | 0.7012 |
| M9 | 0.7614 | 0.6296 | 0.7221 | 0.7545 | 0.7339 |

**Reading:**
- **As a fixed prior, the clusters do not help, and the fine ones hurt never-seen articles** (0.7231 → 0.5366 at k = 1024).
  - A group's rate is an average over older articles, and older articles are clicked less (doc 07: 4.4% at 6–24 h, 2.4% after two days).
  - So the prior marks fresh articles down. The overall rate, which is the same for every never-seen article, does not.
  - **The group signal is confounded with article age, and with stories that end** (3A measured articles of the same days; 3C carries rates to the next day).
- **The coarse priors help a little,** most for empty histories: k-means 64 or the nearest vectors +0.006–0.007 AUC over `cum_ctr`. These are descriptive single-run, in-sample numbers over 11 scores tried.
- **Where M9 is weak:**
  - articles shown on earlier days but never clicked (slot AUC 0.6296; 27.4% of clicks);
  - articles with 5–19 clicks, where `cum_ctr` alone beats it (0.8043 against 0.7545);
  - empty histories, where it is below `cum_ctr` (0.6003 against 0.6049).

### 3D. Do readers click again in the groups they clicked before? (50,000 random Nov 14 impressions)

| Grouping | Source | Clicks whose group matches the source | Click rate, match / no match | Lift |
|---|---|---|---|---|
| category | history | 79.1% | 0.044 / 0.027 | 1.62 |
| subcategory | history | 52.6% | 0.056 / 0.029 | 1.91 |
| k-means 64 | history | 56.8% | 0.054 / 0.028 | 1.91 |
| k-means 256 | history | 36.0% | 0.066 / 0.032 | 2.08 |
| k-means 1024 | history | 19.6% | 0.086 / 0.034 | 2.50 |
| k-means 4096 | history | 9.1% | 0.096 / 0.037 | 2.62 |
| random 1024 | history | 4.3% | 0.049 / 0.039 | 1.28 |
| subcategory | in-week clicks | 31.1% | 0.066 / 0.033 | 1.98 |
| k-means 1024 | in-week clicks | 8.8% | 0.087 / 0.037 | 2.33 |

- **Content groups mark a reader's interests as well as the editors' labels do, with fewer groups.** 64 clusters match the lift of 293 subcategories (1.91) and cover more clicks.
  - Finer clusters are sharper (lift 2.5 at k = 1024) but cover fewer clicks.
  - The random grouping's lift (1.28) comes from articles the reader saw again.
- The stack already has MiniLM similarity between candidate and history (top-5, max and mean). The movie study found that ID matches add nothing next to such similarities (use 2), so this is not where IDs are expected to help.

### 3E. Where semantic IDs could help on MIND

1. **Most promising: learned group tokens in the neural model,** as in doc 16, with SID tokens next to or in place of category and subcategory.
   - 3A: clusters explain click rates twice as well as subcategories.
   - Doc 16: learned category tokens were the largest single gain.
   - Movie doc 34: the "both" design is where IDs helped.
   - The model has to see the freshness inputs as well (doc 16's `fresh`), so that the tokens learn topic appeal and not article age (3C).
2. **Possible: a group prior for readers with no history,** where M9 is below popularity. A coarse group prior gained +0.006–0.007 AUC in-sample. It needs the age confound fixed, for example with the group's rate from the previous day only, or the group's rate relative to articles of the same age.
3. **Not expected to help:**
   - IDs as similarity or as ranker features next to the MiniLM similarities (movie use 1–2, 3D);
   - click-based IDs (most candidates have no clicks yet, 3B and doc 07);
   - generative retrieval (MIND gives the candidates; articles are new every day; movie doc 28 was below popularity).

## 4. Plan

Everything is chosen on val (Nov 14) with the protocol of doc 06. Dev was used by the final test (doc 20). A test of a semantic-ID model therefore needs its own pre-registration (as doc 22 does for the LLM), and the leaderboard (Nov 16–22, uploads by the user) is the untouched second check.

| Step | What | Done when | Cost |
|---|---|---|---|
| **S1. Build the IDs** | Residual k-means (the movie `Semantic_IDs` algorithm, faiss) on the MiniLM vectors of the train articles: 3 levels; 256 codes per level as the main setting, 64 and 1024 as side settings. Flat clusterings at 64 / 256 / 1024 as the comparison (movie doc 33). Five k-means seeds (42–46). Every article, including new ones, gets its ID from its text. | IDs saved for all 130,379 articles; checks below pass | minutes (CPU) |
| **S1b. Checks** | Codebook use, collisions and residual length (movie doc 27); agreement with category and subcategory; correlation of group and article click rate per level (as 3A); LLM odd-one-out test on 100 groups (movie doc 33, chance 17%) | table in the doc | about $0.10 |
| **S2. IDs as learned tokens in the neural model (main experiment)** | `news/nrms_user.py`, on top of `pop_pos_neg8_cscale_cat_fresh` (doc 16). Variants: (a) cat + fresh (the reference); (b) SID tokens in place of cat; (c) cat + SID tokens; (d) random IDs of the same shape in place of the SIDs (control: extra parameters, not meaning); (e) flat-cluster tokens in place of the residual code. One learned vector per token and level (32 numbers, as cat), summed. Three seeds each, with the epoch chosen as in doc 16. | val AUC and nDCG@10 per variant and seed; paired tests against (a); results by history group and by article band (3C) | about 15 runs × 10–17 min on the GPU |
| **S3. Into the stack** | Only if S2 passes its rule: the SID model as an extra level-1 model of the day-split stack (docs 18–19), M9 recipe otherwise unchanged | val AUC of the stack with and without it | about 1 hour |
| **S4. Group prior for empty histories** | Single-feature priors for readers with no history, with the age confound handled (the previous day's group rate; group rate relative to same-age articles); best coarse grouping from S1 | val AUC for group 0 against `cum_ctr` and the switch used in M9 | minutes |
| **S5. Pre-registration and test** | If S2 or S4 is kept: a pre-registration written before any dev use (hypotheses, margins, the frozen variant), one dev run, and one leaderboard upload by the user | doc 20-style result | |
| **S6. Thesis** | A news section of the semantic-ID chapter: the movie table of §1 with a news column; 3A–3D; S2 | | |

**Decision rules (fixed now, before S2):**
- **S2 (keep the SID tokens):** a variant is kept only if, against (a), its mean val AUC over the three seeds is at least +0.003 higher (about the seed spread of doc 14), it is higher for every seed, and the paired test of the seed-mean scores has p < 0.05.
  - It must also beat the random-ID control (d) by the same rule; otherwise the gain is extra parameters, not meaning.
- **S4:** kept only if the AUC for empty histories beats `cum_ctr` by at least +0.005 (the margin of the news pre-registration).
- **Reporting:** the number of variants tried is reported with every result.

**Not planned** (reasons in 3E): IDs as similarity or ranker features; click-based or hybrid IDs; generative retrieval. A semantic-ID line in the LLM prompt (movie doc 32: no help) is left for the LLM ladder, if at all.

## 5. Risks

- **Stories end.** Fine clusters on Nov 9–13 may describe stories that are over by Nov 14 (3A vs 3C). The residual code gives the model coarse and fine tokens together, so it can learn which level carries over; the flat variants test this.
- **Age confound** (3C): mitigated by training with the freshness inputs.
- **k-means seed:** five seeds for the IDs; S2 uses one ID seed per run (42, 43, 44 with model seeds 42, 43, 44), so the seed spread covers both.
- **In-sample choices:** S1's settings and S2's variants are chosen on val; only the pre-registered test (S5) counts as a result.

## 6. Order and time

S1 + S1b (half a day) → S2 (about 4–5 GPU hours, can run while other work goes on) → decision → S3 and S4 → S5 only if something is kept.

## 7. S1: the IDs and their checks (2026-12-01)

**Code:** `news/semantic_ids_news.py build`. **Outputs:** `output/news/semantic_ids/{res,flat,rnd}_seed{42,43,44}.npz`, `checks.csv`, `output/news/semantic_ids_build.log`.

**Built:**
- Codebooks fitted on the 101,527 train-split articles; all 130,379 articles get IDs from their text.
- **res:** residual k-means with 3 levels × 256 codes.
- **flat:** k-means with 64, 256 and 1024 codes.
- **rnd:** random codes, 3 × 256.
- Three seeds each (42, 43, 44); faiss, 25 iterations, 1 restart.

**Checks** (seed 42 first; the range over the three seeds in brackets):

| | res level 1 | res levels 1–2 | res levels 1–3 | flat 64 | flat 256 | flat 1024 | rnd level 1 |
|---|---|---|---|---|---|---|---|
| Groups | 256 | 27,651 (25,443–28,917) | 102,622 (102,622–103,101) | 64 | 256 | 1,024 | 256 |
| Median articles per group | 493 | 3 | 1 | 2,025 | 493 | 117 | 510 |
| Lift: same category | 3.11 (2.93–3.11) | 3.58 | 3.94 | 2.80 | 3.11 | 3.06 | 1.00 |
| Lift: same subcategory | 8.01 (7.42–8.01) | 10.74 | 13.80 | 6.86 | 8.01 | 8.41 | 1.00 |
| Click-rate correlation (as §3A) | 0.526 (0.441–0.527) | 0.164 (0.164–0.428) | 0.198 (0.180–0.212) | 0.150 (0.150–0.346) | 0.526 (0.441–0.527) | 0.569 (0.463–0.569) | −0.082 (−0.082 to +0.040) |

- **Residual length** after levels 1, 2, 3: 0.814, 0.759, 0.733. The movie IDs ended at 0.72.
- **The full 3-token code is nearly unique:** 102,622 distinct codes for 130,379 articles; the largest group sharing all three tokens has 74 articles.
  - **Design consequence:** in the model, each level's token is its code (256 values per level, TIGER-style), not the prefix. The level-2 and level-3 prefixes have 1–3 articles each and could not be learned.
- **Flat 256 and res level 1 are the same clustering** (the same k-means on the same vectors).
- **The k-means seed moves the click-rate correlation a lot,** for example 0.150–0.346 at flat 64. This is why S2 varies the ID seed with the model seed.
- The random codes have lift 1.00 and correlation about 0, as they should.

### 7a. LLM odd-one-out test (`news/semantic_ids_news.py odd`; `odd_summary.csv`, `odd_answers.jsonl`, `odd.log`)

**Method** (movie doc 33 §2b: the word-intrusion test of Chang et al. 2009, with an LLM judge):
- The LLM sees six article titles, five from one group and one from another group, and names the odd one.
- 100 trials per condition; seed-42 IDs; train-split articles; groups with at least 5 articles.
- Judge: deepseek-v4.1-flash:cloud, temperature 0.
- Chance is 1/6. All 400 answers were parsed; cost about $0.02 (65,209 tokens in, 2,800 out).

| Groups | Correct | Accuracy | p, Bonferroni × 4 (one-sided binomial) |
|---|---|---|---|
| Residual codes, level 1 (256 groups) | 96 | **96%** | < 10⁻⁶⁰ |
| Flat k-means 1024 | 93 | **93%** | < 10⁻⁶⁰ |
| MIND subcategory (293 groups, set by the editors) | 87 | 87% | < 10⁻⁵⁰ |
| Random groups (res level 1 permuted; control) | 24 | 24% | 0.15 |

**Reading:**
- **The content groups are clear to an outside judge,** more often than the editors' own subcategories. The movie groups reached 74–77%.
- **The random control stays near chance** (24%, n.s.), so the test is fair.
- **Caveats:** the judge sees only titles, and MiniLM groups are built from title, abstract and entities, so they suit a title-reading judge. Subcategories are also a coarser grouping than flat 1024. No human check.

## 8. S2: set-up as run (written before the first S2 result)

- **Reference (a):** `pop_pos_neg8_cscale_cat_fresh`, seeds 42, 1, 2. These are the existing doc 16 runs (§6a, val AUC 0.6937 / 0.6973 / 0.6940); they are not run again. The patched code gives identical initial weights for them (checked).
- **Model seeds:** 42, 1, 2, as the reference; this replaces "42, 43, 44" in §5. Each model seed uses the IDs of one k-means seed (42 → 42, 1 → 43, 2 → 44).
- **Variants** (`news/nrms_user.py`; 3 tokens, each with its own learned vector of 32 numbers per level, concatenated to the article input as the category vectors are):

  | | Variant | Tokens added to MiniLM + freshness |
  |---|---|---|
  | (b) | `pop_pos_neg8_cscale_sid_fresh` | res codes, no category |
  | (c) | `pop_pos_neg8_cscale_cat_sid_fresh` | category, subcategory, res codes |
  | (d) | `pop_pos_neg8_cscale_cat_rnd_fresh` | category, subcategory, random codes (control) |
  | (e) | `pop_pos_neg8_cscale_cat_flat_fresh` | category, subcategory, flat 64 / 256 / 1024 |

- **Everything else as doc 16:** 3 epochs, the epoch chosen on the fixed 50,000-impression val sample.
- **Check run:** the untrained loss is 2.2250 (ln 9 = 2.1972); the overfit loss falls to 0.0143.
- **Decision rule:** as §4, unchanged.
  - Comparison code: `news/sid_tokens_compare.py` (outputs `output/news/nrms_user/sid_compare/`).
  - It also reports the slot AUC by article band (§3C) and by history group.
- **12 runs,** about 12 minutes each.

## 9. S2 results (2026-12-01)

**Code:** `news/sid_tokens_compare.py`. **Outputs:** `output/news/nrms_user/sid_compare/` (`runs.csv`, `decision_rule.csv`, `by_history_group.csv`, `slot_auc_by_band.csv`); logs in `output/news/nrms_user/sid_logs/` (`sid_compare.log` and one log per run). All 12 runs finished without errors, and every run loaded IDs for 100% of the table's articles. **Variants tried:** 4 (b–e), against the reference (a).

**Val (Nov 14, all 431,517 impressions), per seed and mean:**

| Variant | AUC seed 42 | seed 1 | seed 2 | **AUC mean** | nDCG@10 mean |
|---|---|---|---|---|---|
| (a) reference: cat + fresh | 0.6937 | 0.6973 | 0.6940 | **0.6950** | 0.4165 |
| (b) res codes, no category | 0.6881 | 0.6885 | 0.6876 | **0.6881** | 0.4120 |
| (c) cat + res codes | 0.6927 | 0.6920 | 0.6908 | **0.6919** | 0.4141 |
| (d) cat + random codes (control) | 0.6900 | 0.6963 | 0.6919 | **0.6927** | 0.4123 |
| (e) cat + flat 64 / 256 / 1024 | 0.6960 | 0.6980 | 0.6957 | **0.6966** | 0.4204 |

**Decision rule** (§4: seed-mean AUC at least +0.003, higher for every seed, Wilcoxon p < 0.05; and the same against the random control):

| Comparison | AUC diff (seed mean) | 95% CI | per seed (42 / 1 / 2) | p | nDCG@10 diff | Passes |
|---|---|---|---|---|---|---|
| (b) − (a) | −0.0069 | −0.0074 to −0.0065 | −0.0056 / −0.0088 / −0.0064 | 2e-276 | −0.0045 | no |
| (c) − (a) | −0.0031 | −0.0035 to −0.0028 | −0.0010 / −0.0053 / −0.0032 | 6e-79 | −0.0024 | no |
| (d) − (a) | −0.0023 | −0.0026 to −0.0019 | −0.0037 / −0.0010 / −0.0020 | 1e-72 | −0.0042 | no |
| (e) − (a) | **+0.0016** | +0.0012 to +0.0019 | +0.0023 / +0.0006 / +0.0017 | 5e-15 | +0.0039 | **no** (below +0.003) |
| (c) − (d) | −0.0009 | −0.0012 to −0.0005 | +0.0027 / −0.0043 / −0.0011 | 0.14 | +0.0018 | no |
| (b) − (d) | −0.0047 | −0.0051 to −0.0043 | −0.0019 / −0.0078 / −0.0043 | 4e-76 | −0.0003 | no |
| (e) − (d) | +0.0038 | +0.0034 to +0.0042 | +0.0060 / +0.0016 / +0.0038 | 1e-111 | +0.0081 | yes |

**Decision: no variant is kept. S3 (into the stack) is not run** (§4: only if S2 passes). With 431,517 impressions the 95% CI of a mean difference is about ±0.0004 wide, and most p-values are tiny, so the margin and the per-seed condition decide; the p-value alone does not. The Wilcoxon test is on the per-impression differences and can disagree with the CI of the mean: (c) − (d) has a CI that excludes 0 but p = 0.14. *(Corrected in the audit of 2026-12-02, §15: an earlier version said every difference above about 0.0005 has p < 0.05, which this row contradicts.)*

**AUC minus the reference by history group (seed mean):**

| Group | (b) res, no cat | (c) cat + res | (d) cat + random | (e) cat + flat |
|---|---|---|---|---|
| 0 | −0.0084 | −0.0054 | −0.0021 | −0.0018 |
| 1–3 | −0.0044 | −0.0008 | −0.0007 | +0.0031 |
| 4–10 | −0.0053 | −0.0035 | −0.0011 | +0.0035 |
| >10 | −0.0077 | −0.0032 | −0.0028 | +0.0009 |

**Slot AUC of clicked articles by article band (§3C bands; seed mean):**

| Variant | never seen | shown, never clicked | 1–4 clicks | 5–19 clicks | 20+ clicks |
|---|---|---|---|---|---|
| (a) reference | 0.7617 | 0.6148 | 0.7316 | 0.6855 | 0.7317 |
| (b) res, no cat | 0.7678 | 0.5915 | 0.7199 | 0.6818 | 0.7400 |
| (c) cat + res | 0.7682 | 0.6116 | 0.7140 | 0.6603 | 0.7471 |
| (d) cat + random | 0.7507 | 0.6049 | 0.7193 | 0.6527 | 0.7545 |
| (e) cat + flat | 0.7331 | 0.6269 | 0.7342 | 0.6777 | 0.7321 |
| share of clicks | 0.0753 | 0.2736 | 0.3052 | 0.0649 | 0.2809 |

**Reading:**
- **The residual codes add nothing the model can use.** Added to the category vectors, they are below the reference (−0.0031) and no better than random codes of the same shape (−0.0009, p = 0.14). The model already sees the MiniLM vector the codes are cut from, so the codes repeat what it has, in a coarser form. This matches the movie lesson of §1: an ID is a compressed copy of a vector, and next to the vector itself it adds nothing. The one movie gain (doc 34) came next to atomic per-film vectors, which hold no content; the news model has no per-article vectors, only the content vector.
- **The editors' categories carry something the residual codes do not.** Replacing category and subcategory with the codes (b) costs −0.0069, in every group and in most bands. The 96% odd-one-out score (§7a) shows the codes are clear groups; it does not make them useful inputs.
- **Extra tokens cost by themselves.** Random codes (d) lose −0.0023 against the reference. Judged against that control, the flat clusters (e) add +0.0038, so the flat tokens carry meaning; their net gain over the reference is +0.0016, in every seed, below the +0.003 margin.
- **Where the flat gain comes from:** readers with 1–10 clicks (+0.0031, +0.0035) and articles that were shown but never clicked (0.6269 vs 0.6148; 27% of clicks), the band where M9 is weakest (§3C). It loses on never-seen articles (0.7331 vs 0.7617; 8% of clicks) and on empty histories (−0.0018). nDCG@10 rises more than AUC (+0.0039).
- **Why flat and not residual** (as in movie doc 33, flat at least as good as residual): the flat 1024 clusters have the highest click-rate correlation (0.569, §7) and every level is a real cluster of the vectors. Residual levels 2 and 3 cluster what is left after level 1 (residual length 0.76–0.73), which is not a topic.
- **Semantic IDs as inputs to the neural model are therefore a negative result on MIND,** under the rule fixed before the runs. A smaller margin, or a fifth variant chosen after seeing these numbers, would be a new pre-registered question, not a rescue of this one.

**Next:** S4 (group prior for empty histories, with the age confound handled) does not depend on S2 and is still open. S5 runs only if S4 is kept.

## 10. S4: group prior for empty histories, set-up (written before the first S4 result)

**Question:** for readers with no history (group 0, where M9 is below `cum_ctr`, §3C), does a group's click rate, with the article-age confound removed, beat `cum_ctr` as the prior of a new article?

**Score** (single-feature ranker, as §3C): `(cum_clicks + 10 · p_cum · lift) / (cum_shows + 10)`. This is `cum_ctr` with its prior p_cum multiplied by the lift of the article's group. With lift = 1 it is `cum_ctr` itself.

**Lift, with the age confound removed:**
- **Expected clicks.** Every fit-day showing gets the overall click rate of its age bucket: 0–1 h, 1–6 h, 6–24 h, 1–2 d, >2 d, older than the log (the doc 07 buckets, `age_hours` and `older_than_log`). A group's expected clicks are the sum over its showings.
- **The lift** is `(group clicks + 100 · p) / (group expected clicks + 100 · p)`. Here p is the overall rate of the days used, and 100 fake showings are as §3C. The article itself is left out, as in §3A/3C.
- **The lift is above 1 only if the group's articles were clicked more than articles of the same age.** So a group of old articles is no longer marked down for being old.

**Two versions of the days used:**
- **all:** Nov 9–13.
- **prev:** Nov 13 only (the day before val; against stories that end, §5).

**Groupings (5):**
- MIND category and subcategory (the editors' groups);
- flat k-means 64 and 256 (`semantic_ids/flat_seed42.npz`, the same k-means as S1/S2; 256 = residual level 1);
- the 20 nearest fit-day vectors, the raw-vector reference of §3C, with each neighbour's own age-adjusted lift, similarity-weighted.

**Scores tried:** 5 groupings × 2 day versions = 10. Uncorrected priors are in §3C.

**Evaluation:**
- All Nov 14 impressions with an empty history (group 0), AUC per impression.
- For reference: `cum_ctr`, M9 and the S2 reference model (`nrms_user_pop_pos_neg8_cscale_cat_fresh`, seed 42) on the same impressions.
- Also reported:
  - AUC on all impressions;
  - slot AUC by article band (§3C).

**Decision rule** (§4, made concrete before the run):
- A score is kept if its group-0 AUC beats `cum_ctr` by at least +0.005, with paired Wilcoxon p < 0.05 on the group-0 impressions.
- A flat k-means score must also pass with ID seeds 43 and 44 (checked only for scores that pass with seed 42), so that one lucky k-means seed is not kept.
- Kept → S5 (a pre-registration before any dev use). Not kept → semantic IDs end on val for news.

**Code:** `news/sid_group_prior.py`. **Outputs:** `output/news/analysis/sid/S4_*.csv`, `S4.log`.

## 11. S4 results (2026-12-01)

**Run:** `news/sid_group_prior.py`, log `output/news/analysis/sid/S4.log`, tables `S4_metrics.csv` and `S4_slot_auc_group0.csv`.

**Data:**
- Nov 14 has 11,393 impressions with an empty history (out of 431,517).
- Overall click rate by age bucket on Nov 9–13: 0–1 h 0.0600, 1–6 h 0.0480, 6–24 h 0.0456, 1–2 d 0.0438, > 2 d 0.0264, older than the log 0.0312.
- **Scores tried:** 10 (§10), plus the flat k-means scores with ID seeds 43 and 44 as the seed check.

**AUC for empty histories (group 0) against `cum_ctr`:**

| Score | AUC group 0 | Diff vs `cum_ctr` | 95% CI | p | AUC all | Kept |
|---|---|---|---|---|---|---|
| `cum_ctr` (M1) | 0.6049 | | | | 0.6076 | reference |
| M9 | 0.6003 | −0.0046 | −0.0097 to +0.0006 | 0.0066 | 0.7007 | reference |
| S2 reference model, seed 42 | 0.6046 | −0.0002 | −0.0054 to +0.0049 | 0.68 | 0.6937 | reference |
| all: category | 0.6100 | +0.0051 | +0.0031 to +0.0071 | 7e-6 | 0.6130 | yes |
| all: subcategory | 0.6099 | +0.0051 | +0.0022 to +0.0079 | 4e-5 | 0.6110 | yes |
| all: flat 64 (ID seed 42 / 43 / 44) | 0.6086 / 0.5946 / 0.6092 | +0.0037 / −0.0103 / +0.0043 | | 0.63 / 2e-11 / 0.87 | 0.6121 | no |
| all: flat 256 (42 / 43 / 44) | 0.6000 / 0.5964 / 0.5951 | −0.0049 / −0.0084 / −0.0098 | | | 0.6021 | no |
| **all: 20 nearest vectors** | **0.6133** | **+0.0085** | +0.0057 to +0.0113 | 2e-15 | 0.6148 | **yes** |
| prev: category | 0.6033 | −0.0016 | −0.0040 to +0.0009 | 2e-13 | 0.6072 | no |
| prev: subcategory | 0.6103 | +0.0054 | +0.0028 to +0.0081 | 0.0087 | 0.6107 | yes |
| prev: flat 64 (42 / 43 / 44) | 0.6108 / 0.5931 / 0.5995 | +0.0059 / −0.0118 / −0.0054 | | 3e-9 / … | 0.6137 | **no** (passes only with seed 42) |
| prev: flat 256 (42 / 43 / 44) | 0.6005 / 0.6018 / 0.6092 | −0.0044 / −0.0031 / +0.0044 | | | 0.6019 | no |
| prev: 20 nearest vectors | 0.6111 | +0.0062 | +0.0035 to +0.0089 | 0.0012 | 0.6119 | yes |

The AUC-all column of the flat rows is for ID seed 42. The Wilcoxon test is on the per-impression differences, so p can be small when the mean difference is near 0 (prev: category) or large when it is not (all: flat 64).

**Slot AUC of clicked articles in group-0 impressions, by band** (selected rows; all in `S4_slot_auc_group0.csv`):

| Score | never seen | shown, never clicked | 1–4 clicks | 5–19 clicks | 20+ clicks |
|---|---|---|---|---|---|
| `cum_ctr` | 0.7180 | 0.3298 | 0.6983 | 0.8080 | 0.6915 |
| M9 | 0.6821 | 0.4835 | 0.5860 | 0.6961 | 0.6926 |
| all: category | 0.6843 | 0.3496 | 0.7029 | 0.8063 | 0.6919 |
| all: flat 64, seed 42 | 0.6985 | 0.3557 | 0.6968 | 0.8021 | 0.6915 |
| all: 20 nearest vectors | 0.6587 | 0.3583 | 0.7076 | 0.8083 | 0.6981 |
| share of group-0 clicks | 0.0790 | 0.2771 | 0.3010 | 0.0626 | 0.2802 |

**Decision:**
- **No semantic-ID prior is kept.** The best flat score (prev, flat 64) passes with ID seed 42 (+0.0059) and fails with seeds 43 (−0.0118) and 44 (−0.0054).
  - The k-means seed moves the group-0 AUC by up to 0.018, more than any effect being measured. This is the movie lesson on seeds again (§1).
  - With S2, semantic IDs end on val for news: neither as model tokens nor as a prior.
- **Five non-ID scores pass the rule:**
  - all: category (+0.0051) and all: subcategory (+0.0051);
  - all: 20 nearest vectors (+0.0085);
  - prev: subcategory (+0.0054) and prev: 20 nearest vectors (+0.0062).
  - The best is the raw-vector prior. This again matches the movie finding that the vector itself is at least as good as the ID made from it (§1).

**Reading:**
- **The age fix changes little.** Against the uncorrected priors of §3C (empty histories):
  - nearest vectors 0.6121 → 0.6133;
  - category 0.6092 → 0.6100;
  - subcategory 0.6089 → 0.6099;
  - flat 64 0.6112 → 0.6086 (seed 42). *This pair is not like for like (audit, §15):* §3C's k-means 64 is a separate spherical k-means (`news/sid_analysis.py`), while S4 uses the S1 flat k-means (`news/semantic_ids_news.py`, not spherical). The change mixes the age fix with a different clustering. The category, subcategory and nearest-vector pairs use the same groups or neighbours in both.
  - The passing scores were already close to the margin in §3C.
- **Never-seen articles still lose:**
  - for example, nearest vectors 0.6587 against `cum_ctr` 0.7180;
  - the gain comes from articles that were shown but never clicked, and from those with 1–4 clicks.
  - So the age buckets do not remove what makes a group's rate a poor guide for a brand-new article (stories that end, §5).
- **The margins are thin.** The category and subcategory gains (+0.0051 to +0.0054) clear +0.005 by less than their CI half-width (about 0.002–0.003). Only the nearest-vector prior (+0.0085, CI from +0.0057) is clear of the margin.
- **This is in-sample:**
  - 10 scores were chosen and scored on the same Nov 14 impressions;
  - group 0 is only 11,393 impressions;
  - the uncorrected versions were already seen in §3C.
  - Under §4 and §10, a kept score goes to S5: a pre-registration before any dev use. The best candidate is the all: 20-nearest-vector prior as the group-0 score, in place of M9 for readers with no history. It is not a semantic ID, so it belongs to the news popularity work more than to this chapter.

## 12. S5: pre-registration and dev result (2026-12-01)

**Pre-registration:** `output/news/s5_group0_prior/preregistration.md`, frozen 2026-12-01 (commit 6af77da, with the code it names). The OPEN items were settled by the author on 2026-12-01:
- O1: the full dev group 0 (11,270 impressions);
- O2: H2 kept;
- O3: code checked on val before the freeze.

**What is tested:** the 20-nearest-vector prior P, with the Nov 9–14 counts, on the dev impressions with an empty history.
- **H1:** P beats M1 (`cum_ctr`).
- **H2:** P beats the frozen stack M9.
- **Tests:** Bonferroni over the two, α = 0.025.

**What is left out:**
- **No other score of §11 is scored on dev.**
- **No leaderboard upload:** the uploads ended with the final test, and the leaderboard cannot measure group 0.

**Code:** `news/s5_group0_prior.py` (`check`, `score`, `evaluate`).
- **The val check passed** (`output/news/s5_group0_prior/check.json`): the dev code path reproduces the S4 numbers of P. The group-0 and all-impression AUC are identical, and the difference against `cum_ctr` agrees to 3.3e-17.
- **`score` and `evaluate` refuse to run** until the pre-registration is FROZEN and committed unchanged.
- **`.gitignore`** lets the pre-registration and `check.json` be committed.

**Run (2026-12-01):** freeze (commit 6af77da), then `score` once (`dev_P.npy`, `score_info.json` with the pre-registration's SHA-256; every dev slot has a vector), then `evaluate` once (`hypotheses.csv`, `metrics_group0.csv`, `slot_auc_by_band.csv`, `overall_switch.csv`, `evaluate_run.log`). The M1 dev scores matched `cum_ctr` on dev exactly (max |diff| 0).

**Hypotheses (dev, 11,270 impressions with an empty history; Bonferroni α = 0.025):**

| # | Comparison | AUC diff | 97.5% interval | p | Confirmed |
|---|---|---|---|---|---|
| H1 | P − M1 (`cum_ctr`) | −0.0007 | −0.0042 to +0.0028 | 0.14 | **no** |
| H2 | P − M9 | +0.0025 | −0.0025 to +0.0076 | 0.37 | **no** |

**Group-0 metrics (dev):**

| Score | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| P | 0.6226 | 0.2799 | 0.3104 | 0.3696 |
| M1 | 0.6233 | 0.2823 | 0.3084 | 0.3691 |
| M9 | 0.6201 | 0.2754 | 0.2954 | 0.3612 |

**Slot AUC of clicked articles in group-0 impressions, by band (untested):**

| Score | never seen | shown, never clicked | 1–4 clicks | 5–19 clicks | 20+ clicks |
|---|---|---|---|---|---|
| P | 0.7009 | 0.3222 | 0.7296 | 0.7866 | 0.6896 |
| M1 | 0.6727 | 0.2912 | 0.7421 | 0.8013 | 0.6926 |
| M9 | 0.6915 | 0.3960 | 0.6597 | 0.7613 | 0.6864 |
| share of group-0 clicks | 0.0912 | 0.2127 | 0.2503 | 0.0655 | 0.3803 |

**Overall (untested):** M9 0.6970; M9 with its group-0 scores replaced by M1 0.6971, by P 0.6971 (nDCG@10 0.4463 / 0.4466 / 0.4466).

**Reading:**
- **Neither hypothesis is confirmed.** P is level with popularity for new readers on dev (−0.0007). The 97.5% interval reaches only +0.0028, below the val gain of +0.0085 and below the lower end of its val CI (+0.0057). The val gain did not carry over.
- **The pre-registered reading applies (its §5):** the val gain was most likely selection on Nov 14 (P was the best of 10 scores), and popularity stays the bar for new readers. A day effect cannot be separated from selection with one test day; popularity was stronger on dev than on val (doc 20 §4).
- **Where P still differs (untested):** it ranks never-seen and shown-never-clicked articles better than M1 (0.7009 vs 0.6727; 0.3222 vs 0.2912) and articles with clicks worse, so the sum is level. This is the pattern the prior was built for, too small to show in the total.
- **H2:** P is not clearly better than M9 for new readers either (+0.0025, p = 0.37). No switch is recommended.
- **Semantic IDs and content priors for news end here.** Every use tried (S2, S4, plan A) failed its rule on val, and the one content prior that passed on val did not hold on dev.

## 13. Plan A: semantic IDs as the article representation (planned 2026-12-01, before any run)

**Question:** S2 asked whether IDs add to the MiniLM vector. Here the question is whether they can replace it. Each article is given to the neural model only as ID tokens, with no MiniLM vector, the way a semantic-ID model represents items (TIGER, movie use 3).

This answers three things:
1. **How much is lost** when the vector is compressed into 3 tokens? (g, h against f)
2. **Are learned IDs a better item representation than the editors' two-level IDs** (category, subcategory)? (g, h against i)
3. **Do the IDs carry anything beyond extra parameters?** (g, h against j)

Generative retrieval itself (option B, a TIGER-style scorer) is not planned. The reasons are in §3E: movie doc 28 was below popularity; MIND gives the candidates; the full codes are nearly unique (§7).

**Variants** (`news/nrms_user.py`): all use the doc 16 recipe with the freshness inputs (`pop_pos_neg8_cscale_*_fresh`: popularity term, history slots, 8 negatives, content weight per group, the 4 freshness inputs). Only the article input changes:

| | Variant | Article input | Runs |
|---|---|---|---|
| (f) | `pop_pos_neg8_cscale_fresh` | MiniLM vector only (exists for seed 42, doc 16: 0.6854) | seeds 1, 2 |
| (g) | `pop_pos_neg8_cscale_sidonly_fresh` | residual ID tokens only (3 × 256 codes) | 3 seeds |
| (h) | `pop_pos_neg8_cscale_flatonly_fresh` | flat k-means tokens only (64 / 256 / 1024) | 3 seeds |
| (i) | `pop_pos_neg8_cscale_catonly_fresh` | MIND category and subcategory tokens only | 3 seeds |
| (j) | `pop_pos_neg8_cscale_rndonly_fresh` | random tokens only, 3 × 256 (the floor: popularity inputs and noise) | 3 seeds |

- **Seeds and settings, as S2:**
  - model seeds 42, 1, 2, with ID seeds 42, 43, 44;
  - every token gets a learned vector of 32 numbers per level, concatenated and projected to 256 as in S2;
  - 3 epochs, with the epoch chosen on the fixed 50,000-impression val sample.
- **Size of the input:** the IDs-only input is 96 numbers (category: 64), all learned, against 384 frozen ones for MiniLM. This is the comparison asked for, a 3-token ID in place of the vector. The token size is not tuned.
- **Code change:** a flag that drops the MiniLM vector from the article input. Every existing variant must give identical initial weights afterwards (checked as in §8). A check run is made per new variant: untrained loss and overfit.
- **14 runs,** about 12 minutes each.

**Comparison** (`news/sid_tokens_compare.py` pattern; outputs `output/news/nrms_user/sid_only_compare/`):
- paired over all 431,517 Nov 14 impressions;
- AUC and nDCG@10, seed means;
- by history group and by article band (§3C);
- reference values only: the S2 reference (a) MiniLM + category, 0.6950, and M9.

**How each difference is read (fixed now):**
- A difference counts only if the seed-mean AUC difference is at least 0.003, it has the same sign for every seed, and the Wilcoxon p < 0.05 (the S2 rule).
- Otherwise it is reported as "no clear difference".

**Expected, written before the runs** (from the movie study and S2):
- f > h ≥ g, by more than 0.003: the IDs lose information the vector has.
- g and h > j: the IDs carry meaning.
- g and h against i: open. The clusters explained click rates better (§3A), but the categories did better as model inputs (S2: b vs a).
- The never-seen band is where IDs-only should lose least, since a new article still gets its codes from its text.

**What it is not:**
- No variant here is a candidate for use; the S2 reference (a) is better by design. The result is a thesis data point (movie use 3, on news), not a model to test on dev.
- 5 variants; the number is reported with the results.

**Set-up as run (2026-12-01, before the first plan A result):**
- **Code:** `news/nrms_user.py`, with the flag `vec` (False = the MiniLM vector is left out) and the variants `*_sidonly_fresh`, `*_flatonly_fresh`, `*_catonly_fresh`, `*_rndonly_fresh`.
- **Existing variants are unchanged:** cat_fresh, fresh, cat_sid_fresh and cat_flat_fresh give identical initial weights before and after the patch, for seeds 42, 1 and 2.
- **Checks** (untrained loss; ln 9 = 2.1972):

  | Variant | Untrained loss | Overfit batch loss |
  |---|---|---|
  | sidonly | 2.4323 | 0.0265 at pass 40 |
  | flatonly | 2.3377 | 0.0362 |
  | rndonly | 2.2599 | 0.0208 |
  | catonly | 2.4300 | 0.3528 at pass 50 |

  Category-only overfits slowly because articles with the same category and subcategory are identical to it.
- **Article input size:** 96 numbers for the ID variants, 64 for category.
- **Comparison code:** `news/sid_only_compare.py`. It compares nine pairs: g−f, h−f, h−g, g−i, h−i, g−j, h−j, i−j and f−j.
- **Runs:** 14, started 19:58 (logs in `output/news/nrms_user/sid_logs/`).

## 14. Plan A results (2026-12-01)

**Code:** `news/sid_only_compare.py`. **Outputs:** `output/news/nrms_user/sid_only_compare/` (`runs.csv`, `comparisons.csv`, `auc_by_history_group.csv`, `slot_auc_by_band.csv`); logs in `output/news/nrms_user/sid_logs/` (`sid_only_compare.log` and one log per run). All 14 runs finished without errors. (f) seed 42 is the doc 16 run (0.6854), not rerun. **Variants:** 4 new article inputs (g–j) and the MiniLM-only model (f); 9 comparisons.

**Val (Nov 14, all 431,517 impressions), per seed and mean:**

| Variant | Article input | AUC seed 42 | seed 1 | seed 2 | **AUC mean** | nDCG@10 mean |
|---|---|---|---|---|---|---|
| (f) | MiniLM vector only | 0.6854 | 0.6849 | 0.6850 | **0.6851** | 0.4089 |
| (g) | residual ID tokens only | 0.6758 | 0.6724 | 0.6740 | **0.6741** | 0.3962 |
| (h) | flat k-means tokens only | 0.6796 | 0.6748 | 0.6713 | **0.6752** | 0.4031 |
| (i) | category and subcategory only | 0.6766 | 0.6758 | 0.6774 | **0.6766** | 0.3975 |
| (j) | random tokens only (control) | 0.5935 | 0.6036 | 0.5943 | **0.5971** | 0.3238 |
| (a) | MiniLM + category (S2 reference, not compared) | 0.6937 | 0.6973 | 0.6940 | **0.6950** | 0.4165 |

The chosen epoch was 3 of 3 for every run except random only (1, 1, 2) and category only seed 1 (2).

**Comparisons** (§13 rule: seed-mean AUC difference at least 0.003 in size, same sign every seed, Wilcoxon p < 0.05):

| Comparison | AUC diff (seed mean) | 95% CI | per seed (42 / 1 / 2) | p | nDCG@10 diff | Reading |
|---|---|---|---|---|---|---|
| (g) residual − (f) MiniLM | −0.0111 | −0.0116 to −0.0105 | −0.0096 / −0.0126 / −0.0110 | < 1e-300 | −0.0126 | lower |
| (h) flat − (f) MiniLM | −0.0099 | −0.0105 to −0.0093 | −0.0058 / −0.0102 / −0.0138 | < 1e-300 | −0.0057 | lower |
| (h) flat − (g) residual | +0.0011 | +0.0007 to +0.0016 | +0.0038 / +0.0024 / −0.0027 | 1e-12 | +0.0069 | no clear difference |
| (g) residual − (i) category | −0.0026 | −0.0032 to −0.0019 | −0.0008 / −0.0035 / −0.0034 | 7e-16 | −0.0013 | no clear difference |
| (h) flat − (i) category | −0.0014 | −0.0021 to −0.0008 | +0.0030 / −0.0011 / −0.0062 | 0.6 | +0.0056 | no clear difference |
| (g) residual − (j) random | +0.0769 | +0.0762 to +0.0776 | +0.0823 / +0.0687 / +0.0797 | < 1e-300 | +0.0725 | higher |
| (h) flat − (j) random | +0.0781 | +0.0773 to +0.0788 | +0.0861 / +0.0711 / +0.0770 | < 1e-300 | +0.0794 | higher |
| (i) category − (j) random | +0.0795 | +0.0787 to +0.0803 | +0.0831 / +0.0722 / +0.0832 | < 1e-300 | +0.0737 | higher |
| (f) MiniLM − (j) random | +0.0880 | +0.0872 to +0.0888 | +0.0919 / +0.0813 / +0.0908 | < 1e-300 | +0.0851 | higher |

("< 1e-300": the stored p is exactly 0, below the smallest number a float can hold.)

**AUC by history group (seed mean):**

| Group | (f) MiniLM | (g) residual | (h) flat | (i) category | (j) random | (a) S2 reference |
|---|---|---|---|---|---|---|
| 0 | 0.5933 | 0.5970 | 0.5942 | 0.6116 | 0.5925 | 0.6037 |
| 1–3 | 0.6394 | 0.6406 | 0.6379 | 0.6415 | 0.5985 | 0.6487 |
| 4–10 | 0.6679 | 0.6614 | 0.6628 | 0.6656 | 0.6006 | 0.6772 |
| >10 | 0.6988 | 0.6844 | 0.6860 | 0.6862 | 0.5961 | 0.7089 |

**Slot AUC of clicked articles by article band (§3C bands; seed mean):**

| Variant | never seen | shown, never clicked | 1–4 clicks | 5–19 clicks | 20+ clicks |
|---|---|---|---|---|---|
| (f) MiniLM | 0.7485 | 0.5803 | 0.7321 | 0.6856 | 0.7303 |
| (g) residual | 0.7419 | 0.5716 | 0.6925 | 0.6969 | 0.7394 |
| (h) flat | 0.6787 | 0.5882 | 0.7239 | 0.6614 | 0.7194 |
| (i) category | 0.7066 | 0.5393 | 0.7388 | 0.7353 | 0.7260 |
| (j) random | 0.6586 | 0.4278 | 0.6158 | 0.6571 | 0.6990 |
| (a) S2 reference | 0.7617 | 0.6148 | 0.7316 | 0.6855 | 0.7317 |
| share of clicks | 0.0753 | 0.2736 | 0.3052 | 0.0649 | 0.2809 |

**Against the expectations written in §13:**

| Expected | Result |
|---|---|
| f > h ≥ g, by more than 0.003 | **Holds.** Residual −0.0111 and flat −0.0099 against MiniLM, lower in every seed. Flat against residual: +0.0011, seed 2 reversed, no clear difference. |
| g and h > j | **Holds**, by +0.0769 and +0.0781, in every seed. |
| g and h against i: open | **No clear difference.** The 3 learned tokens are level with the editors' 2 tokens. Category is numerically ahead of both (0.6766). |
| The never-seen band is where IDs-only loses least | **Not confirmed.** For residual IDs the never-seen loss is small (0.7419 vs 0.7485), but it gains on articles with 5+ clicks and loses most on 1–4 clicks (0.6925 vs 0.7321; 31% of clicks). For flat IDs the never-seen band is the largest loss (0.6787 vs 0.7485), the same pattern as flat tokens in S2 (§9). |

**Reading:**
- **A 3-token ID keeps most of what the vector gives, not all.** Against the random-token floor, the MiniLM vector adds +0.0880; residual IDs keep +0.0769 of it (about 87%), flat IDs +0.0781 (about 89%), the editors' categories +0.0795 (about 90%). The rest, about 0.010–0.011 AUC, is what the compression loses.
- **Learned IDs are no better item representations than MIND's own categories.** The clusters explained click rates better than the subcategories (§3A), but as the only article input they are level with them. Together with S2 (the codes add nothing next to the vector), semantic IDs on MIND are a compressed copy of the content vector, not a better label for an article.
- **Where the loss falls:** readers with longer histories (>10 clicks: −0.0144 residual, −0.0128 flat against MiniLM). For empty and short histories (groups 0 and 1–3), the ID models are within 0.004 of MiniLM. A long history needs fine distinctions between articles; three coarse tokens cannot make them.
- **The random-token model is below popularity alone.** It scores 0.5971; `cum_ctr` on the same impressions scores 0.6076 (S4, §11). Tokens that name no content let the model fit noise: its best epoch came early (1, 1, 2 of 3). So the floor here is "popularity inputs plus overfitting", not "popularity inputs".
- **Not tested, noted only:** for empty histories, category only (0.6116) is the highest of the six models, above the S2 reference (0.6037). On the same 11,393 impressions, S4 had `cum_ctr` 0.6049 and the nearest-vector prior 0.6133. This was seen after the runs, from a table of 24 group values, and is not a planned comparison. It does not change the S5 draft (§12).
- **For the thesis:** the semantic-ID part ends on val with three negative results under rules fixed before each run (S2, S4, plan A), and one descriptive measurement. On news, replacing the content vector with its 3-token ID costs about 0.01 AUC; adding the ID to the vector gains less than the margin. The only content-based gain for new readers is the raw-vector prior of S4, which is not a semantic ID.

## 15. Audit of the semantic-ID work (2026-12-02)

**What was checked:**
- **Numbers.** Every number with three or more decimals in this doc was compared with the output files of its own section, at the doc's rounding. All match, with two kinds of exception:
  - rounded or derived values (for example +0.006–0.007 in §3, 0.018 in §11, −0.0144 in §14), checked by hand from the tables;
  - the check-run losses of §8 and §13. The `check` mode of `news/nrms_user.py` prints them and writes no file. It was re-run on 2026-12-02 into `output/news/nrms_user/sid_logs/check_<variant>.log`, and every quoted loss reproduces to four decimals.
- **`results_log.md`:** the 26 doc-23 val rows equal `output/news/results/val_summary.csv` to four decimals, and no run name appears there twice. The per-seed AUC in both `runs.csv` files equals the summary AUC.
- **Runs:** every S2 and plan A run loaded the intended ID file (model seed 42 / 1 / 2 → ID seed 42 / 43 / 44), with IDs for 100% of the article table (run logs).
- **Leakage:**
  - k-means sees only the article vectors, never a click;
  - group and neighbour statistics use only labelled days before the target day (Nov 9–13 for val, Nov 9–14 for dev);
  - an article is left out of its own group's statistics;
  - the S5 score step dropped the dev labels before scoring.
- **One edge case in the prior:** a target whose 20 neighbours all had similarity ≤ 0 would get lift 0 instead of 1. No dev target has this: the smallest similarity sum is 4.36.
- **S5 order:** the frozen pre-registration was committed (6af77da) before scoring. `score_info.json` holds its SHA-256, and the evaluation ran once.
- **§1:** the movie numbers match docs 27, 30, 31, 33 and 34.

**Found and fixed:**
1. **§9 said** that every difference above about 0.0005 has p < 0.05. The (c) − (d) row of the same table (−0.0009, p = 0.14) contradicts it. The sentence was corrected. The decision does not change.
2. **§11 compared** flat 64 before and after the age fix (0.6112 → 0.6086). §3C's k-means 64 is a different clustering from S1's, so the pair is now marked as not like for like. The decision does not change.
3. **The check-run losses had no file.** They are now saved (above).

**Deviations from the plan of §4, not marked when they happened:**
- **Seeds:** S1 built three k-means seeds (42–44), not five (42–46). Only three were ever used, one per model seed.
- **Token vectors:** §4 said they would be summed. They were concatenated, as the category vectors are; §8 recorded this before the runs.
- **Leaderboard:** §4 planned one upload for S5; the pre-registration dropped it, with reasons (§12).
- **What S5 tested:** §4 said S5 follows if S2 or S4 is kept. S4 kept only scores that are not semantic IDs, so S5 tested the raw-vector prior, not a semantic ID.

**Limits that stay:**
- **Epoch choice:** the epoch of each neural run is chosen on a 50,000-impression sample of val, which is part of the evaluation set (doc 16 protocol). This is the same for every variant, so the comparisons are fair; the absolute values are slightly optimistic.
- **One day:** S2, S4 and plan A are measured on one day (Nov 14), with choices made on the same day. Only S5 is a held-out test.
- **Old reference runs:** the reference runs (a), and (f) seed 42, are the doc 16 runs and were not retrained. The patched code gives them the same initial weights.
- **One k-means seed in §3:** the cluster rows there are indicative (§3).

**Conclusion of the audit:** no finding changes a decision or a result. Semantic IDs are not kept for news. The one content prior that passed on val failed its pre-registered dev test.

## 16. Plan: the "both" design, article vectors plus semantic-ID prefixes (planned 2026-12-02, before any run)

**Why this design.**
- **The literature:** semantic IDs help a ranking model when they sit next to per-item ID vectors.
  - YouTube (Singh et al., arXiv 2306.08121) replaces hashed video IDs with semantic-ID pieces. The gains are on new and long-tail videos, and appear only when user history is in the model.
  - Meta (Zheng et al., arXiv 2504.02137) uses "prefix-n-gram" vectors next to its dense features: one vector for each prefix (c1), (c1, c2), (c1, c2, c3), summed. The gains are small and come from tail and new items (normalised entropy −0.41% on new items, −0.05% overall).
  - Movie doc 34, the one positive semantic-ID result of this work, is the same design: atomic item vectors plus ID tokens.
- **What our news model lacks:** it has never had a per-article vector. The MiniLM vector already shares information between similar articles. So S2 and plan A tested IDs where the literature does not expect them to help.
- **This step:** add learned per-article vectors (memorisation), then test whether semantic-ID prefixes help next to them (sharing with new and rarely shown articles).
- **What the news papers measure:** the semantic-ID papers on MIND (STORE/LAMIA, arXiv 2409.07276) measure next-article generation. They do not use the impression ranking protocol and do not compare with NRMS or popularity. They give no evidence for this design.

**How much the design can reach** (`news/sid_both_coverage.py`; outputs `output/news/analysis/sid/both_coverage.csv`, `both_coverage.log`, `both_seed_spread.log`; val labels used only for shares of clicks, as §3B):
- **Trained article vectors:** 94.3% of Nov 14 candidate slots, and 92.7% of clicked slots, are articles that appear in a Nov 9–13 impression as a candidate or in a history. These would get a trained article vector.
  - The remaining 48,738 clicked slots (7.3% of 671,044) are never-trained articles. For them the article vector stays at its starting value.
- **Prefixes seen in training, among clicked never-trained slots, ID seeds 42 / 43 / 44:**

  | Prefix | residual codes | random codes (control) |
  |---|---|---|
  | level 1 | 100% / 100% / 100% | 100% / 100% / 100% |
  | levels 1–2 | 85.1% / 90.2% / 86.3% | 67.5% / 76.9% / 54.3% |
  | levels 1–3 (the full code) | 32.1% / 7.8% / 31.8% | 0.1% / 0.8% / 0.1% |

- **So the semantic-ID prefixes can only add something for about 7% of clicks, and for articles shown only a few times.** A full-code match on a new article is most likely a near-copy of an earlier article (same story).
- **The overall effect will therefore be small.** That is why a secondary readout on never-trained articles is fixed below.

**Variants** (`news/nrms_user.py`; all start from the S2 reference (a) `pop_pos_neg8_cscale_cat_fresh`, MiniLM + category + freshness):

| | Variant | Added to the article input |
|---|---|---|
| (a) | `pop_pos_neg8_cscale_cat_fresh` | nothing (reference; the existing doc 16 runs) |
| (k) | `pop_pos_neg8_cscale_cat_art_fresh` | an article vector (32 numbers) |
| (l) | `pop_pos_neg8_cscale_cat_art_pref_fresh` | article vector + residual-code prefix vectors |
| (m) | `pop_pos_neg8_cscale_cat_art_rndpref_fresh` | article vector + random-code prefix vectors (control) |
| (n) | `pop_pos_neg8_cscale_cat_pref_fresh` | residual-code prefix vectors only (Meta's set-up: prefixes in place of the article vector) |
| (o) | `pop_pos_neg8_cscale_cat_art_flatsum_fresh` | article vector + flat k-means vectors (64, 256, 1024) |

**Settings:**
- **Article vector:** one learned row per article of the table, 32 numbers, concatenated to the article input as the category vectors are. It is used for history and candidate articles alike.
- **Prefix vectors:**
  - one table per prefix length (1, 2, 3 tokens), each prefix with its own row, no hashing;
  - the three rows summed into one 32-number vector, which is concatenated;
  - for flat (o), one table per clustering (64, 256, 1024), summed.
- **Start at zero:** the article and prefix tables start at 0, so an article or prefix never seen in training adds nothing. The category and S2 tables start at random, as before; they are unchanged here.
- **IDs:** the ID seed follows the model seed (42 → 42, 1 → 43, 2 → 44), as in S2.
- **Everything else as S2 (§8):** 3 epochs, with the epoch chosen on the fixed 50,000-impression val sample.
- **Runs:** 5 new variants × 3 seeds = 15 runs, about 12 minutes each. The reference (a) is not rerun.
- **Code check before the runs:**
  - the existing variants give identical initial weights after the patch (as §8);
  - a check run (untrained loss and overfit) for each new variant, saved to `output/news/nrms_user/sid_logs/check_<variant>.log`.

**Decision rules (fixed now).** All comparisons are paired over the 431,517 Nov 14 impressions, on seed means. "Passes" means: the seed-mean AUC difference is at least +0.003, it is higher for every seed, and the Wilcoxon p < 0.05 (the §4 rule).
1. **Main question: do semantic IDs help next to article vectors?** Yes if (l) passes against (k) and against its control (m). The same applies to (o) against (k) and (m).
2. **Kept** (candidate for the stack, S3-style): a variant that answers 1 with yes and also passes against the reference (a).
3. **Secondary, new articles (reported whatever the main result):** the slot AUC of clicked never-trained articles (48,738 slots).
   - It counts for (l) or (o) if the seed-mean slot AUC beats (k) by at least +0.02, is higher for every seed, has Wilcoxon p < 0.05 over the clicked slots, and also beats (m) by the same rule.
   - The margin is +0.02 because this band moves a lot between seeds. In the existing runs, its slot AUC ranges over 0.030 for (a), 0.017 for (c), 0.025 for (d) and 0.031 for (e) across the three seeds (`both_seed_spread.log`).
   - A pass here means "the IDs help new articles". It does not make the variant kept.
4. **Descriptive, with the plan A reading rule:**
   - (k) − (a): do article vectors help at all?
   - (n) − (k) and (n) − (a).
5. **Also reported:** AUC by history group, the slot AUC by article band (§3C), and nDCG@10. Number of variants: 5; main comparisons: 4.

**Expected, written before the runs:**
- **(k) − (a):** small, either way. `cum_ctr` already holds each article's click rate, so article vectors can only add how an article fits a reader's taste. They may overfit on articles with few showings.
- **(l) − (k):** below +0.003 overall, since only about 7% of clicks lack a trained article vector. If there is a gain, it is in the never-trained band and among articles with 1–4 clicks.
- **(n) ≈ (k):** the full 3-token prefix is nearly one per article (102,622 codes for 130,379 articles, §7), so prefixes alone act almost like article vectors.
- **(o) ≥ (l):** flat at least as good as residual, as in movie doc 33 and S2.

**What this can and cannot show:**
- **Val only.** Dev has been used by the final test (doc 20) and by S5. The final-test pre-registration ended leaderboard uploads. Any pass here is exploratory: a test would need a held-out set that does not exist now, and using one is the author's decision.
- **One day.** The choice and the measurement are both on Nov 14, as in S2.

**Set-up as run (2026-12-02, before the first result):**
- **Code:** `news/nrms_user.py`, with the flags `art` and `pref`, the function `extra_blocks`, and the 5 variants above.
  - The new tables start at 0 with row 0 as padding (`padding_idx=0`).
  - Each block is summed and then concatenated.
  - Projection input: 480 numbers for (k) and (n), 512 for (l), (m) and (o), against 448 for (a).
- **Existing variants are unchanged:** cat_fresh, fresh, cat_sid_fresh, cat_flat_fresh, sidonly and catonly give identical initial weights before and after the patch, for seeds 42, 1 and 2 (`output/news/nrms_user/sid_logs/both_init_check.log`).
- **Table sizes, ID seed 42:**
  - articles 130,380 rows;
  - residual prefixes 257 / 27,652 / 102,623;
  - random prefixes 257 / 56,673 / 129,895;
  - flat 65 / 257 / 1,025 (each with the padding row).
- **Checks** (`output/news/nrms_user/sid_logs/check_<variant>.log`; ln 9 = 2.1972):

  | Variant | Untrained loss | Untrained val-sample AUC | Overfit loss, pass 60 |
  |---|---|---|---|
  | (k) art | 2.2313 | 0.4917 | 0.0310 |
  | (l) art + pref | 2.2447 | 0.5113 | 0.0172 |
  | (m) art + rndpref | 2.2116 | 0.5080 | 0.0181 |
  | (n) pref | 2.1829 | 0.4777 | 0.0216 |
  | (o) art + flatsum | 2.2103 | 0.4879 | 0.0286 |

- **Comparison code:** `news/sid_both_compare.py` (outputs `output/news/nrms_user/sid_both_compare/`).
- **Runs:** 15, in the order seed 42, 1, 2 and within each seed k, l, m, n, o. Logs are `output/news/nrms_user/sid_logs/<variant>_seed<s>.log`.

## 17. Results: the "both" design (2026-12-02)

**Sources:**
- comparison: `news/sid_both_compare.py`, outputs in `output/news/nrms_user/sid_both_compare/` (`runs.csv`, `rules.csv`, `descriptive.csv`, `auc_by_history_group.csv`, `slot_auc_by_band.csv`, `secondary_never_trained.csv`), log `output/news/nrms_user/sid_logs/sid_both_compare.log`;
- runs: `output/news/nrms_user/<variant>/info.json` (`seed1/`, `seed2/` for the other seeds);
- per-epoch sample AUCs: the run logs `sid_logs/<variant>_seed<s>.log`.

**Checks:** all 15 runs finished with exit 0. Every run has `info.json` and `scores_val.npy`, and no log has an error. The ID-seed lines are 42 / 43 / 44 for model seeds 42 / 1 / 2, as fixed in §16.

**Val AUC (Nov 14, 431,517 impressions):**

| | Variant | seed 42 | seed 1 | seed 2 | mean | nDCG@10 mean |
|---|---|---|---|---|---|---|
| (a) | reference (cat + fresh) | 0.6937 | 0.6973 | 0.6940 | 0.6950 | 0.4165 |
| (k) | + article vector | 0.6878 | 0.6867 | 0.6777 | 0.6840 | 0.4096 |
| (l) | + article + residual prefixes | 0.6903 | 0.6881 | 0.6863 | 0.6883 | 0.4130 |
| (m) | + article + random prefixes | 0.6865 | 0.6850 | 0.6823 | 0.6846 | 0.4084 |
| (n) | + residual prefixes only | 0.6873 | 0.6948 | 0.6892 | 0.6904 | 0.4144 |
| (o) | + article + flat clusters | 0.6949 | 0.6927 | 0.6908 | 0.6928 | 0.4166 |

**Rules 1–2** (`rules.csv`; passes = seed-mean diff ≥ +0.003, every seed higher, Wilcoxon p < 0.05):

| Comparison | seed-mean diff | 95% CI | seed 42 / 1 / 2 | p | passes |
|---|---|---|---|---|---|
| (l) − (k) | +0.0042 | +0.0040 … +0.0045 | +0.0026 / +0.0015 / +0.0087 | < 0.001 | yes |
| (l) − (m) | +0.0037 | +0.0034 … +0.0039 | +0.0039 / +0.0031 / +0.0041 | < 0.001 | yes |
| (o) − (k) | +0.0087 | +0.0085 … +0.0090 | +0.0071 / +0.0060 / +0.0132 | < 0.001 | yes |
| (o) − (m) | +0.0082 | +0.0079 … +0.0084 | +0.0084 / +0.0076 / +0.0085 | < 0.001 | yes |
| (l) − (a), kept | −0.0067 | −0.0073 … −0.0062 | −0.0033 / −0.0092 / −0.0076 | < 0.001 | no |
| (o) − (a), kept | −0.0022 | −0.0028 … −0.0017 | +0.0012 / −0.0047 / −0.0032 | 0.15 | no |

- **Main question (rule 1): yes, for both (l) and (o).** Next to article vectors, semantic-ID vectors beat both the article-vector model (k) and the random-code control (m) by the fixed rule.
  - The two (l) − (k) seeds 42 and 1 are below +0.003 one by one. The rule asks for a seed-mean of at least +0.003 and every seed higher, so (l) passes as fixed.
- **Kept (rule 2): no variant.** Neither (l) nor (o) passes against the reference (a). Both are lower on the seed mean. For (o) the CI excludes 0 but the Wilcoxon p is 0.15, seed 42 is higher, and nDCG@10 is +0.0002 (`rules.csv`): close to the reference, not above it.

**Rule 4, descriptive** (`descriptive.csv`, plan A reading rule):

| Comparison | seed-mean diff | seed 42 / 1 / 2 | reading |
|---|---|---|---|
| (k) − (a): article vector | −0.0110 | −0.0059 / −0.0107 / −0.0163 | lower |
| (n) − (k) | +0.0064 | −0.0005 / +0.0081 / +0.0115 | no clear difference |
| (n) − (a): prefixes only | −0.0046 | −0.0064 / −0.0026 / −0.0048 | lower |

**Why the main question is "yes" but nothing is kept: the article vectors overfit.**
- The reference (a) chose epoch 3 for every seed (`info.json`, `best_epoch`).
- Of the 12 new runs with an article vector, 10 chose epoch 1 and 2 chose epoch 2. In 12 of the 15 runs the val-sample AUC falls with every epoch, for example (k) seed 2: 0.6789, 0.6750, 0.6690 (run log).
  - The prefixes-only variant (n) chose epoch 2 for seed 1 and epoch 1 for seeds 42 and 2.
- So the semantic-ID gain in rule 1 is a partial repair of the damage the article vector does (−0.0110). It is not a gain over the model without article vectors.
- The repair comes from the grouping, not from the extra parameters: random prefixes (m) leave the article-vector model where it was (0.6846 against 0.6840, `runs.csv`).
- Flat clusters repair the most and come close to the reference (−0.0022). Residual prefixes repair less, and less than prefixes alone (n) achieve without the article vector.

**AUC by history group, seed mean** (`auc_by_history_group.csv`):

| Group | (a) | (k) | (l) | (m) | (n) | (o) |
|---|---|---|---|---|---|---|
| 0 | 0.6037 | 0.5971 | 0.5954 | 0.6004 | 0.5969 | 0.6003 |
| 1–3 | 0.6487 | 0.6388 | 0.6417 | 0.6428 | 0.6453 | 0.6460 |
| 4–10 | 0.6772 | 0.6678 | 0.6716 | 0.6699 | 0.6752 | 0.6766 |
| >10 | 0.7089 | 0.6971 | 0.7019 | 0.6967 | 0.7034 | 0.7062 |

- The reference (a) is highest in every group. The article vector loses in every group, most of all for readers with more than 10 clicks (0.7089 → 0.6971).

**Slot AUC of clicked articles, by band, seed mean** (`slot_auc_by_band.csv`; bands as §3C, plus clicked never-trained articles):

| | never seen | shown, never clicked | 1–4 clicks | 5–19 clicks | 20+ clicks | never trained |
|---|---|---|---|---|---|---|
| (a) | 0.7617 | 0.6148 | 0.7316 | 0.6855 | 0.7317 | 0.7698 |
| (k) | 0.8230 | 0.5998 | 0.6261 | 0.7497 | 0.7861 | 0.8342 |
| (l) | 0.7977 | 0.6084 | 0.6371 | 0.7480 | 0.7882 | 0.8048 |
| (m) | 0.8258 | 0.6000 | 0.6248 | 0.7435 | 0.7879 | 0.8347 |
| (n) | 0.7449 | 0.6111 | 0.6677 | 0.7121 | 0.7818 | 0.7497 |
| (o) | 0.8120 | 0.6171 | 0.6411 | 0.7514 | 0.7863 | 0.8207 |
| share of clicks | 0.0753 | 0.2736 | 0.3052 | 0.0649 | 0.2809 | 0.0726 |

- **The article vector moves the score between bands.**
  - It raises articles never seen before Nov 14 and those with 5 or more clicks.
  - It lowers articles with 1–4 clicks (0.7316 → 0.6261). This is the largest band, 30.5% of clicks.
- **A possible reason (a reading, not tested):** articles shown in training get a learned vector, and the many that were shown but rarely clicked learn a low one. A never-trained article keeps its zero vector and so ranks above them.

**Rule 3, secondary: never-trained clicked articles** (`secondary_never_trained.csv`, 48,738 slots):

| Comparison | seed-mean diff | seed 42 / 1 / 2 | p | passes |
|---|---|---|---|---|
| (l) − (k) | −0.0294 | −0.0282 / +0.0009 / −0.0611 | < 0.001 | no |
| (l) − (m) | −0.0299 | −0.0337 / +0.0085 / −0.0645 | < 0.001 | no |
| (o) − (k) | −0.0135 | −0.0147 / −0.0016 / −0.0242 | < 0.001 | no |
| (o) − (m) | −0.0140 | −0.0202 / +0.0059 / −0.0276 | < 0.001 | no |

- **No.** On never-trained articles the semantic-ID variants are lower than (k) and (m). This is the band where the literature reports the gains (YouTube, Meta).
- It fits the reading above. A trained prefix vector pulls a new article towards the older articles that share its prefix, so it loses the zero-vector lift. That lift is a side effect of how articles are shown; nothing about the IDs explains it.

**Against the expectations written in §16:**

| Expected | Result |
|---|---|
| (k) − (a) small, either way | **not met:** −0.0110, lower for every seed; the article vectors overfit |
| (l) − (k) below +0.003; any gain in the never-trained and 1–4-click bands | **not met:** +0.0042 overall; never-trained band lower (−0.0294); 1–4-click band higher (0.6261 → 0.6371) |
| (n) ≈ (k) | **not met:** (n) is +0.0064 on the mean, "no clear difference" by the reading rule (seed 42 −0.0005) |
| (o) ≥ (l) | **met:** 0.6928 against 0.6883, as in movie doc 33 and S2 |

**Reading:**
- **What reproduces from the literature:** semantic IDs help a model that has per-item vectors, and they beat a random-code control. This is the first news result in which semantic IDs pass a fixed rule.
- **What does not reproduce:** per-item vectors hurt this news model, so the design starts from a worse model. MIND articles live one to two days, and `cum_ctr` already carries each article's click rate. The article vector mostly learns the same thing, overfits, and breaks the 1–4-click band.
- **Gains on new items:** the YouTube and Meta papers report them; here the semantic-ID variants are lower on new items.
- **Nothing is kept.** No variant beats the reference, so the stack, the dev set and the leaderboard are untouched. With S2, S4 and plan A, this is the fourth time semantic IDs do not improve the news model. It is also the first time they help in a fixed comparison.
- **Not tested, would need a new plan:**
  - regularising the article vector (weight decay, dropout, or training it only on articles with enough showings);
  - prefixes summed in the S2 position (tokens next to category without an article vector, as summed prefix-n-grams rather than the S2 concatenation).
