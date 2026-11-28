# Pre-registration: news final test (MIND-large dev) and external leaderboard check

**Status: FROZEN (2026-11-28).** Drafted 2026-11-23; all OPEN items settled by the author on 2026-11-28 (marked **Decided**). This file does not change after this commit. Results go to `thesis/news_documentation/results_log.md` and `leaderboard_results.md`.
- Methods without a validation run (LLM methods, semantic IDs) are left out of this final test (§3, M10+).
- **The freeze:** commit this file with the status changed to FROZEN. After the freeze, nothing in this file changes.
- **The runs:** every method listed is run **once** on dev, and every leaderboard model is submitted **once**.

Protocol details: `thesis/news_documentation/06_protocol.md`. Code: `news/news_protocol.py`. Validation evidence: news docs 09–13 and `thesis/news_documentation/results_log.md`.

---

## 1. Data

| Role | Data | Impressions |
|---|---|---|
| Training (validation stage) | train impressions of Nov 9–13 | 1,801,231 |
| Validation (all choices) | train impressions of Nov 14 (`val`) | 431,517 |
| **Final test** | MIND dev, Nov 15 (`dev`) | 376,471 |
| Final test, LLM methods | fixed sample `dev_llm`: 2,500 per history group | 10,000 |
| External check (§6) | MIND test, Nov 16–22, labels hidden | 2,370,727 (`output/news/final_test/test_split_facts.json`) |

- **Final models.** Every setting is fixed on validation (§3). **Decided: (b) the models as trained on Nov 9–13 score dev; nothing is refit.**
  - Considered: (a) refit on Nov 9–14, because doc 13 found that the relation between popularity features and clicks changes from day to day.
  - Reasons for (b): the dev scores then come from exactly the models measured on Nov 14 and uploaded to the leaderboard; the dev scoring code is checked for these models (§7); and M9 cannot be refit, because its level 2 needs a day that level 1 has not seen. The cost is one day less of training data, the same for every method.
  - Hybrid E and the switch have no trained parameters besides α and the per-group choice, which stay as fixed below.
- **Features:** clicks from earlier days only (doc 02 §4); showings up to the impression time. MiniLM vectors for every article: doc 10.
- **User profile:** the MIND history field only. **Decided:** the user's own clicks in earlier impressions (doc 06 §4) are not added; this was never run on validation.

**Earlier use of dev.** 12 development runs were scored on dev before this protocol (doc 04, results_log.md). This includes the 15-feature LightGBM (M4) at AUC 0.682. Doc 06 also reported M4 against popularity by history group on dev. Those numbers are not final results. Every method below is run again under this protocol. Where a hypothesis was already seen on dev, §4 says so.

## 2. Metrics and groups

- **Primary metric: AUC.** It is the main metric of the MIND leaderboard.
- **Secondary metrics:** MRR, nDCG@5, nDCG@10. nDCG@10 is the one to compare with the movie chapter.
- **Report:** every result for all impressions and for history groups 0 / 1–3 / 4–10 / >10.
- **LLM sample:** per-group means, plus an estimate for the whole dev set weighted by the dev group shares (3.0% / 7.2% / 22.6% / 67.2%).

## 3. Methods

Each method's settings and validation result (AUC / nDCG@10, Nov 14) are shown below.

| # | Method | Settings fixed on validation | Val AUC / nDCG@10 | Source doc |
|---|---|---|---|---|
| M1 | Popularity: `cum_ctr` | smoothed click rate over all earlier days, m = 10 | 0.6076 / 0.3309 | 03, 07 |
| M2 | Content alone | cosine between the candidate and the mean MiniLM vector of the history; 0 for an empty history | 0.6319 / 0.3729 | 09 |
| M3 | Hybrid E | α·content + (1 − α)·`cum_ctr`, both min-max rescaled per impression; α per history group 0 / 0.3 / 0.4 / 0.5 (groups 0 / 1–3 / 4–10 / >10) | 0.6603 / 0.3827 | 09 |
| M4 | LightGBM, 15 features | lambdarank; 5 MiniLM + 10 popularity features; 100 trees, learning rate 0.05, 15 leaves, seed 42, other LightGBM defaults | 0.6655 / 0.3933 | 04, 11 |
| M5 | Per-group switch | group 0: M1; groups 1–3 and 4–10: M3; group >10: M4 | 0.6676 / 0.3917 | 12 |
| M6 | LightGBM, 5 MiniLM + monotone `cum_ctr` | as M4, but the only popularity feature is `cum_ctr`, with a rising monotone constraint | **0.6750 / 0.3935** | 13 |
| M7 | *not included:* XGBoost copy of M6 | **Decided:** left out; it was never run on validation | — | — |
| M8 | Neural seed average (docs 14, 16) | The mean of the within-impression standardised scores ((score − mean) / sd, 0 if all equal) of `nrms_user_pop_pos_neg8_cscale_cat_fresh` trained with seeds 42, 1 and 2, for every impression, including empty histories (no switch). Model: frozen MiniLM vector + learned category and subcategory vectors (32 each) per article, projected to 256; self-attention + pooling over the last 50 clicks; 8 negatives; content weight per history group; popularity term with 4 inputs (log `cum_ctr`, log(1 + age in hours), log(1 + showings in the last hour), `older_than_log`; standardised on the training days) and one weight per input and group; AdamW 0.001, batch 512, dropout 0.2, 3 epochs, epoch per seed chosen on a 50,000-impression val sample (epoch 3 for all three seeds). No weight or setting of the average is tuned. Empty histories on val: 0.6072 vs M1 0.6049 (+0.0023, 95% CI −0.0027 to +0.0074). **Decided:** included, as trained on Nov 9–13 (§1), with hypotheses H7, H8 and H9 (§4). Dev scoring: `news/dev_scoring.py` (§7). Earlier candidates, not chosen: the doc 15 blend + switch (0.6921 / 0.4107); the blend of this seed average with M6 (0.7005 / 0.4174, doc 16 §6b) | 0.6996 / 0.4208 | 14, 15, 16 |
| M9 | No-article stack, settings frozen 2026-11-27 (§7; docs 17–19) | **Level 1:** the ten doc 17 models as trained on Nov 9–13, not refit: `cum_ctr` (M1), content (M2), M4, M6, M8, the text-only neural model, XGBoost rank, LightGBM binary, pointwise MLP, logistic regression (the MLP and logistic regression as retrained with saved weights, doc 18 §6). **Inputs (14 per candidate):** the ten level-1 scores, each standardised within its impression; their mean and sd; log(1 + history length); log impression size. No raw article input (`cum_ctr`, age, category). **Level 2:** five stackers trained on all of Nov 14 (early stopping on a fixed 10% of its users): listwise MLP 128-64; XGBoost `rank:ndcg`; the same from the neural score (`base_margin`); a listwise linear stacker with one weight per input and history group; LightGBM `lambdarank`; settings of doc 19 §2. **Level 3:** the equal mean of the five level-2 scores, each standardised within its impression, for every impression (no switch). Nothing is retrained for dev: the saved models listed in `output/news/stack_lb/frozen/manifest.json` score dev. The stack is not refit on Nov 9–14 whatever §1 decides, because level 2 needs a day that level 1 has not seen. Validation (day split: level 1 Nov 9–12, level 2 Nov 13, so not the frozen models): empty histories 0.6003 vs M1 0.6049. Leaderboard (the frozen design, 1071352): 0.7002 (M8 0.6957). **Decided:** included, with hypothesis H8 (§4) | 0.7007 / 0.4292 | 17, 18, 19 |
| M10+ | *not included:* LLM methods (N3–N5), semantic IDs (N7) | **Decided:** left out of this final test; none has a validation run. Each will get its own pre-registration once its validation run exists, and is then scored once on the fixed `dev_llm` sample (§1) and reported as a separate test | — | 05 |

Validation selection was heavy: 17 α values per group for M3, 3 candidates per group for M5, 7 LightGBM variants for M6, and 10 neural variants plus 2 seed averages and 2 blends for M8. The cat + fresh variant and the choice of the seed average over the blend were made after the results were seen on val. For M9: two input sets for level 2 (the no-article set was chosen on Nov 14, doc 18 §5.3), an earlier stack design that leaked (doc 18), and 5 stackers whose list and settings were fixed before they were run. The validation numbers above are therefore optimistic. That is why they are tested again here.

## 4. Hypotheses and tests

- **Test:** paired two-sided Wilcoxon signed-rank test per impression, plus the 95% interval of the mean difference.
- **Correction:** Bonferroni over H1–H9, so each test uses α = 0.05 / 9 ≈ 0.0056 (and a 99.44% interval for the non-inferiority hypotheses H3 and H9).
- **Non-inferiority margin:** 0.005 AUC (**Decided**).

| # | Comparison | Group(s) | Expected direction | Validation evidence |
|---|---|---|---|---|
| H1 | M3 Hybrid E vs M1 popularity | all impressions | M3 > M1 | +0.053 AUC (doc 09) |
| H2 | M6 vs M4 | all impressions | M6 > M4 | +0.0095 vs the saved M4 (0.6750 vs 0.6655, doc 13) |
| H3 | M6 vs M1 | group 0 (empty history) | non-inferior: the lower bound of the 99.17% interval of M6 − M1 is above −0.005 | −0.0028 (95% CI −0.0054 to −0.0002), so borderline (doc 13) |
| H4 | M4 vs M1 | group 0 | M4 < M1 | −0.020 on val (doc 11). **Already seen on dev** in development (doc 06: 0.604 vs 0.623), so this is a confirmation, not a fresh test |
| H5 | M6 vs M5 switch | all impressions | M6 > M5 | +0.0073 (doc 13) |
| H6 | M2 content vs M1 popularity | groups 4–10 and >10, each tested | M2 > M1 | content beats popularity from 4 history articles (doc 09) |
| H7 | M8 neural seed average vs M6 | all impressions | M8 > M6 | 0.6996 vs 0.6750 (docs 13, 16); leaderboard 0.6957 vs 0.6679 |
| H8 | M9 stack vs M8 | all impressions | M9 > M8 | +0.0011 AUC (95% CI +0.0006 to +0.0016) for the day-split stack, whose level 1 had one day less of training than M8 (doc 19); leaderboard: frozen M9 0.7001 vs M8 0.6957 |
| H9 | M8 vs M1 | group 0 (empty history) | non-inferior: the lower bound of the 99.44% interval of M8 − M1 is above −0.005 | +0.0023 (95% CI −0.0027 to +0.0074, doc 16) |

H6 has two comparisons. **Decided:** one hypothesis that needs both groups to pass, each at α = 0.0056 (an intersection-union test, so no further correction is needed).

**Reported without a test:** every method in every group, on all four metrics. This includes M6 vs M3 and M6 vs M2.

## 5. What would change the conclusions

| # | Confirmed if | Rejected or weakened if | What it would mean |
|---|---|---|---|
| H1 | M3 − M1 > 0, p < 0.0056 | not significant, or M3 < M1 | content similarity does not add to popularity for news, against doc 09 |
| H2 | M6 − M4 > 0, p < 0.0056 | M6 ≤ M4 | the extra 9 popularity features fail on Nov 14 but not on Nov 15. The doc 13 finding is then specific to that day, and the thesis must say the feature choice does not carry over |
| H3 | lower bound > −0.005 | lower bound ≤ −0.005 | one learned ranker can (or cannot) replace popularity for new users; if not, the switch (M5) stays the practical answer for group 0 |
| H4 | M4 − M1 < 0, p < 0.0056 | not significant | the "popularity is the bar for new users" result does not hold for the 15-feature ranker on Nov 15 |
| H5 | M6 − M5 > 0, p < 0.0056 | M6 ≤ M5 | a group switch is as good as or better than one ranker; the thesis recommends the switch |
| H6 | M2 − M1 > 0 in both groups, p < 0.0056 | either group fails | content alone needs a longer history on Nov 15 than on Nov 14 |
| H7 | M8 − M6 > 0, p < 0.0056 | M8 ≤ M6 | the learned user encoder does not beat the best tree ranker; the gain on Nov 14 came from selection on that day |
| H8 | M9 − M8 > 0, p < 0.0056 | M9 ≤ M8 | stacking ten models does not add to the neural model alone; the thesis recommends the single model |
| H9 | lower bound > −0.005 | lower bound ≤ −0.005 | one neural model can (or cannot) serve new users as well as popularity, without a switch |

All results are reported, whichever way they go. No method is added, removed or changed after the freeze.

## 6. External check: MIND leaderboard (hidden test set)

- **Purpose:** an untouched test whose labels nobody can see, and a score that can be compared with published MIND results. It does **not** test H1–H9. The leaderboard returns only the means over all impressions, so there are no per-group results and no paired tests.
- **Where:** the official MIND leaderboard. `news/mind_eval.py` (`write_submission`) points to Codabench competition 13967, phase "Official Test". The old CodaLab page (competition 420) lists the Official Test phase with "Competition Ends: Never".
  - **Checked by the author on 2026-11-23** (registered, "My Submissions" tab, phase "Official Test"): the limit is 10 submissions per day and 999 in total. The phase never ends.
  - Whether a submission appears on the public leaderboard automatically was not checked; it does not affect the study (**Decided:** dropped).
- **File:** `prediction.zip` containing only `prediction.txt`. Each line is `ImpressionID [r1,r2,...]`: the rank of each candidate in file order, where 1 is the top. It is written and format-checked by `mind_eval.write_submission()` into `output/news/submissions/<name>/`.
- **Submitted models, once each:**
  - M1 popularity;
  - M4 LightGBM 15;
  - M6 LightGBM 5 MiniLM + monotone `cum_ctr`.

  **Decided:** no refit for the leaderboard either; every upload uses the Nov 9–13 models (level 2 of the stack: Nov 14), as already done for M6, M8 and the stack.
- **Test-week features:** popularity uses clicks up to Nov 15 only, because test labels are hidden; showings are known up to the impression time. Popularity therefore gets staler over the 7 test days. This is a harder setting than dev, so the scores are not comparable with the dev results.
- **No click feedback in the test week (found 2026-11-23 after the M1 upload, from features alone):**
  - 83.3% of test candidate slots have no earlier showing, so their `cum_ctr` is the prior (dev: 5.4%; `popularity_coverage_dev_test.json`).
  - M1 scored 0.5139 (`thesis/news_documentation/leaderboard_results.md`).
  - On the leaderboard, popularity is near random, and rankers can only use content and showing counts. The leaderboard therefore tests a different setting from dev and cannot be compared with it.
  - **Decided:** the uploads made so far stay as they are, all reported in `leaderboard_results.md`: M1, M6, M8, the M8 + M6 blend, the stackers of docs 18–19 and the frozen M9. M4 is uploaded once as planned, as trained on Nov 9–13. No other uploads follow.
- **Composition:** only 1.2% of test impressions have an empty history (dev: 3.0%), and 74.8% have more than 10 history articles (`test_split_facts.json`). The test set mostly measures users with a long history.
- **Who uploads:** the files are prepared in this project; the upload is made by the author from their own leaderboard account.
- **Reporting:** all four metrics are reported as returned, for every submitted model, whatever their rank. No further submissions are made after the results are seen. If an upload is rejected for its format, it is fixed and uploaded again; that does not count as a second submission.

## 7. Freeze of M9 (2026-11-27)

M9 is frozen ahead of the rest of this file, because its models already exist and its leaderboard score is known.

- **Frozen:** the method of §3 (M9 row) and the trained models. The leaderboard stackers kept only their test scores, so all five were trained again with the same code, data, settings and seed, and saved (`news/stack_freeze.py`, `output/news/stack_lb/frozen/`). The saved models are the frozen ones.
- **Record:** `output/news/stack_lb/frozen/manifest.json` holds the SHA-256 of every level-1 and level-2 model file and of the code.
- **Retrained vs uploaded** (test-week scores; `frozen/<model>/info.json`, `manifest.json`):

  | Stacker | Stopped at | Pearson with the uploaded scores | Test impressions in the same order |
  |---|---|---|---|
  | `xgb_rank` | 1,594 rounds | 1.0000 | 100% |
  | `xgb_over_nn` | 1,025 rounds | 1.0000 | 100% |
  | `lgbm_rank` | 518 rounds | 1.0000 | 100% |
  | `linear` | epoch 10 | 1.0000 | 99.997% |
  | `mlp_list` | epoch 20 | 0.9932 | 17.7% |
  | **level 3** | — | 0.9997 | 33.3% |

  The three tree stackers are identical to the uploaded ones and the linear one is identical up to rounding. The MLP stacker trained on the GPU came out slightly different, as the level-1 MLP did (doc 18 §6). The frozen level 3 is therefore a near-copy of 1071352, not the same file: its 0.7002 is an estimate for the frozen M9, not its score. (A test impression has 39 candidates on average, so a single swap anywhere changes its order.)
- **Dev scoring code (2026-11-28):** `news/dev_scoring.py` scores every method of the final test: M1–M6, M8 and M9, with the Nov 9–13 models (M9's level 2: Nov 14). M3 and M5 are built from the level-1 scores with the settings of §3. One code path serves every split; only the impressions and the feature files (`output/news/features/<name>_<split>.npy`) change.
  - **Checked on the first 20,000 test impressions** (787,307 candidate slots; `output/news/final_test/dev_scoring_check.json`): every level-1, level-2 and level-3 score equals the stored test-week score exactly (max |diff| 0), and so do the MiniLM features. M3 and M5 have no stored test scores; they were built and are finite. No dev data was used.
  - **Checked on Nov 14** (`dev_scoring_check_val.json`): each of the ten level-1 models reproduces its saved val scores (max |diff| at most 9.5e-07), and M1–M6 and M8 give exactly the per-impression metrics of their saved val runs (`single_cum_ctr`, `single_content_mean`, `hybrid_e_content_cumctr`, `lgbm_minilm_pop15`, `group_switch_auc`, `lgbm_minilm_cumctr_mono`, `nrms_catfresh_seedavg3`), for every impression and every metric. The α values of M3 and the per-group choice of M5 are read from the val runs and checked against §3. M9 cannot be checked on Nov 14, because its level 2 was trained there.
  - **The dev run** (`python news/dev_scoring.py dev`) refuses to start unless this file's status is FROZEN and every frozen model file matches its SHA-256 in the manifest. It writes scores only (`output/news/final_test/dev_scores/`), never reads dev labels and never evaluates; evaluation is a separate step.
  - Output files: `M1.npy` … `M9.npy` (no M7), plus every level-1 and level-2 score, in `output/news/final_test/dev_scores/`.
- **Leaderboard:** M9 was uploaded once, before this freeze (1071352, 0.7002). The linear stacker (1071351) and the MLP stacker (1071224) were also uploaded on their own. These were the only uploads of the stack, and they are reported in `thesis/news_documentation/leaderboard_results.md`. **Decided 2026-11-28:** the frozen M9 is uploaded once, to give the leaderboard score of the frozen models themselves (`news/stack_freeze_submit.py`, `output/news/submissions/stack_na_l3_frozen/`; the frozen model hashes are checked before the file is built). Its score is reported whatever it is, next to 1071352. No other stack uploads follow.
- **Leaderboard result of the frozen M9 (2026-11-28):** 1072725, AUC 0.7001, MRR 0.3505, nDCG@5 0.3840, nDCG@10 0.4408 (`output/news/submissions/stack_na_l3_frozen/scores_1072725.json`). 1071352 scored 0.7002.
- **Earlier use of dev:** no dev score of the stack (levels 2 and 3) has been computed. Two of its level-1 models were scored on dev in development, before this protocol (§1, `output/news/results/dev_summary.csv`): `single_cum_ctr` (M1) and `lgbm_minilm_pop15` (M4).
