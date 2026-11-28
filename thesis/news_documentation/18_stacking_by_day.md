# 18. Stacking, levels 2 and 3: a leak, and the stack trained by day

**Date:** 2026-11-26, leak check and leaderboard 2026-11-27 · **Test day:** Nov 14 (val split, 431,517 impressions); leaderboard: MIND test, Nov 16–22 · **Code:** `news/stack_level2.py` (leaky design, stopped), `news/stack_day.py`, `news/nrms_user.py stackday`, `news/leak_check.py`, `news/stack_leaderboard.py` · **Outputs:** `output/news/stack/level2/` (leaky), `output/news/stack_day/`, `output/news/leak_check/`, `output/news/stack_lb/`

## 1. The first design leaked

Doc 17 planned to train level 2 on Nov 14 itself, with 5 folds split by user, and to score each Nov 14 impression out of fold. The first level-2 model, an MLP stacker (`l2_mlp_list`), gave:

| Run (val, out of fold) | AUC | nDCG@10 | AUC, empty history |
|---|---|---|---|
| `l2_mlp_list` (folds by user, same day) | 0.7461 | 0.4672 | 0.6628 |
| `nrms_catfresh_seedavg3` (M8) | 0.6996 | 0.4208 | 0.6072 |
| popularity (`cum_ctr`) | 0.6076 | 0.3309 | 0.6049 |

(`output/news/stack/level2/mlp_list/info.json` and `compare_vs_nrms_catfresh_seedavg3_AUC.csv`.)

**+0.0464 AUC over the best single model was too good.** The giveaway was users with an empty history. There, every level-1 model has only article information, and none beats popularity by much. Yet the stacker gained +0.0557 AUC over M8 for exactly these users.

**The cause.** Level 2 saw raw article inputs: `cum_ctr`, age and category. Within one day `cum_ctr` is fixed per article, so together with age and category it nearly identifies the article. Folds split by user do not split articles. The stacker therefore learned from the other folds which articles were clicked *on Nov 14*, then used that on held-out users of the same day. That information does not exist when the model is used: a model applied to Nov 15 can only have been trained on earlier days.

The run was stopped after the MLP stacker; its numbers are kept only as a record of the leak (`l2_mlp_list` in `results_log.md`, marked as leaky). Section 5 tests this explanation directly, and section 6 confirms it on the hidden test set.

## 2. The stack trained by day

Every level is now trained on an earlier day than it is tested on, as it would be used:

| Level | Trained on | Scores | Tested on |
|---|---|---|---|
| 1: the ten models of doc 17 | Nov 9–12 | Nov 13 and Nov 14 | — |
| 2: three stackers | Nov 13 | Nov 14 | Nov 14 |
| 3: equal mean of the level-2 scores | no training | Nov 14 | Nov 14 |

No Nov 14 label is used to fit or tune anything. All settings were fixed in advance (doc 17 and `stack_level2.py`).

**Level 1, refit on Nov 9–12.**
- `pop`, `content`: no training.
- `lgbm15`, `lgbm_mono`: M4 and M6 settings, on all Nov 9–12 impressions.
- `nrms_catfresh`: the cat + fresh neural encoder, seeds 42, 1 and 2, each trained for a fixed 3 epochs (the last one is used; no epoch is chosen on a test day); the three scores are standardised within each impression and averaged, as for M8. `nrms_base`: the content-only encoder, seed 42.
- `xgb_rank`, `lgbm_binary`, `mlp`, `logreg`: the doc 17 settings, on a random 20% of the Nov 9–12 impressions (269,547 impressions, 9.68 million rows; 26,954 impressions held out for early stopping).

**Level 2, trained on Nov 13.** Inputs per candidate (17): the 10 level-1 scores, each standardised within its impression; their per-impression mean and spread; log history length; log impression size; `cum_ctr`; age in hours; category. Early stopping uses all impressions of a fixed 10% of the Nov 13 users.
- `xgb_rank`: XGBoost `rank:ndcg`, η 0.05, depth 6, GPU; stopped at 2,039 rounds.
- `xgb_over_nn`: the same, but starting from the neural score (`base_margin` = standardised `nrms_catfresh`), so the trees learn only corrections ("boost over NN"); 2,091 rounds.
- `mlp_list`: MLP 128-64, listwise loss (each click against 8 non-clicked candidates of its impression); 20 epochs.

**Level 3:** the three level-2 scores, each standardised within its impression, averaged with equal weights.

**The fair baseline** is the neural seed average trained on the same days, Nov 9–12 (`sd_l1_nrms_catfresh`). M8 was trained on Nov 9–13: one more day of data, and one day closer to Nov 14. It is shown for reference only.

## 3. Results on Nov 14

### 3.1 Level 1 (trained on Nov 9–12)

AUC by history group; overall nDCG@10 (`output/news/stack_day/level1/summary_d14.csv`):

| Model | 0 | 1–3 | 4–10 | >10 | **all** | nDCG@10 |
|---|---|---|---|---|---|---|
| pop | **0.6049** | 0.6118 | 0.6127 | 0.6056 | 0.6076 | 0.3309 |
| content | 0.5055 | 0.5858 | 0.6223 | 0.6444 | 0.6319 | 0.3729 |
| lgbm15 | 0.5914 | 0.6321 | 0.6579 | 0.6818 | 0.6707 | 0.4015 |
| lgbm_mono | 0.6021 | 0.6379 | 0.6660 | 0.6836 | 0.6744 | 0.3932 |
| **nrms_catfresh** | 0.5990 | **0.6452** | **0.6755** | **0.7062** | **0.6924** | **0.4134** |
| nrms_base | 0.5406 | 0.5993 | 0.6329 | 0.6574 | 0.6449 | 0.3762 |
| xgb_rank | 0.5882 | 0.6338 | 0.6631 | 0.6950 | 0.6810 | 0.4108 |
| lgbm_binary | 0.5559 | 0.6085 | 0.6495 | 0.6887 | 0.6711 | 0.3957 |
| mlp | 0.5727 | 0.6113 | 0.6445 | 0.6825 | 0.6664 | 0.3928 |
| logreg | 0.5757 | 0.6203 | 0.6502 | 0.6759 | 0.6638 | 0.3980 |

Without Nov 13 in training, the neural seed average loses 0.0072 AUC (0.6924 vs 0.6996 for M8). The neural model is still the best and XGBoost still second. LightGBM binary moves from 9th to 4th place.

### 3.2 Levels 2 and 3

| Run | 0 | 1–3 | 4–10 | >10 | **AUC** | **nDCG@10** |
|---|---|---|---|---|---|---|
| `sd_l2_mlp_list` | 0.5988 | 0.6396 | 0.6712 | 0.7045 | 0.6899 | 0.4174 |
| `sd_l2_xgb_over_nn` | 0.5790 | 0.6268 | 0.6671 | 0.7046 | 0.6877 | 0.4141 |
| `sd_l2_xgb_rank` | 0.5728 | 0.6228 | 0.6642 | 0.7040 | 0.6862 | 0.4128 |
| **`sd_l3_mean`** | 0.5878 | 0.6326 | 0.6704 | **0.7073** | 0.6909 | **0.4178** |
| `sd_l1_nrms_catfresh` (fair baseline) | 0.5990 | 0.6452 | 0.6755 | 0.7062 | **0.6924** | 0.4134 |
| `sd_l1_xgb_rank` (best tree model) | 0.5882 | 0.6338 | 0.6631 | 0.6950 | 0.6810 | 0.4108 |
| M8, trained Nov 9–13 (reference) | 0.6072 | 0.6518 | 0.6812 | 0.7139 | 0.6996 | 0.4208 |

The first four rows are AUC by group.

**Paired differences, all impressions** (Wilcoxon p, 95% CI; files `level2/<model>/compare_vs_*.csv`, `level3/compare_vs_*.csv`):

| | AUC diff [95% CI] | nDCG@10 diff [95% CI] |
|---|---|---|
| level 3 − neural, Nov 9–12 | −0.0015 [−0.0020, −0.0009], p 0.004 | **+0.0044** [+0.0038, +0.0050], p 7e-62 |
| `mlp_list` − neural, Nov 9–12 | −0.0025 [−0.0030, −0.0019], p 4e-19 | +0.0040 [+0.0034, +0.0046], p 1e-38 |
| `xgb_over_nn` − neural, Nov 9–12 | −0.0047 [−0.0053, −0.0041], p 2e-28 | +0.0007 [+0.0001, +0.0013], p 0.001 |
| `xgb_rank` − neural, Nov 9–12 | −0.0062 [−0.0068, −0.0056], p 2e-45 | −0.0006 [−0.0012, −0.00004], p 0.39 |
| level 3 − best tree model (`sd_l1_xgb_rank`) | +0.0100 [+0.0093, +0.0106] | +0.0070 [+0.0063, +0.0077] |
| level 3 − M8 (reference) | −0.0087 [−0.0093, −0.0081] | −0.0030 [−0.0036, −0.0024] |

**Level 3 vs the neural model, by history group:**

| Group | n | AUC diff [95% CI] | nDCG@10 diff [95% CI] |
|---|---|---|---|
| 0 | 11,393 | −0.0113 [−0.0161, −0.0065] | −0.0057 [−0.0099, −0.0016] |
| 1–3 | 29,744 | −0.0125 [−0.0154, −0.0097] | −0.0053 [−0.0077, −0.0030] |
| 4–10 | 94,697 | −0.0051 [−0.0064, −0.0038] | −0.0004 [−0.0017, +0.0008] |
| >10 | 295,683 | +0.0012 [+0.0006, +0.0018] | **+0.0073** [+0.0066, +0.0080] |

For empty histories, popularity alone (0.6049 AUC, 0.3288 nDCG@10) beats level 3 (0.5878, 0.3167) and every level-2 model.

## 4. What it means

- **Trained honestly, stacking gives a mixed result.** Level 3 beats the neural model trained on the same days on nDCG@10 (+0.0044) but loses on AUC (−0.0015). Every bit of the nDCG@10 gain comes from users with more than 10 clicks in their history. For users with 0–3 clicks, the stack is worse on both metrics.
- **The leak was worth +0.05 AUC.** The same MLP stacker gives 0.7461 when trained on the test day and 0.6899 when trained on the day before. Most of the gain from stacking in the first design was day-specific article information, not a better mix of models.
- **The MLP stacker is the best level-2 model**, and the only one that keeps level with the neural model for empty histories (0.5988 vs 0.5990). The two XGBoost stackers lose 0.020–0.026 AUC there.
- **A likely reason the trees do worse (untested):** their early-stopping users are on the same day as their training users (Nov 13), so the stopping set has the same leak in a smaller form. Held-out nDCG@10 on Nov 13 reached 0.503 for both, but they score 0.413–0.414 on Nov 14. They ran for over 2,000 rounds, and `cum_ctr`, category and impression size together take 0.30–0.41 of their total gain. That is the pattern of a model that learns which articles did well on Nov 13, which does not carry over to Nov 14. Early stopping on a later day, or dropping the raw article inputs, would test this.
- **Level 3 helps a little over its best member:** +0.0010 AUC / +0.0004 nDCG@10 over `mlp_list`.
- **The stack still does not reach M8**, which simply has one more day of training data (−0.0087 AUC, −0.0030 nDCG@10). In use, level 1 would be refit on Nov 9–13 and level 2 trained on Nov 14. The fair comparison above suggests that stack would gain about +0.004 nDCG@10 over M8 and lose about 0.0015 AUC, with losses for users with short histories. That is an estimate from Nov 14, not a test.
- **With these inputs, M8 stays ahead.** The stack costs 10 level-1 models plus 3 stackers, and it is worse on AUC and for new users. Its one gain, nDCG@10 for heavy users, is not the pre-registered primary metric. Section 5.3 changes this picture: without the raw article inputs, the stacker beats the same-days neural model on both metrics.

## 5. Leak check (2026-11-27)

Was the 0.7461 of section 1 really a leak? Two tests on Nov 14 (`news/leak_check.py`, outputs `output/news/leak_check/`).

### 5.1 How much does the same-day click rate of an article tell?

Each candidate is scored by nothing but its article's click rate **on Nov 14 itself**, smoothed as in doc 03 (m = 10):

| Score (no model) | AUC | AUC, empty history | nDCG@10 |
|---|---|---|---|
| `cum_ctr`: click rate on earlier days (used everywhere in this study) | 0.6076 | 0.6049 | 0.3309 |
| Nov 14 click rate among the users of the other 4 folds (`leak_ctr_otherfolds`) | 0.6561 | 0.6483 | 0.3674 |
| Nov 14 click rate in strictly earlier impressions, any user (`leak_ctr_earlier`) | 0.6535 | 0.6470 | 0.3633 |

- Knowing an article's click rate on the scored day is worth about **+0.05 AUC on its own**, the size of the gain of section 1, and it works for users with no history as well.
- The other folds had shown almost every candidate article that day (99.99% of candidate slots, median 30,486 showings).
- The "earlier impressions" version uses only the past, so a live system with real-time clicks could know it. Our protocol cannot: scoring Nov 15 with Nov 15 clicks would use the test labels, and the leaderboard test week has no labels at all.

### 5.2 The same stacker, trained on the same day or the day before

The listwise MLP stacker of section 1, with exactly the same settings, on three input sets. Only the training day differs: other users of Nov 14 (5 folds by user, the folds of the leaky run) or Nov 13 (level 1 fit on Nov 9–12, as in section 2). The "article only" inputs are identical numbers in both files (checked).

| Stacker inputs | Trained on other Nov 14 users | Trained on Nov 13 | Gap |
|---|---|---|---|
| Article only: `z_pop`, log impression size, `cum_ctr`, age, category (no user information) | 0.6726 | 0.6007 | **+0.0719** |
| All 17 (section 1 / section 2) | 0.7461 | 0.6899 | **+0.0562** |
| 14: all without `cum_ctr`, age, category | 0.7260 | 0.6988 | **+0.0272** |

(AUC on Nov 14; runs `leak_mlp_<set>_<protocol>`, `l2_mlp_list`, `sd_l2_mlp_list`.)

- **The article-only stacker settles it.** It knows nothing about the user, yet same-day training adds 0.072 AUC (empty histories: 0.6650 vs 0.5984). That gain can only come from knowing which articles were clicked on Nov 14. Trained on Nov 13, the same inputs score below `cum_ctr` alone (0.6007 vs 0.6076).
- **No input contains the leak.** Every input is computed from earlier days. The cause is the training labels from the test day; the inputs only decide how easily the stacker can recognise an article and use them. `cum_ctr`, age and category together nearly identify an article within a day, and removing them halves the gap (0.0562 → 0.0272). The rest goes through the z-scores, several of which depend on popularity; which ones carry it was not tested.

### 5.3 A by-product: the stacker without raw article inputs

Section 4 guessed that the raw article inputs hurt the honest stacker. The day-trained rows of 5.2 confirm it. Trained on Nov 13 and tested on Nov 14 (`leak_mlp_noarticle_day`):

| Comparison (Nov 14) | AUC diff [95% CI] | nDCG@10 diff [95% CI] |
|---|---|---|
| − neural model trained on the same days (`sd_l1_nrms_catfresh`, 0.6924 / 0.4134) | **+0.0063** [+0.0058, +0.0068] | **+0.0153** [+0.0147, +0.0159] |
| − the same stacker with article inputs (`sd_l2_mlp_list`) | +0.0088 [+0.0083, +0.0093] | +0.0113 [+0.0108, +0.0118] |
| − M8, trained on Nov 9–13 (reference) | −0.0009 [−0.0014, −0.0003] | +0.0079 [+0.0073, +0.0085] |

AUC 0.6988, nDCG@10 0.4287. Against the same-days neural model it gains in every history group except empty histories, where it is level: AUC +0.0003 (CI −0.0041 to +0.0047), +0.0031, +0.0042 and +0.0076 (more than 10 clicks); nDCG@10 +0.0101 to +0.0171. So stacking can help, when it can only mix the models and not learn articles.

**Caveat:** this input set was chosen after looking at Nov 14 results. Its Nov 14 numbers are therefore a validation choice like any other, not an independent test.

## 6. The leaderboard (hidden test week, Nov 16–22)

On the leaderboard no test label is known, so no stacker can be trained on the test days: the leak of section 1 cannot happen there. The stacker can only be built as it would be used: level 1 as trained on Nov 9–13, level 2 trained on all of Nov 14, then applied to the test week (`news/stack_leaderboard.py`).

**Building it.** Each of the ten level-1 models scored the test week. Each was first checked on Nov 14: the same code had to reproduce its saved val scores.
- Eight models matched exactly or within 5e-7, and the logistic regression within 1e-6.
- The pointwise MLP had no saved weights. It was retrained with the same data, settings and seed, but GPU randomness gave a different model (val AUC 0.6531 instead of 0.6624). The stackers use the retrained MLP for both training and test, so they are consistent; the "leaky" stacker is therefore not an exact copy of the 0.7461 run.

| Submission | Validation AUC | Leaderboard AUC | Change |
|---|---|---|---|
| "Leaky" stacker, all 17 inputs (1071223) | 0.7461 (same-day folds) | **0.6905** | −0.0556 |
| Stacker without article inputs (1071224) | 0.6988 (trained on Nov 13) | **0.6970** | −0.0018 |
| M8, neural seed average (1071112) | 0.6996 | 0.6957 | −0.0039 |
| M8 + M6 blend (1071096) | 0.7005 | 0.6930 | −0.0075 |
| M6, LightGBM (1065503) | 0.6750 | 0.6679 | −0.0071 |

(`leaderboard_results.md`; the uploads were identified by the author, as all files are named `prediction.zip`. The leaderboard Score is taken to be AUC, as confirmed for 1065503.)

- **The leak is confirmed on hidden labels.** The other trained models lose less than 0.008 from validation to the leaderboard; the "leaky" stacker loses 0.0556 and ends below M8. (Popularity alone, M1, loses more, 0.6076 → 0.5139, for a different reason: most test articles have no click history.)
- **The day-split estimate was right.** Section 2 measured this stacker at 0.6899 on Nov 14 when trained on the day before; the leaderboard gives 0.6905. Training on an earlier day measured the model correctly; same-day folds overstated it by 0.056.
- **The stacker without article inputs is the best leaderboard score so far**, +0.0013 over M8 alone. This is a hint, not a result: the input set was chosen on Nov 14 (5.3), the leaderboard gives one number per upload with no confidence interval, and the stack needs ten level-1 models plus a stacker against M8's three neural models.
- The test week is a different setting from dev (`leaderboard_results.md`): 83% of test candidate slots were never shown before, so their `cum_ctr` is a fixed default. That may have cost the full stacker a little more than the leak alone, but its leaderboard score matches the Nov 13 → Nov 14 estimate almost exactly.

## 7. Conclusions

- **Stacking must be trained on an earlier day than it is tested on.** Folds split by user on the test day let the stacker learn that day's article popularity from other users. That gave +0.056 AUC on validation that vanished on the leaderboard.
- **Honest stacking helps only without raw article inputs.** Without them it beats the neural model trained on the same days (+0.0063 AUC, +0.0153 nDCG@10) and, on the leaderboard, M8 by 0.0013.
- **M8 remains the pre-registered candidate.** The no-article stack is a possible second candidate for the final test (dev, Nov 15), if its settings are frozen first. It would be built with level 1 on Nov 9–13 and level 2 on Nov 14, exactly as the leaderboard file.

## 8. Possible next steps (not run)

- Which z-scores carry the rest of the leak (5.2): repeat the same-day vs day-before comparison without `z_pop` and the other popularity-based models.
- Early stopping on a later day than training (for example level 2 trained on Nov 12, stopped on Nov 13).
- A gate rather than a stacker: the stack for users with more than 10 clicks, the neural model otherwise. The cut-off would have to be fixed in advance, because choosing it on Nov 14 would use test labels.
