# MIND leaderboard results (hidden test set)

This file holds every submission to the official MIND leaderboard, one row per upload, newest last. Scores are copied by hand from the Codabench result page exactly as shown. Validation numbers are copied from `results_log.md`.

- **Leaderboard:** Codabench competition 13967, "MIND News Recommendation Competition", phase **Official Test**.
  - Limits: 10 submissions per day, 999 in total. The phase never ends.
- **Test set:** MIND-large test, Nov 16–22, 2,370,727 impressions, labels hidden (`output/news/final_test/test_split_facts.json`).
- **Plan:** pre-registration §6 (`output/news/final_test/preregistration.md`). Each model is submitted once, and every score is reported, whatever it is.
- **Files:** `output/news/submissions/<name>/prediction.zip`, written and format-checked by `mind_eval.write_submission()`. The rankers are built by `news/leaderboard_submit.py`.

## Submissions

| # | Date (local) | Codabench ID | Model | Training data | Val AUC | Score (leaderboard) | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-23 20:13 | 1065488 | M1 popularity (`cum_ctr`) | none (no training) | 0.6076 | 0.5139 | 0.5139 | | | |
| 2 | 2026-11-23 20:52 | 1065503 | M6 LightGBM, 5 MiniLM + monotone `cum_ctr` | Nov 9–13 (not refit) | 0.6750 | 0.6679 | 0.6679 | 0.3306 | 0.3589 | 0.4147 |
| 3 | 2026-11-27 08:33 | 1071096 | M8 + M6 blend: 0.5 × M8 + 0.5 × M6, both standardised within impressions | Nov 9–13 (not refit) | 0.7005 | 0.6930 | 0.6930 | | | |
| 4 | 2026-11-27 08:48 | 1071112 | M8 neural seed average (cat + fresh, seeds 42, 1, 2) | Nov 9–13 (not refit) | 0.6996 | 0.6957 | 0.6957 | | | |
| 5 | 2026-11-27 10:21 | 1071223 | Doc 18 listwise MLP stacker, all 17 inputs (the "leaky" l2_mlp_list design) | level 1 Nov 9–13; level 2 all of Nov 14 | 0.7461 (same-day folds, leaky) | 0.6905 | 0.6905 | | | |
| 6 | 2026-11-27 10:21 | 1071224 | The same stacker without `cum_ctr`, age and category | level 1 Nov 9–13; level 2 all of Nov 14 | 0.6988 (trained Nov 13) | 0.6970 | 0.6970 | | | |
| 7 | 2026-11-27 12:38 | 1071351 | Doc 19 linear stacker (no article inputs; one weight per level-1 model and history group) | level 1 Nov 9–13; level 2 all of Nov 14 | 0.7002 (trained Nov 13) | 0.6971 | 0.6971 | | | |
| 8 | 2026-11-27 12:39 | 1071352 | Doc 19 level 3: equal mean of the 5 no-article stackers | level 1 Nov 9–13; level 2 all of Nov 14 | 0.7007 (trained Nov 13) | **0.7002** | 0.7002 | | | |
| 9 | 2026-11-28 14:30 | 1072725 | **M9, frozen** (pre-registration §7): the same level 3 with the five stackers retrained and saved | level 1 Nov 9–13; level 2 all of Nov 14 | 0.7007 (trained Nov 13) | 0.7001 | 0.7001 | 0.3505 | 0.3840 | 0.4408 |

- **Where the full metrics come from:** the official scoring output of each submission ("Output from scoring step" in the submission's details), stored as `output/news/submissions/<name>/scoring_result_<ID>.zip` and `scores_<ID>.json`.
- **The Score column is AUC:** for submission 1065503 the Score equals `scores.json` AUC 0.6679353515, and for 1072725 AUC 0.7000820928.
- **Still missing:** the scoring output of M1 (1065488), the blend (1071096), M8 (1071112) and the stackers (1071223, 1071224, 1071351, 1071352). Their MRR and nDCG columns stay empty until it is downloaded. For 3 to 8 the Score column is assumed to be AUC, as for submission 2; this is unconfirmed until their scoring output is downloaded.

## Notes per submission

1. **M1:** uploaded before pre-registration §6 was committed. M1 has no trained parameters and no open settings, so the order makes no difference. It is near random for the reason below.
2. **M6:** the model as trained on Nov 9–13, **not refit**. The refit proposal in the pre-registration was still open, and the author chose to see the result now.
   - Built by `news/leaderboard_submit.py m6` (log: `output/news/submissions/m6_build_log.txt`).
   - Test MiniLM features: `output/news/features/minilm5_test.npy`.
   - The score is close to the validation AUC (0.675) although the test set gives almost no click history, so the content features carry the model.

3. **M8 + M6 blend:** the doc 16 §6b blend, weight 0.5 fixed in advance; both parts as trained on Nov 9–13, not refit.
   - Built by `news/leaderboard_submit.py blend`. The M6 part reproduces the ranks of submission 2 for all 2,370,727 test impressions.
   - Uploaded before M8 (the author's report; both files are named `prediction.zip`).
4. **M8:** the three saved seed models (epoch 3), trained on Nov 9–13, not refit; mean of the within-impression standardised seed scores.
   - Built by `news/leaderboard_submit.py m8`. First checked with `m8check`: scored on val with the same code, each checkpoint reproduces its saved val scores exactly (`output/news/submissions/test_scores/m8_val_check.json`).
   - **M8 alone beats the blend on test (0.6957 vs 0.6930)**, while on val the blend was 0.0009 higher. Adding M6 does not help on the leaderboard.
   - Both are well above M6 (0.6679): +0.0278 for M8.

5. **"Leaky" stacker (doc 18 §1):** built by `news/stack_leaderboard.py level2 full`; uploaded as 1071223 (the author's report). Level 1 = the ten doc 17 models trained on Nov 9–13; each was checked on val against its saved scores, except `mlp`, which had no saved weights and was retrained with the same data, settings and seed but came out different (val AUC 0.6531 vs 0.6624; `output/news/stack_lb/nn_refit/`). Level 2 = the l2_mlp_list stacker trained on all of Nov 14.
   - **The leak is confirmed on hidden labels:** 0.7461 on val (trained on other users of the test day) vs **0.6905** on the leaderboard (−0.0556), below M8 (0.6957). M8 lost only 0.0039 from val to test. The honest day-split estimate of this stacker on Nov 14 was 0.6899 (doc 18 §3.2).
6. **No-article stacker:** built by `news/stack_leaderboard.py level2 noarticle`; 1071224. The best leaderboard score so far: **0.6970**, +0.0013 over M8 alone.
   - Caveats: the input set was chosen after looking at Nov 14 results (`news/leak_check.py`); the leaderboard gives one number per upload, so no confidence interval; the gain is small next to the cost (10 level-1 models + a stacker).

7. **Linear stacker (doc 19):** built by `news/stack_noarticle_lb.py linear` and `level3`; 1071351 (identified by the author: the level-3 file scored 0.7002). Level 2 trained on all of Nov 14, stopped at epoch 10. **0.6971**, level with the MLP stacker (0.6970), although it was the best single stacker on Nov 14 (0.7002).
8. **Level 3 of the five no-article stackers (doc 19):** 1071352. The best leaderboard score so far: **0.7002**, +0.0045 over M8 (0.6957) and +0.0032 over the best single stacker (0.6971).
   - Members: `mlp_list` (scores of submission 6), `linear` (7), `xgb_rank` (1,594 rounds), `xgb_over_nn` (1,025), `lgbm_rank` (518); each trained on all of Nov 14, level 1 as for submission 5.
   - Its Nov 14 score (0.7007) comes from the day-split version (level 1 Nov 9–12, level 2 Nov 13), so the two numbers are not the same model.
9. **M9, frozen (pre-registration §7):** built by `news/stack_freeze_submit.py` from the five stackers retrained and saved by `news/stack_freeze.py`; the hash of each saved model was checked before the file was built. The one leaderboard upload of the frozen models, decided before it was made (2026-11-28).
   - **0.7001**, the same as 1071352 (0.7002) to within 0.0001, and +0.0044 over M8 (0.6957). Of the five stackers only the MLP differed from submission 8 (Pearson 0.9932 on the test scores; level 3 Pearson 0.9997), and the score shows this did not matter.
   - Full metrics from the scoring output (`output/news/submissions/stack_na_l3_frozen/scores_1072725.json`): MRR 0.3505, nDCG@5 0.3840, nDCG@10 0.4408. The only stack upload with all four metrics; M6 (submission 2) gives nDCG@10 0.4147.

## Why the leaderboard is a different setting from dev

Test labels are hidden, so no clicks are known after Nov 15.
- **83.3% of test candidate slots have no earlier showing at all.** These are articles first seen in the test week. Their `cum_ctr` is the prior, a single constant, so their order inside an impression comes from the random tie-break.
- **On dev, only 5.4% of slots** are in that state.
- The numbers are in `output/news/final_test/popularity_coverage_dev_test.json`, computed from the features alone, without labels.

The leaderboard therefore measures recommendation **without click feedback** during the test week:
- click-rate popularity has almost nothing to work with;
- content and showing counts (known up to the impression time) still work.

Its scores are not comparable with the dev or validation results, and they do not test the hypotheses of the pre-registration. This check needs no labels and should have been run before the first upload.

Only 1.2% of test impressions have an empty history (dev: 3.0%), so the leaderboard mostly measures users with a long history.
