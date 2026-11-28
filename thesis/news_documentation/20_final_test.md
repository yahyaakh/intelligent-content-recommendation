# 20. Final test on MIND dev (pre-registered)

**Date:** 2026-11-28 · **Test:** MIND dev, Nov 15, 376,471 impressions (all evaluable) · **Pre-registration:** `output/news/final_test/preregistration.md`, frozen in commit 86143fc · **Code:** `news/dev_scoring.py` (scores), `news/final_evaluate.py` (metrics and tests) · **Outputs:** `output/news/final_test/dev_scores/`, `output/news/final_test/results/`, `output/news/results/final/<M>/`

## 1. How it was run

- **Order:** the pre-registration was frozen first. Then the dev scores were written once, without reading a label (`dev_scoring.py dev`). Only then did `final_evaluate.py` read the dev labels, once.
- **Two failed scoring attempts before the successful one:** a full disk, then low memory (`output/news/final_test/dev_run_notes.txt`). Neither read a label. The three level-1 files written by the first attempt are identical to the final ones.
- **Models:** all trained on Nov 9–13, not refit (§1 of the pre-registration); M9's level 2 trained on Nov 14. The scoring code reproduced every saved Nov 14 run and every stored test-week score exactly before it was used (pre-registration §7).
- **Tests:** AUC, paired over impressions; two-sided Wilcoxon signed-rank test; Bonferroni over H1–H9, so α = 0.05 / 9 = 0.0056 and the decision interval is the 99.44% interval of the mean difference. Non-inferiority margin 0.005.
- **Impressions per history group:** 0: 11,270 · 1–3: 27,173 · 4–10: 85,048 · >10: 252,980.

## 2. Results by method

| # | Method | AUC | MRR | nDCG@5 | nDCG@10 | Val AUC / nDCG@10 (Nov 14) |
|---|---|---|---|---|---|---|
| M1 | Popularity (`cum_ctr`) | 0.6294 | 0.2870 | 0.3137 | 0.3730 | 0.6076 / 0.3309 |
| M2 | Content alone | 0.6350 | 0.3076 | 0.3352 | 0.3947 | 0.6319 / 0.3729 |
| M3 | Hybrid E | 0.6732 | 0.3192 | 0.3528 | 0.4135 | 0.6603 / 0.3827 |
| M4 | LightGBM, 15 features | 0.6821 | 0.3353 | 0.3723 | 0.4313 | 0.6655 / 0.3933 |
| M5 | Per-group switch | 0.6847 | 0.3335 | 0.3701 | 0.4293 | 0.6676 / 0.3917 |
| M6 | LightGBM, 5 MiniLM + monotone `cum_ctr` | 0.6803 | 0.3350 | 0.3714 | 0.4300 | 0.6750 / 0.3935 |
| M8 | Neural seed average | 0.6853 | 0.3382 | 0.3738 | 0.4359 | 0.6996 / 0.4208 |
| **M9** | **No-article stack** | **0.6970** | **0.3468** | **0.3847** | **0.4463** | 0.7007 / 0.4292 (day split) |

AUC by history group:

| # | 0 | 1–3 | 4–10 | >10 |
|---|---|---|---|---|
| M1 | **0.6233** | 0.6341 | 0.6359 | 0.6270 |
| M2 | 0.5005 | 0.5813 | 0.6213 | 0.6514 |
| M3 | **0.6233** | **0.6546** | 0.6728 | 0.6775 |
| M4 | 0.6038 | 0.6390 | 0.6686 | 0.6947 |
| M5 | **0.6233** | **0.6546** | 0.6728 | 0.6947 |
| M6 | 0.6144 | 0.6364 | 0.6665 | 0.6925 |
| M8 | 0.6044 | 0.6414 | 0.6653 | 0.7003 |
| M9 | 0.6201 | 0.6541 | **0.6795** | **0.7109** |

(M3 and M5 equal M1 for empty histories by design. All four metrics by group: `output/news/final_test/results/metrics_<metric>.csv`.)

## 3. Hypotheses

| # | Comparison | Group | AUC diff | 99.44% interval | Wilcoxon p | Outcome |
|---|---|---|---|---|---|---|
| H1 | M3 − M1 | all | +0.0438 | +0.0427 to +0.0448 | < 1e-300 | **confirmed** |
| H2 | M6 − M4 | all | −0.0018 | −0.0024 to −0.0012 | 3e-170 | **rejected:** M4 is better |
| H3 | M6 − M1, non-inferior | 0 | −0.0089 | −0.0138 to −0.0040 | — | **rejected:** lower bound below −0.005 |
| H4 | M4 − M1 (expected < 0) | 0 | −0.0196 | −0.0268 to −0.0123 | 7e-06 | **confirmed** (already seen on dev in development) |
| H5 | M6 − M5 | all | −0.0045 | −0.0052 to −0.0037 | 1e-48 | **rejected:** the switch is better |
| H6 | M2 − M1, both groups | 4–10 | −0.0146 | −0.0187 to −0.0105 | 3e-12 | **rejected** (fails in 4–10) |
| | | >10 | +0.0244 | +0.0223 to +0.0265 | < 1e-300 | passes |
| H7 | M8 − M6 | all | +0.0050 | +0.0039 to +0.0062 | 4e-54 | **confirmed** |
| H8 | M9 − M8 | all | +0.0117 | +0.0111 to +0.0124 | < 1e-300 | **confirmed** |
| H9 | M8 − M1, non-inferior | 0 | −0.0189 | −0.0258 to −0.0120 | — | **rejected:** lower bound below −0.005 |

(`output/news/final_test/results/hypotheses.csv`; "< 1e-300" is a p-value reported as 0 in double precision. For H3 and H9 the decision is the interval; the Wilcoxon p, 9e-07 and 9e-08, tests for any difference.)

## 4. What it means

- **The stack is the best model on the final test**, overall on every metric: AUC 0.6970, nDCG@10 0.4463. By group it has the best AUC for 4–10 and >10 clicks; for 1–3 clicks it is level with Hybrid E (0.6541 vs 0.6546). Its gain over the neural model (H8, +0.0117) is ten times the Nov 14 estimate (+0.0011, day split). Its dev score is close to its leaderboard score (0.7001).
- **The learned user encoder beats the best tree ranker** (H7, +0.0050), mostly through users with more than 10 clicks (0.7003 vs 0.6925).
- **Popularity remains the bar for new users.** No learned model reaches it for empty histories: M6 −0.0089 (H3), M8 −0.0189 (H9), M4 −0.0196 (H4). The best learned model there is the stack (0.6201 vs 0.6233). So the practical answer for new users is still a switch to popularity, as in M5.
- **Two Nov 14 findings do not carry over to Nov 15:**
  - H2: the reduced feature set of doc 13 (M6) is worse than the 15-feature ranker (M4) on dev. Doc 13's finding was specific to Nov 14.
  - H5: the group switch (M5) beats the single ranker M6, because M5 keeps popularity for new users and Hybrid E for short histories, where M6 is weaker.
- **Content needs a long history:** content alone beats popularity only for users with more than 10 clicks (H6), not from 4 clicks as on Nov 14.
- **Hybrid E is a large, robust gain over popularity** (H1, +0.0438).
- **Dev differs from Nov 14:** the simple and tree methods score higher on dev than on val (M1 +0.022, M4 +0.017), while M8 scores lower (−0.014). The ranking of methods also changes (M4 above M6). Why is not tested here.

## 5. Caveats

- One test day. The leaderboard (Nov 16–22) is a second check only for the overall score of a few models.
- M1 and M4 were scored on dev during development (doc 04), with the same AUC as now (0.6294 and 0.6821). H4 was therefore a confirmation, not a fresh test.
- M8 and M9 were chosen among many variants on Nov 14 (pre-registration §3). The final test is the unbiased estimate of the chosen models.
