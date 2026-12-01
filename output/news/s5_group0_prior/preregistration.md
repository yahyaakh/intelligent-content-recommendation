# Pre-registration: the nearest-vector prior for readers with no history (news doc 23, S5)

**Status: FROZEN (2026-12-01).** The OPEN items were settled by the author on 2026-12-01 (marked **Decided**). **The freeze:** the status changes to FROZEN and this file is committed. After the freeze, nothing in this file changes. Dev is scored once and evaluated once, in that order.

Validation evidence: `thesis/news_documentation/23_plan_semantic_ids_news.md` §3C, §10–11; outputs `output/news/analysis/sid/S4_metrics.csv`, `S4_slot_auc_group0.csv`, `S4.log`. Protocol: `thesis/news_documentation/06_protocol.md`. Earlier final test: `output/news/final_test/preregistration.md` (frozen 2026-11-28) and doc 20.

---

## 1. Question

For readers with no history, does a new article's popularity prior taken from the articles most like it beat plain popularity?

- **The prior P** is the click rate of the 20 nearest earlier articles by MiniLM vector, adjusted for article age.
- **Popularity (M1, `cum_ctr`)** pulls every article towards one overall rate.
- **On Nov 14:** P had AUC 0.6133 for empty histories against 0.6049 for M1 (+0.0085, 95% CI +0.0057 to +0.0113, p = 2e-15). It was the best of 10 scores tried (doc 23 §11).
- **Why it matters:** no learned model reaches popularity for new readers. On dev, M1 0.6233 and M9 0.6201 for group 0 (doc 20).
- **P is not a semantic ID.** It is the raw-vector reference of doc 23. The semantic-ID versions of the same prior were not kept on val (doc 23 §11).

## 2. Data

| Role | Data | Impressions |
|---|---|---|
| Choice of P (done) | Nov 14 (`val`), empty histories | 11,393 |
| **Test** | MIND dev, Nov 15, impressions with an empty history (history group 0) | 11,270 (doc 20 §1) |

- **Labelled days used by P on dev:** Nov 9–14 (the train split, all of it). These are all labelled days before Nov 15, as for `cum_ctr` on dev (doc 03). On val, P used Nov 9–13, all labelled days before Nov 14.
- **O1, the test set. Decided: (a).**
  - **(a) all 11,270 dev impressions with an empty history;**
  - (b) the 2,500 group-0 impressions of the fixed `dev_llm` sample.
  - The frozen final-test pre-registration (§3, row M10+) said methods without a validation run would be "scored once on the fixed `dev_llm` sample". That sample exists to cap LLM cost. P costs nothing to score, and (a) has 4.5 times the impressions. The val CI half-width at 11,393 impressions was 0.0028, so (b) would have a half-width of about 0.006, close to the effect itself.
- **Earlier use of dev:**
  - The group-0 dev labels were read once, by the final test (doc 20). That gave M1 0.6233 and M9 0.6201 for group 0. Both numbers are known before this test.
  - P has never been scored on dev.
  - P was chosen on Nov 14 only. Nothing in its design was taken from dev.
  - Known difference: on dev, popularity scores higher than on val (M1 0.6294 vs 0.6076 overall; doc 20 §4). This may make the bar harder.

## 3. The method, fixed

**P** (`news/sid_group_prior.py`, score `all_nearest_20_vectors`), with every setting as run on val:

**Score:** `(cum_clicks + 10 · p_cum · lift) / (cum_shows + 10)`.
- `cum_clicks`, `cum_shows` and `p_cum` are those of `cum_ctr` on the same split (feature files `output/news/features/<name>_dev.npy`).
- `p_cum` is the prior of `cum_ctr` on dev, recovered from the feature files as on val.

**Lift of a candidate:** the similarity-weighted mean of the age-adjusted lift of its 20 nearest reference articles.
- **Vectors:** MiniLM, title + abstract + entities (`output/minilm_title_abstract_entities_all`), unit length.
- **Similarity:** inner product, negative values set to 0.
- **Reference articles:** shown at least 50 times on the labelled days. The candidate itself is excluded when it is one of them, leaving exactly 20 neighbours.
- **Neighbour lift:** `(clicks + 10 p) / (expected clicks + 10 p)`.
  - p is the overall click rate of the labelled days.
  - Expected clicks are the sum, over the neighbour's showings, of the overall click rate of the showing's age bucket on the labelled days.
  - The age buckets are 0–1 h, 1–6 h, 6–24 h, 1–2 d, > 2 d and older than the log (`age_hours`, `older_than_log`).
- **Candidates without a vector:** lift 1, so the score is `cum_ctr`.

**No setting is tuned on dev, and no other score of doc 23 §11 is scored on dev.** That includes category, subcategory and the Nov 13-only versions. Every score that is not run adds no test.

## 4. Hypotheses and tests

**Test:**
- Paired over impressions: the AUC per impression of each score, on the impressions of §2.
- Two-sided Wilcoxon signed-rank test, plus the interval of the mean difference.
- **Bonferroni over H1–H2:** α = 0.025, so 97.5% intervals.

| # | Comparison | Expected | Confirmed if | Val evidence |
|---|---|---|---|---|
| H1 | P − M1 (`cum_ctr`) | P > M1 | p < 0.025 and the lower bound of the 97.5% interval > 0 | +0.0085 (95% CI +0.0057 to +0.0113) |
| H2 | P − M9 (the frozen stack, its dev scores from the final test) | P > M9 | p < 0.025 and the lower bound > 0 | +0.0130 (P 0.6133 vs M9 0.6003; M9 on val is the day-split stack) |

**O2. Decided:** H2 is kept. It answers whether P should replace M9's score for new readers, which is the practical use. Without H2, the test is at α = 0.05 for H1 alone.

**The size bar:** the val rule needed +0.005. A confirmed H1 whose mean difference is below +0.005 is reported as "real but smaller than on val", not as a failure. The size is reported either way.

**Reported without a test:**
- MRR, nDCG@5 and nDCG@10 of P, M1 and M9 on group 0;
- the slot AUC of clicked articles by article band (doc 23 §3C bands);
- the overall dev metrics of M9 with its group-0 scores replaced by P, beside M9 and beside M9 with its group-0 scores replaced by M1. Group 0 is 3.0% of dev, so the overall change is at most a few ten-thousandths.

## 5. What would change the conclusions

| # | Confirmed | Rejected or not significant |
|---|---|---|
| H1 | Content similarity gives new readers a better start than popularity alone: the thesis can recommend P for empty histories. | The val gain was selection on Nov 14 (best of 10 scores); popularity stays the bar for new readers. |
| H2 | P should replace the stack's score for new readers, as a switch. | The stack and P are level for new readers; no switch is recommended over M9. |

All results are reported, whichever way they go.

## 6. Leaderboard

**No upload.** The frozen final-test pre-registration ended the uploads (its §6: "No other uploads follow"). In any case, the leaderboard cannot test this:
- it returns only means over all impressions;
- only 1.2% of test impressions have an empty history;
- 83.3% of test candidate slots have no earlier showing, so `cum_ctr`, and with it P's article term, is mostly the prior there.

## 7. Code and order

1. **`news/s5_group0_prior.py check`:**
   - Recomputes P on val with the same function that scores dev; only the labelled days, the target impressions and the feature files change.
   - S4 stored metrics, not the score array, so the check compares the four stored numbers of `all_nearest_20_vectors` in `S4_metrics.csv`: the group-0 AUC, the all-impression AUC, the difference against `cum_ctr` and its Wilcoxon p. They must agree to 1e-12.
   - Writes `check.json`, `check.log` and `val_P.npy`. It uses no dev data.
   - **Done 2026-12-01: passed.** Group-0 AUC 0.6133460111937609 and all-impression AUC 0.6148341733163448, both identical to S4. The difference against `cum_ctr` differs by 3.3e-17; the p-value is identical. All Nov 14 candidates have a vector.
   - Also checked: `score` and `evaluate` refuse to run while this file is a draft.
2. **The freeze** (author): status FROZEN, commit.
3. **`news/s5_group0_prior.py score`:**
   - Refuses to start unless this file's status is FROZEN, the file is committed without later changes, and the val check has passed.
   - Writes `dev_P.npy` (one score per dev slot) into `output/news/s5_group0_prior/`.
   - The dev labels are dropped right after the file is read and never used. The SHA-256 of this file goes into `score_info.json`.
4. **`news/s5_group0_prior.py evaluate`:**
   - Reads the dev labels once. It refuses to run if `hypotheses.csv` already exists.
   - M1 and M9 are the final-test dev scores (`output/news/final_test/dev_scores/M1.npy`, `M9.npy`), not recomputed.
   - Writes `hypotheses.csv`, `metrics_group0.csv`, `slot_auc_by_band.csv` and `overall_switch.csv`, and a log.
   - The results go to doc 23 §12 and `results_log.md` (split `final`).

**O3. Decided:** the code is written and checked on val before the freeze (step 1, done), so the frozen file names a checked script.
