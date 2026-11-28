# 17. Stacking, level 1: ten rankers

**Date:** 2026-11-26 · **Split:** val (Nov 14, 431,517 impressions) · **Code:** `news/stack_level1.py` · **Outputs:** `output/news/stack/level1/<model>/`, `output/news/stack/features/`

## 1. Idea

A multi-level stack, after Chris Deotte's winning Kaggle solutions (NVIDIA technical blog, 2025–2026):

- **Level 1:** many different models.
- **Level 2:** models trained on the level-1 predictions; they learn which level-1 model to trust when.
- **Level 3:** a simple weighted average of the level-2 models.

Docs 12–16 made that choice by hand (per-group switch, content weight per group, blends). A level-2 model can learn it.

**Where level 2 is trained.** Every level-1 model is fit on Nov 9–13 only, so its Nov 14 scores are honest out-of-sample predictions. Level 2 will be trained on Nov 14 with folds split by user. Every Nov 14 impression then gets a level-2 score from a model that never saw that user's labels. Therefore **nothing at level 1 is fit or tuned on val**.

## 2. The ten models

| # | Model | What it is | Trained on | Source |
|---|---|---|---|---|
| 1 | `pop` | `cum_ctr` (M1) | no training | doc 03 |
| 2 | `content` | cosine of candidate with mean MiniLM history vector (M2) | no training | doc 09 |
| 3 | `lgbm15` | LightGBM lambdarank, 5 MiniLM + 10 popularity (M4) | Nov 9–13 | doc 04 |
| 4 | `lgbm_mono` | LightGBM lambdarank, 5 MiniLM + monotone `cum_ctr` (M6) | Nov 9–13 | doc 13 |
| 5 | `nrms_catfresh` | neural user encoder, cat + fresh, mean of 3 seeds (M8) | Nov 9–13 | doc 16 |
| 6 | `nrms_base` | neural user encoder, content only (no popularity) | Nov 9–13 | doc 14 |
| 7 | `xgb_rank` | **new:** XGBoost `rank:ndcg`, GPU, 18 features | 20% sample of Nov 9–13 | this doc |
| 8 | `lgbm_binary` | **new:** LightGBM binary (pointwise), 18 features | 20% sample | this doc |
| 9 | `mlp` | **new:** MLP 256-128, pointwise log loss, GPU | 20% sample | this doc |
| 10 | `logreg` | **new:** logistic regression, same inputs as the MLP | 20% sample | this doc |

- **Existing models (1–6):** their val scores were collected again. The script asserts that each one reproduces its saved run for every impression, and all six do.
- **Hybrid E (doc 09) is left out.** Its α was chosen on val labels, and it is a fixed mix of `pop` and `content`, which level 2 can learn itself.
- **The 18 extended features:**
  - the 5 MiniLM features of doc 04;
  - the 10 popularity features of doc 03;
  - log age in hours and `older_than_log` (doc 07);
  - the candidate's category (categorical, 18 values).

  For the MLP and the logistic regression, counts are log(1 + x) and click rates log(x), then standardised. Nov 9 has no earlier day, so its click rates are missing; they are set to 0 and get a missing flag. The trees see the raw values.
- **Training data for 7–10:** the same random 20% of the Nov 9–13 impressions (seed 42): 360,246 impressions, 13.2 million rows. 10% of those impressions (36,024; 1.3 million rows) are held out for early stopping. Settings were fixed in advance:
  - **xgb_rank:** η 0.1, depth 6, subsample and column sample 0.8, early stopping on held-out nDCG@10; stopped at 896 trees.
  - **lgbm_binary:** learning rate 0.1, 63 leaves, early stopping on held-out AUC; 1,356 trees.
  - **mlp, logreg:** Adam 0.001, batch 16,384, at most 10 epochs, early stopping on held-out log loss. Both used all 10 epochs.

## 3. Results

### 3.1 Each model on val (AUC by history group; overall nDCG@10)

| Model | 0 | 1–3 | 4–10 | >10 | **all** | nDCG@10 |
|---|---|---|---|---|---|---|
| pop | **0.6049** | 0.6118 | 0.6127 | 0.6056 | 0.6076 | 0.3309 |
| content | 0.5055 | 0.5858 | 0.6223 | 0.6444 | 0.6319 | 0.3729 |
| lgbm15 | 0.5853 | 0.6248 | 0.6516 | 0.6771 | 0.6655 | 0.3933 |
| lgbm_mono | 0.6021 | 0.6390 | 0.6661 | 0.6842 | 0.6750 | 0.3935 |
| **nrms_catfresh** | **0.6072** | **0.6518** | **0.6812** | **0.7139** | **0.6996** | **0.4208** |
| nrms_base | 0.5526 | 0.5977 | 0.6373 | 0.6676 | 0.6531 | 0.3854 |
| xgb_rank | 0.5999 | 0.6389 | 0.6651 | 0.6955 | 0.6824 | 0.4131 |
| lgbm_binary | 0.5656 | 0.5996 | 0.6334 | 0.6753 | 0.6580 | 0.3892 |
| mlp | 0.5613 | 0.6046 | 0.6376 | 0.6801 | 0.6624 | 0.3916 |
| logreg | 0.5761 | 0.6235 | 0.6540 | 0.6778 | 0.6662 | 0.3980 |

Files: `level1/summary.csv`; the 4 new models are also runs `l1_<model>` in `results_log.md`.

### 3.2 How similar the models are

Pearson correlation of the scores, each standardised within its impression (`level1/correlation_within_impression.csv`):

| | pop | content | lgbm15 | lgbm_mono | nrms_catfresh | nrms_base | xgb_rank | lgbm_binary | mlp | logreg |
|---|---|---|---|---|---|---|---|---|---|---|
| pop | 1 | −0.04 | 0.51 | 0.56 | 0.34 | 0.06 | 0.41 | 0.41 | 0.43 | 0.55 |
| content | | 1 | 0.65 | 0.65 | 0.48 | 0.59 | 0.61 | 0.50 | 0.55 | 0.53 |
| lgbm15 | | | 1 | 0.93 | 0.64 | 0.48 | 0.87 | 0.72 | 0.81 | 0.78 |
| lgbm_mono | | | | 1 | 0.62 | 0.48 | 0.80 | 0.68 | 0.74 | 0.76 |
| nrms_catfresh | | | | | 1 | 0.75 | 0.69 | 0.54 | 0.66 | 0.62 |
| nrms_base | | | | | | 1 | 0.52 | 0.40 | 0.48 | 0.41 |
| xgb_rank | | | | | | | 1 | 0.76 | 0.81 | 0.73 |
| lgbm_binary | | | | | | | | 1 | 0.74 | 0.70 |
| mlp | | | | | | | | | 1 | 0.82 |
| logreg | | | | | | | | | | 1 |

## 4. What it means

- **The best new model is XGBoost:** 0.6824 AUC / 0.4131 nDCG@10. It beats both earlier LightGBM rankers (M4 0.6655, M6 0.6750), although it was trained on only 20% of the training impressions. The extra inputs (age, `older_than_log`, category) and more, deeper trees (896 vs 100) are the likely reason. This is untested: no variant isolates either one.
- **Ranking objectives beat pointwise ones on the same features:** XGBoost `rank:ndcg` 0.6824 vs LightGBM binary 0.6580, MLP 0.6624 and logistic regression 0.6662. Pointwise models learn which articles are clicked in general, while ranking models learn the order within an impression. The logistic regression is close to M4 (0.6662 vs 0.6655).
- **The neural model is still the best single model in every group.** It is also one of the least similar to the feature models (correlation 0.62–0.69 with the tree and tabular models). That is what level 2 needs: models that are good and different.
- **The diversity is uneven:**
  - `lgbm15` and `lgbm_mono` are near copies (0.93).
  - `pop` and `content` are unrelated (−0.04), and both differ from everything else.
  - `nrms_base` is close only to `nrms_catfresh` (0.75).
- **For new users** only `pop` and `nrms_catfresh` (0.6049, 0.6072) are strong. Every feature model is below popularity there.

## 5. Next: level 2

- **Inputs per candidate:** the 10 level-1 scores, each standardised and ranked within its impression; their per-impression mean and spread (Deotte's "consensus" and "confidence"); and the history length. Possibly also a few raw features (`cum_ctr`, age, category).
- **Models:** LightGBM lambdarank, and an MLP or logistic stacker. Plus a "boost over the neural model": LightGBM starting from the `nrms_catfresh` score (as `init_score`) and learning only corrections.
- **Folds:** 5 folds over the Nov 14 impressions, split by user. Out-of-fold scores are compared, paired, with `nrms_catfresh` (0.6996 / 0.4208).
- **Level 3:** hill climbing over the level-2 out-of-fold scores.
- **For the final test:** the level-1 models also need dev scores. The 6 existing ones have dev scoring code or need it (the neural model: M8 OPEN item). The 4 new ones need only the dev features.
