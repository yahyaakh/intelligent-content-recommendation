# 19. Stacking without article inputs: five level-2 models and level 3

**Date:** 2026-11-27 · **Test day:** Nov 14 (val split, 431,517 impressions) · **Code:** `news/stack_noarticle.py` (MLP stacker: `news/leak_check.py`) · **Outputs:** `output/news/stack_day/level2_noarticle/<model>/`, `.../level3/`

## 1. Why

Doc 18 showed two things about level 2:

- It must be trained on an earlier day than it is tested on (§5, §6 of doc 18).
- Trained that way, the MLP stacker generalised better **without** the raw article inputs `cum_ctr`, age and category: 0.6988 / 0.4287 on Nov 14, against 0.6899 / 0.4174 with them (doc 18 §5.3). With them, the stackers learned which articles did well on their training day.

The first stack had only three level-2 models, two of them XGBoost. This doc runs a fixed list of five different stackers on the no-article inputs, and their equal level-3 mean.

**What was fixed before any run:** the five models, all their settings, the inputs, the training and early-stopping rows, and the equal-weight level 3. Nothing was tuned on Nov 14. The choice to drop the article inputs itself, however, was made after seeing Nov 14 results (doc 18 §5.3). Nov 14 is therefore not a fully independent test of this stack.

## 2. Set-up

Exactly the day split of doc 18 §2:

| Level | Trained on | Tested on |
|---|---|---|
| 1: the ten models of doc 17 | Nov 9–12 | — (they score Nov 13 and Nov 14) |
| 2: five stackers | Nov 13; early stopping on all impressions of a fixed 10% of its users | Nov 14 |
| 3: equal mean of the five level-2 scores, each standardised within its impression | no training | Nov 14 |

**Inputs (14 per candidate):** the 10 level-1 scores, each standardised within its impression; their per-impression mean and sd; log(1 + history length); log impression size.

**The five stackers:**

| Stacker | What it is | Stopped at |
|---|---|---|
| `mlp_list` | MLP 128-64, listwise loss (each click against 8 non-clicked candidates of its impression), Adam 0.001, at most 20 epochs. The run of doc 18 §5.3 (`leak_mlp_noarticle_day`), reused | epoch 20 of 20 (still improving) |
| `xgb_rank` | XGBoost `rank:ndcg` on the GPU, η 0.05, depth 6, row and column sampling 0.8; at most 3,000 rounds, early stopping after 50 rounds on nDCG@10 | 1,316 rounds |
| `xgb_over_nn` | the same, starting from the neural score (`base_margin` = standardised `nrms_catfresh`), so the trees learn only corrections | 1,310 rounds |
| `linear` | listwise linear stacker: one weight per level-1 z-score **and per history group** (0 / 1–3 / 4–10 / >10), plus the z sd; trained as `mlp_list`. Inputs that are the same for every candidate of an impression cannot change a ranking in a linear model and are left out | epoch 7 |
| `lgbm_rank` | LightGBM `lambdarank` (CPU), learning rate 0.1, 63 leaves, at least 100 rows per leaf, row and column sampling 0.8; at most 1,000 rounds, early stopping after 50 rounds on nDCG@10 | 385 rounds |

Training times: linear 1.3 min, LightGBM 3.4 min, each XGBoost about 22 min (RTX 4050).

## 3. Results on Nov 14

### 3.1 Each stacker and level 3

AUC by history group, overall AUC and nDCG@10:

| Run | 0 | 1–3 | 4–10 | >10 | **AUC** | **nDCG@10** |
|---|---|---|---|---|---|---|
| **level 3: mean of the five** (`sd_na_l3_mean`) | 0.6003 | 0.6486 | **0.6812** | **0.7161** | **0.7007** | **0.4292** |
| `linear` | **0.6042** | **0.6497** | 0.6802 | 0.7155 | 0.7002 | 0.4258 |
| `mlp_list` | 0.5993 | 0.6483 | 0.6798 | 0.7137 | 0.6988 | 0.4287 |
| `xgb_rank` | 0.5901 | 0.6417 | 0.6779 | 0.7133 | 0.6974 | 0.4263 |
| `xgb_over_nn` | 0.5886 | 0.6408 | 0.6779 | 0.7133 | 0.6972 | 0.4264 |
| `lgbm_rank` | 0.5929 | 0.6424 | 0.6776 | 0.7125 | 0.6969 | 0.4254 |
| *with article inputs, doc 18: level 3* | *0.5878* | *0.6326* | *0.6704* | *0.7073* | *0.6909* | *0.4178* |
| *neural model trained on Nov 9–12 (fair baseline)* | *0.5990* | *0.6452* | *0.6755* | *0.7062* | *0.6924* | *0.4134* |
| *M8, trained on Nov 9–13 (reference)* | *0.6072* | *0.6518* | *0.6812* | *0.7139* | *0.6996* | *0.4208* |
| *popularity (`cum_ctr`)* | *0.6049* | *0.6118* | *0.6127* | *0.6056* | *0.6076* | *0.3309* |

Run names `sd_na_l2_<model>`, `sd_na_l3_mean` (the MLP: `leak_mlp_noarticle_day`).

### 3.2 Paired differences, all impressions

Wilcoxon p and 95% CI from `level2_noarticle/<model>/compare_vs_*.csv` and `level3/compare_vs_*.csv`:

| | vs neural model, Nov 9–12: AUC | nDCG@10 | vs M8: AUC | nDCG@10 |
|---|---|---|---|---|
| **level 3** | **+0.0083** [+0.0079, +0.0088] | **+0.0159** [+0.0153, +0.0164] | **+0.0011** [+0.0006, +0.0016], p 4e-21 | **+0.0085** [+0.0079, +0.0090] |
| `linear` | +0.0078 [+0.0075, +0.0082] | +0.0124 [+0.0119, +0.0129] | +0.0006 [+0.0002, +0.0011], p 0.07 | +0.0050 [+0.0045, +0.0055] |
| `mlp_list` | +0.0063 [+0.0058, +0.0068] | +0.0153 [+0.0147, +0.0159] | −0.0009 [−0.0014, −0.0003] | +0.0079 [+0.0073, +0.0085] |
| `xgb_rank` | +0.0050 [+0.0045, +0.0055] | +0.0129 [+0.0124, +0.0135] | −0.0023 [−0.0028, −0.0017] | +0.0055 [+0.0050, +0.0061] |
| `xgb_over_nn` | +0.0048 [+0.0043, +0.0053] | +0.0130 [+0.0125, +0.0136] | −0.0024 [−0.0030, −0.0019] | +0.0056 [+0.0050, +0.0062] |
| `lgbm_rank` | +0.0045 [+0.0040, +0.0050] | +0.0120 [+0.0114, +0.0125] | −0.0028 [−0.0033, −0.0022] | +0.0046 [+0.0040, +0.0051] |

**Level 3 vs M8 by history group:**

| Group | AUC diff [95% CI] | nDCG@10 diff [95% CI] |
|---|---|---|
| 0 | −0.0069 [−0.0112, −0.0025] | +0.0047 [+0.0008, +0.0087] |
| 1–3 | −0.0032 [−0.0056, −0.0008] | +0.0032 [+0.0010, +0.0053] |
| 4–10 | −0.0000 [−0.0012, +0.0012] | +0.0049 [+0.0037, +0.0061] |
| >10 | +0.0022 [+0.0017, +0.0028] | +0.0103 [+0.0096, +0.0109] |

**Level 3 vs its members:** +0.0005 AUC / +0.0035 nDCG@10 over `linear` (CIs +0.0001 to +0.0009 and +0.0031 to +0.0038), +0.0020 / +0.0005 over `mlp_list`, and +0.0034 to +0.0039 AUC over the three tree stackers.

### 3.3 How similar the stackers are

Pearson correlation of the Nov 14 scores, each standardised within its impression (`level3/correlation_d14.csv`):

| | mlp_list | xgb_rank | xgb_over_nn | linear | lgbm_rank |
|---|---|---|---|---|---|
| mlp_list | 1 | 0.965 | 0.963 | 0.949 | 0.958 |
| xgb_rank | | 1 | 0.992 | 0.946 | 0.985 |
| xgb_over_nn | | | 1 | 0.942 | 0.981 |
| linear | | | | 1 | 0.939 |
| lgbm_rank | | | | | 1 |

### 3.4 What the linear stacker learned

Weight of each input per history group, on the scale of the inputs (z-scores; `level2_noarticle/linear/info.json`):

| Input | 0 | 1–3 | 4–10 | >10 |
|---|---|---|---|---|
| `z_nrms_catfresh` (neural, cat + fresh) | 0.172 | 0.231 | 0.301 | **0.484** |
| `z_xgb_rank` | 0.100 | 0.180 | 0.233 | 0.239 |
| `z_nrms_base` (neural, text only) | 0.047 | 0.157 | 0.164 | 0.066 |
| `z_mlp` | 0.087 | 0.140 | 0.130 | 0.132 |
| `z_lgbm15` | 0.132 | 0.139 | 0.068 | 0.073 |
| `z_pop` | 0.090 | 0.071 | 0.061 | −0.005 |
| `z_content` | 0.093 | 0.016 | 0.010 | −0.059 |
| `z_lgbm_binary` | 0.022 | 0.034 | 0.061 | 0.037 |
| `z_lgbm_mono` | −0.056 | −0.058 | −0.002 | 0.046 |
| `z_logreg` | −0.043 | −0.161 | −0.134 | −0.046 |
| `z_sd` (disagreement of the 10 models) | −0.204 | −0.034 | −0.025 | 0.178 |

The inputs are strongly correlated, so single weights must be read with care. A negative weight on a near-duplicate (logistic regression, M6) is a correction to the models it resembles, not a sign that the model is bad.

## 4. What it means

- **Every stacker beats the neural model trained on the same days, on both metrics.** With the raw article inputs (doc 18), the three stackers lost AUC to it. Without them, the gains are +0.0045 to +0.0078 AUC and +0.012 to +0.015 nDCG@10. The model type matters much less than the inputs.
- **Level 3 is the best result on Nov 14 so far:** AUC 0.7007 / nDCG@10 0.4292. That is above M8 (+0.0011 AUC, +0.0085 nDCG@10), although its level-1 models were trained on one day less. The AUC gain comes from users with more than 10 clicks. For users with 0–3 clicks, level 3 is still below M8 on AUC, but above it on nDCG@10.
- **The simplest stacker does best on AUC.** The linear stacker (44 weights) reaches 0.7002, and it is the only one level with popularity for empty histories (0.6042 vs 0.6049). Level 2 learns from a single day, so a stacker that cannot overfit is an advantage. It is also the most different from the others (correlation 0.94–0.95), which is why it helps the average.
- **The tree stackers are now close to the MLP** (0.6969–0.6974 vs 0.6988). They remain the weakest for empty histories (0.589–0.593), and "boost over NN" adds nothing over plain XGBoost (0.6972 vs 0.6974; correlation 0.992).
- **The linear weights read sensibly:**
  - Trust in the neural model rises with history length, from 0.17 to 0.48.
  - Popularity and content matter only for users with short histories.
  - When the ten models disagree about an article, it is pushed down for new users and up for heavy users.
- **Level 3 adds little over its best member** (+0.0005 AUC over `linear`). The five stackers are highly correlated (0.94–0.99), so most of the gain comes from level 2 itself.

## 5. Caveats

- **Nov 14 is not independent of this stack.** The no-article input set was chosen on Nov 14 (doc 18 §5.3). The five models and their settings were fixed before running, but the gains above are validation results.
- **One level-2 training day.** Level 2 learns from Nov 13 only.
- **Shorter-trained level 1.** The level-1 models had one day less of training than they would in use. For the final test, level 1 would be trained on Nov 9–13 and level 2 on Nov 14; that version cannot be measured on Nov 14.
- **The MLP stacker** was still improving at its last epoch (20 of 20).

## 6. The leaderboard (hidden test week, Nov 16–22)

Built as it would be used (`news/stack_noarticle_lb.py`):
- **Level 1:** the ten doc 17 models as trained on Nov 9–13, with the test scores of doc 18 §6.
- **Level 2:** the five stackers with the settings of §2, trained on all of Nov 14 (early stopping on the same 10% of users as doc 18 §6). The MLP stacker is the doc 18 §6 upload.
- **Level 3:** the equal mean of the five test scores, each standardised within its impression.

| Submission | Nov 14 (day split) | Leaderboard AUC |
|---|---|---|
| **Level 3, mean of the five (1071352)** | 0.7007 | **0.7002** |
| Level 3, frozen M9: the five stackers retrained and saved (1072725, §7) | 0.7007 | 0.7001 |
| Linear stacker (1071351) | 0.7002 | 0.6971 |
| MLP stacker (1071224, doc 18 §6) | 0.6988 | 0.6970 |
| M8, neural seed average (1071112) | 0.6996 | 0.6957 |
| M8 + M6 blend (1071096) | 0.7005 | 0.6930 |

(`leaderboard_results.md`; the uploads were identified by the author.)

- **The level-3 stack holds up on hidden labels.** It is the first leaderboard score above 0.70: +0.0045 over M8 and +0.0032 over the best single stacker. This check does not depend on the Nov 14 choices of §5.
- **Averaging matters more on the leaderboard than on Nov 14.** On Nov 14, level 3 added +0.0005 AUC over the linear stacker; on the leaderboard it adds +0.0031. The best single stacker on Nov 14 (linear) is only level with the MLP stacker there.
- **The leaderboard gives one number per upload**, with no confidence interval and no per-group results. The gains are consistent in direction with Nov 14, but their size cannot be tested.
- **The test week is a different setting from dev:** 83% of test candidate slots were never shown before (`leaderboard_results.md`). The pre-registered test remains dev (Nov 15).

## 7. Next

- **Pre-registration: done (2026-11-27).** The stack is candidate M9 in `output/news/final_test/preregistration.md` (§3, §7): inputs, five stackers, settings, equal level 3, level 1 on Nov 9–13, level 2 on all of Nov 14.
  - The leaderboard stackers had not kept their weights, so all five were retrained with the same code and seed and saved (`news/stack_freeze.py`, `output/news/stack_lb/frozen/`, SHA-256 in `manifest.json`).
  - The tree and linear stackers came out identical to the uploaded ones. The MLP stacker differs slightly (GPU training; Pearson 0.9932 with the uploaded scores), so the frozen level 3 is a near-copy of 1071352 (Pearson 0.9997).
  - The frozen M9 was uploaded once (1072725): AUC 0.7001 (1071352: 0.7002), MRR 0.3505, nDCG@5 0.3840, nDCG@10 0.4408.
- **Dev scoring code: done (2026-11-28).** `news/dev_scoring.py` reproduces every stored test-week score exactly on the first 20,000 test impressions; its dev mode runs only once the pre-registration is frozen (pre-registration §7).
