# 21. Fine-tuning MiniLM inside the neural model

**Date:** 2026-11-28 · **Status:** run `ft2` done (val AUC 0.7045, nDCG@10 0.4256) · **Code:** `news/nrms_finetune.py` · **Outputs:** `output/news/nrms_ft/`

**Protocol status.** This is development work after the final test (doc 20). Only Nov 14 is used. Dev has been used for the pre-registered test and is not touched here. A model from this doc reaches dev only through a new pre-registration, and is reported as a separate, later test.

## 1. Why

- The neural model (M8) reads each article as a **frozen** MiniLM vector. Only the user encoder, a projection, category vectors and popularity weights are learned.
- In the stack, the neural model carries the most weight (linear stacker weight 0.48 for heavy users, doc 19). An article encoder that learns from clicks should therefore help both M8 and the stack.
- This is step 3 of the neural plan in doc 14.

## 2. Set-up

| Part | Choice |
|---|---|
| Text | exactly the text of the frozen vectors (title + abstract + entity labels; `embed_missing_news.article_text`), pre-tokenised once, cut at 128 word pieces |
| Encoder | `all-MiniLM-L6-v2` as sentence-transformers uses it (mean pooling, L2 normalisation), bf16 on the GPU; embeddings and layers 1–4 frozen, layers 5–6 trained |
| Rest of the model | unchanged: `nrms_user.UserEncoder`, variant `pop_pos_neg8_cscale_cat_fresh` (M8's variant) |
| Start | warm start from M8's seed-42 model (epoch 3) |
| Training | one epoch over the Nov 9–13 clicks, batch 64, 8 negatives; AdamW, learning rate 1e-4 for the model and 2e-5 for the encoder, 500 warm-up steps |
| History articles | read from a cache of the current encoder's vectors, without gradient. The cache is rebuilt in full at every checkpoint and updated with every candidate vector computed. Candidates (click + 8 negatives) are encoded with gradients |
| Choice | val-sample AUC (the fixed 50,000 impressions of doc 14) at each quarter epoch; the best checkpoint scores all of Nov 14 |

**Why the history cache.** Encoding every article of a batch with gradients was measured at 1.27 s per step for batch 32 (915 articles), 5.6 GB GPU memory, and about 30 hours per epoch; batch 64 ran out of memory (`probe`). With gradients only through the candidates, a step encodes about 576 articles.

## 3. Checks before the run

- **Tokens:** 50% of articles have at most 60 word pieces, 90% at most 133; 13.3% are cut at 128 (`output/news/nrms_ft/tokens_128_check.json`).
- **The encoder reproduces the frozen vectors:** cosine 0.99997 (minimum, 1,000 articles of at most 128 word pieces) in bf16, and 1.0 in fp16 or fp32. For cut texts the mean cosine is 0.976.
- **Truncation costs nothing:** on a 2,000-impression val sample, M8's seed-42 model gives AUC 0.6942 with the frozen vectors and 0.6943 with the encoder's own vectors.
- **Smoke run (200 steps):** loss and val-sample AUC behave (0.6943 → 0.6959 at step 200).

## 4. Results (run `ft2`, 171.7 minutes)

**Checkpoints on the val sample** (50,000 Nov 14 impressions; the start is M8's seed-42 model):

| Step | Share of the epoch | Training loss | AUC | nDCG@10 |
|---|---|---|---|---|
| start | 0 | — | 0.6929 | 0.4164 |
| 10,596 | ¼ | 1.7857 | 0.6992 | 0.4208 |
| 21,192 | ½ | 1.7689 | 0.6976 | 0.4192 |
| 31,789 | ¾ | 1.7626 | 0.6997 | 0.4223 |
| **42,385** | **1** | 1.7551 | **0.7038** | **0.4257** |

The last checkpoint was chosen, and it scores all of Nov 14 as `nrms_ft_ft2`.

**All of Nov 14 (431,517 impressions):**

| Model | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| M8's seed-42 member (`nrms_user_pop_pos_neg8_cscale_cat_fresh`, the start) | 0.6937 | 0.3255 | 0.3549 | 0.4159 |
| M8, seed average of 3 (`nrms_catfresh_seedavg3`) | 0.6996 | 0.3293 | 0.3596 | 0.4208 |
| **fine-tuned, one model (`nrms_ft_ft2`)** | **0.7045** | **0.3336** | **0.3648** | **0.4256** |

**Paired over impressions (Wilcoxon), from `output/news/nrms_ft/ft2/compare_*.csv`:**

| Comparison | Group | AUC diff (95% interval) | nDCG@10 diff |
|---|---|---|---|
| vs seed-42 member | all | **+0.0108** (+0.0103 to +0.0112) | +0.0097 |
| | 0 / 1–3 / 4–10 / >10 | +0.0056 / +0.0072 / +0.0111 / +0.0112 | +0.0045 / +0.0053 / +0.0097 / +0.0104 |
| vs M8 (seed average) | all | **+0.0048** (+0.0044 to +0.0053), p = 5e-181 | +0.0048, p = 5e-95 |
| | 0 / 1–3 / 4–10 / >10 | +0.0031 / +0.0011 / +0.0040 / +0.0055 | +0.0020 / +0.0008 / +0.0036 / +0.0057 |

## 5. What it means

- **Fine-tuning the article encoder is the largest single gain for the neural model so far.**
  - Over its own start it adds +0.0108 AUC on all of Nov 14.
  - On the val sample the gain is +0.0109 (0.6929 → 0.7038). For comparison, the third epoch with frozen vectors added +0.0036 there (0.6893 → 0.6929).
  - One fine-tuned model also beats the average of three frozen-vector seeds (M8) by +0.0048 AUC and +0.0048 nDCG@10.
- **The gain grows with history length:** +0.011 for users with 4 or more clicks, +0.006–0.007 for shorter histories. Encoding articles better helps most where the user encoder has more clicked articles to compare with.
- **Empty histories:** 0.6103, above popularity on Nov 14 (0.6049, doc 16). This is a Nov 14 number; on dev, M8 fell clearly below popularity for empty histories (doc 20, H9).
- **The model has not stopped improving.** The last checkpoint is the best, and the training loss is still falling. A second epoch, or more trained layers, is the obvious next run.
- **Against the stack:** on Nov 14 the single fine-tuned model has a higher AUC than the no-article stack M9 (0.7045 vs 0.7007, day split, doc 19) and a lower nDCG@10 (0.4256 vs 0.4292). The two numbers are not directly comparable: M9's Nov 14 number comes from the day split of doc 19 (level 1 trained on Nov 9–12, level 2 on Nov 13), one training day less than the fine-tuned model. The fair use of the new model is as a level-1 input of the stack, in place of or next to the frozen-vector members.

**Leaderboard (test week Nov 16–22, upload 1073131, `news/ft_submit.py`):**

| Model | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| M8 (3 seeds, upload 1071112) | 0.6957 | | | |
| **fine-tuned, one model** | **0.6992** | 0.3479 | 0.3804 | 0.4373 |
| M9, ten-model stack (upload 1072725) | 0.7001 | 0.3505 | 0.3840 | 0.4408 |

- **The gain holds outside Nov 14:** +0.0035 over M8, a little less than on Nov 14 (+0.0048).
- **The single model is almost level with the stack:** 0.0009 AUC and 0.0035 nDCG@10 below M9, which needs ten level-1 models and five stackers.
- **Before the test week was scored,** the model was rebuilt from the checkpoint and reproduced its saved Nov 14 scores exactly.
- **Not a test:** this is one leaderboard upload of a development model.

## 6. Caveats

- **Selection on Nov 14:** the checkpoint was chosen among four by the val sample, which is part of Nov 14. Since the last checkpoint won and the curve rises, the selection effect is small, but the Nov 14 numbers are slightly optimistic.
- **One seed:** M8's frozen-vector models vary by 0.0015–0.0028 AUC between seeds (doc 14); the gain over the seed average (+0.0048) is larger than this spread, but a second seed would confirm it.
- **Not tested on dev.** Dev was used for the pre-registered test (doc 20). The model reaches dev only under a new pre-registration.

## 7. Next steps (proposed)

1. A second epoch from step 42,385 (about 3 hours), with the same checks.
2. Two more seeds, and a seed average of fine-tuned models.
3. The fine-tuned model as a level-1 input of the no-article stack (doc 19), trained on Nov 9–13, with level 2 trained on Nov 14 as before.
4. Then decide whether a new pre-registration (dev, or the leaderboard) is worth it.

## 8. Second epoch and the fine-tuned model in the stack (plan written before the runs, 2026-11-28)

Steps 1 and 3 of §7. Every setting below was fixed before any of these runs started, and every result is reported.

**Run `ft2e2`: a second epoch** (`nrms_finetune.py val ft2e2`)
- Starts from ft2's last checkpoint (step 42,385): the model and the two trained MiniLM layers.
- Same settings as ft2, but with a new shuffle (seed 43). The optimiser restarts with the same 500 warm-up steps, because ft2 did not save its optimiser state.
- Checks at each quarter epoch on the val sample; the best check scores all of Nov 14 as `nrms_ft_ft2e2`.
- Compared, paired, with `nrms_ft_ft2`, M8's seed-42 member and M8.

**Run `ftday`: the day split, for the stack** (`nrms_finetune.py val ftday`)
- ft2's settings, trained on the Nov 9–12 clicks only.
- Starts from the stack's own Nov 9–12 neural model (`nrms_user.py stackday`, seed 42, epoch 3), not from M8's Nov 9–13 model, so that no Nov 13 label enters level 1.
- The monitor is the fixed Nov 13 sample. There is no choice: the last checkpoint scores every Nov 13 and Nov 14 candidate.

**Stack** (`news/stack_ft.py`)
- Everything as doc 19: the ten level-1 models, the five stackers with their settings, the same early-stopping users, and an equal level-3 mean.
- **Input sets:**
  - `add` (main): the fine-tuned model as an 11th level-1 input (15 inputs);
  - `swap`: the fine-tuned model in place of the frozen-vector neural model (14 inputs).
- `xgb_over_nn` keeps `z_nrms_catfresh` as its base margin when that is an input; in `swap` it uses `z_nrms_ft`.
- **Day split (the fair Nov 14 estimate):** level 1 on Nov 9–12, level 2 trained on Nov 13, tested on Nov 14. Compared with doc 19's level 3 (`sd_na_l3_mean`, 0.7007 / 0.4292) and with each doc 19 stacker.
- **Check first:** this file's stacker code, given doc 19's own inputs, must give back doc 19's linear and LightGBM scores (`repro`).
- **Leaderboard file (`add` only):** level 1 trained on Nov 9–13, with ft2 as the fine-tuned input; level 2 trained on all of Nov 14, as in submission 9. Written to `output/news/submissions/stack_ft_add_l3/`, for one upload by hand.

## 9. Results of §8 (2026-11-29)

### 9.1 Second epoch (`ft2e2`, 168.7 minutes): no gain

**Checks on the val sample** (the start is ft2's last checkpoint):

| Step of epoch 2 | Training loss | AUC | nDCG@10 |
|---|---|---|---|
| start | — | 0.7038 | — |
| 10,596 | 1.7494 | 0.6982 | 0.4223 |
| **21,192** | 1.7440 | **0.7039** | **0.4266** |
| 31,789 | 1.7414 | 0.7012 | 0.4246 |
| 42,385 | 1.7408 | 0.7009 | 0.4226 |

**All of Nov 14, chosen step 21,192:** AUC 0.7041, MRR 0.3330, nDCG@5 0.3644, nDCG@10 0.4254.
- Against ft2 (paired, `output/news/nrms_ft/ft2e2/compare_vs_nrms_ft_ft2_*.csv`): AUC −0.0003 (−0.0007 to −0.0000), Wilcoxon p = 0.70; nDCG@10 −0.0002 (−0.0006 to +0.0002), p = 0.67.
- **The second epoch adds nothing,** even with its best checkpoint chosen on Nov 14. The training loss keeps falling (1.7494 → 1.7408), while the val sample does not rise.
- One epoch is enough. The open question in §5 ("the model has not stopped improving") is answered: it has.

### 9.2 Day-split fine-tune (`ftday`, 115.2 minutes): a large gain on the next day, none two days later

Trained on Nov 9–12 from the stack's Nov 9–12 neural model (seed 42). The monitor is the Nov 13 sample. The last checkpoint was used, as fixed in advance.

| Step | Training loss | Nov 13 sample AUC | nDCG@10 |
|---|---|---|---|
| start | — | 0.6948 | — |
| 7,890 | 1.7781 | 0.7021 | 0.4394 |
| 15,780 | 1.7629 | 0.7067 | 0.4415 |
| 23,669 | 1.7537 | 0.7096 | 0.4423 |
| **31,559** | 1.7480 | **0.7109** | 0.4423 |

**Every candidate of the two days, against its own start** (the frozen-vector seed-42 model of `nrms_user.py stackday`):

| Day | Days after training | Start: AUC / nDCG@10 | Fine-tuned: AUC / nDCG@10 | Change |
|---|---|---|---|---|
| Nov 13 | 1 | 0.6957 / 0.4302 | 0.7101 / 0.4423 | **+0.0144** / +0.0121 |
| Nov 14 | 2 | 0.6929 / 0.4143 | 0.6901 / 0.4122 | **−0.0028** / −0.0021 |

- **The gain of fine-tuning is tied to the day after training.** ft2 (trained to Nov 13) gained +0.0108 on Nov 14, its next day. ftday (trained to Nov 12) gains +0.0144 on its next day (Nov 13), and loses on the day after (Nov 14).
- **A likely reason:** most candidates of the next day were already shown in the training days, so the encoder can learn which of those articles get clicked. Two days later more candidates are new. This is a reading of the numbers, not tested here.
- **This fits the leaderboard:** ft2's gain over M8 shrank from +0.0048 on Nov 14 to +0.0035 on the test week (3–9 days after training, 83% of slots never shown before).
- **For the stack:** level 2 is trained on Nov 13, where the fine-tuned input is strong, and tested on Nov 14, where it is not. The leaderboard version has the same gap (level 2 trained on the next day, applied 3–9 days later). The day split therefore measures the setting the leaderboard file is used in.

### 9.3 The fine-tuned model in the no-article stack (`news/stack_ft.py`)

**Check first:** on doc 19's own inputs, the new code refits the linear and lgbm_rank stackers and reproduces doc 19's Nov 14 scores (max abs diff 9.5e-07 and 2.3e-07; AUC 0.7002 and 0.6969, equal to the saved ones; `output/news/stack_ft/day/repro/repro_check.json`).

**Level-1 input on Nov 14** (`sd_l1_nrms_ft`, the `ftday` model): AUC 0.6901, nDCG@10 0.4122. That is 0.0023 AUC below the stack's frozen-vector model `sd_l1_nrms_catfresh` (0.6924; −0.0028 to −0.0018).

**Day split** (level 1 Nov 9–12, level 2 trained on Nov 13, tested on all of Nov 14, 431,517 impressions). `add` = the ten doc 19 models plus `z_nrms_ft` (15 inputs, the main set fixed in §8). `swap` = `z_nrms_ft` in place of `z_nrms_catfresh` (14 inputs). Each change is against the same stacker in doc 19.

| Stacker | doc 19: AUC / nDCG@10 | add: AUC / nDCG@10 | change | swap: AUC / nDCG@10 | change |
|---|---|---|---|---|---|
| mlp_list | 0.6988 / 0.4287 | 0.6994 / 0.4289 | +0.0007 / +0.0002 | 0.7005 / 0.4295 | +0.0018 / +0.0008 |
| xgb_rank | 0.6974 / 0.4263 | 0.6985 / 0.4275 | +0.0011 / +0.0012 | 0.6993 / 0.4282 | +0.0019 / +0.0019 |
| xgb_over_nn | 0.6972 / 0.4264 | 0.6989 / 0.4276 | +0.0016 / +0.0012 | 0.6988 / 0.4282 | +0.0016 / +0.0018 |
| linear | 0.7002 / 0.4258 | 0.7018 / 0.4279 | +0.0015 / +0.0022 | 0.7010 / 0.4274 | +0.0008 / +0.0016 |
| lgbm_rank | 0.6969 / 0.4254 | 0.6982 / 0.4270 | +0.0014 / +0.0016 | 0.6988 / 0.4278 | +0.0019 / +0.0024 |
| **level 3 (mean)** | **0.7007 / 0.4292** | **0.7020 / 0.4306** | **+0.0013 / +0.0014** | **0.7020 / 0.4307** | **+0.0012 / +0.0014** |

- **Level 3, add, against doc 19's level 3 (M9's design):** AUC +0.0013 (+0.0010 to +0.0016), Wilcoxon p = 4.3e-61; nDCG@10 +0.0014 (+0.0010 to +0.0017), p = 3.8e-50 (`output/news/stack_ft/day/add/level3/compare_vs_sd_na_l3_mean_*.csv`).
- **Every stacker gains,** in both input sets, on both metrics: +0.0007 to +0.0019 AUC. The two sets end level at level 3 (0.7020 each).
- **Against the fine-tuned model alone** (0.6901), level 3 adds +0.0119 AUC and +0.0184 nDCG@10.
- **Empty histories** (11,393 impressions) are the exception: add 0.5968 vs 0.6003 (−0.0035, −0.0065 to −0.0004, p = 0.29); swap 0.6028 (+0.0025, −0.0004 to +0.0053).
- **The gain comes from a different input, not a better one.** On Nov 14 the fine-tuned model is weaker than the model it joins (0.6901 vs 0.6924), yet every stacker improves when it is added. Its errors differ from the frozen-vector models'. The day-to-day decay of §9.2 is already inside these numbers: level 2 learned on Nov 13, where `z_nrms_ft` was strong, and was scored on Nov 14, where it is not.
- The gain (+0.0013) is below the guess of +0.002 to +0.004 given before the runs. That guess was made before §9.2 was known.

**Leaderboard version** (`stack_ft.py lb add`, written 2026-11-29 06:04): level 1 = doc 19's ten models (Nov 9–13) plus `ft2` (Nov 9–13); level 2 = the five stackers trained on all of Nov 14; level 3 = their equal mean.
- File: `output/news/submissions/stack_ft_add_l3/prediction.zip` (108.0 MB, 2,370,727 impressions, format-checked by `mind_eval.write_submission()`).
- The linear stacker gives `z_nrms_ft` the largest weight of all inputs in both history groups (0.2876 for empty histories, 0.2863 for 1–3; `output/news/stack_ft/lb/add/linear/info.json`).
- Caveat: `ft2`'s checkpoint was chosen on a Nov 14 sample, and level 2 is trained on Nov 14. The day-split version has no such overlap (ftday used the last checkpoint, fixed in advance).
- Status: development model, not part of the pre-registration. Its Nov 14 estimate is the day-split number (0.7020), as for submissions 8 and 9.

**Leaderboard result** (submission 1073862, 2026-11-29 11:30): **AUC 0.7053**, MRR 0.3546, nDCG@5 0.3890, nDCG@10 0.4456 (`output/news/submissions/stack_ft_add_l3/scores_1073862.json`).
- Against M9 (0.7001 / 0.3505 / 0.3840 / 0.4408): +0.0052 AUC, +0.0048 nDCG@10. The best leaderboard score of the study.
- The leaderboard gain is four times the day-split estimate (+0.0013). The day split did not over-state the gain; if anything it under-stated it. One upload, no confidence interval.
