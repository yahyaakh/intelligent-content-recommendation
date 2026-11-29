# News results log

One row per run, newest last. The numbers are copied from `output/news/results/<split>_summary.csv` (written by `mind_eval.evaluate()`). Per-impression results are in `output/news/results/<split>/<name>/per_impression.csv.gz`.

**Split** says where the numbers come from:
- **dev (development):** runs before the protocol of doc 05;
- **val:** Nov 14, the validation day;
- **final:** the pre-registered final test.
- **val_llm:** the 2,000-impression Nov 14 sample of doc 22 (500 per history group); **val_llm_halfB:** its held-out half for the fusion weight.

| Date | Run name | Split | AUC | MRR | nDCG@5 | nDCG@10 | Doc | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-06 | random | dev (development) | 0.5001 | 0.2193 | 0.2241 | 0.2867 | 02 | uniform random scores, seed 1 |
| 2026-11-06 | file_order | dev (development) | 0.5001 | 0.2187 | 0.2233 | 0.2864 | 02 | candidates in `behaviors.tsv` order |
| 2026-11-06 | news_mlp_3feat | dev (development) | 0.6175 | 0.2974 | 0.3236 | 0.3837 | 04 | MLP: history size, category and subcategory match; trained on Nov 9–13 |
| 2026-11-06 | covisitation_top50 | dev (development) | 0.5040 | 0.2242 | 0.2300 | 0.2925 | 04 | item co-visitation, cosine-normalised shared readers, top 50 neighbours, fit on all of train |
| 2026-11-06 | lgbm_minilm_5feat | dev (development) | 0.6492 | 0.3184 | 0.3492 | 0.4081 | 04 | LightGBM lambdarank, 5 MiniLM/category features; trained on Nov 9–13 |
| 2026-11-11 | single_shown_1h | dev (development) | 0.5152 | 0.2224 | 0.2352 | 0.3019 | 03 | showings in the last hour |
| 2026-11-11 | single_shown_6h | dev (development) | 0.5135 | 0.2312 | 0.2500 | 0.3063 | 03 | showings in the last 6 hours |
| 2026-11-11 | single_shown_24h | dev (development) | 0.5137 | 0.2299 | 0.2437 | 0.3042 | 03 | showings in the last 24 hours |
| 2026-11-11 | single_shown_all | dev (development) | 0.5149 | 0.2270 | 0.2383 | 0.2999 | 03 | showings since Nov 9 |
| 2026-11-11 | single_prev_ctr | dev (development) | 0.6157 | 0.2812 | 0.3081 | 0.3661 | 03 | smoothed click rate of the day before (m = 10) |
| 2026-11-11 | single_cum_ctr | dev (development) | 0.6294 | 0.2870 | 0.3137 | 0.3730 | 03 | smoothed click rate over all earlier days (m = 10) |
| 2026-11-12 | lgbm_minilm_pop15 | dev (development) | **0.6821** | **0.3353** | **0.3723** | **0.4313** | 04 | LightGBM lambdarank, 5 MiniLM + 10 popularity features; trained on Nov 9–13 |
| 2026-11-19 | single_age | val | 0.5400 | 0.2144 | 0.2178 | 0.2781 | 07 | −age_hours (newest first); age = hours since first showing |
| 2026-11-19 | single_cum_ctr | val | 0.6076 | 0.2571 | 0.2692 | 0.3309 | 07 | popularity reference on validation |
| 2026-11-23 | single_content_mean | val | 0.6319 | 0.2928 | 0.3143 | 0.3729 | 09 | cosine of candidate with mean MiniLM history vector; 0 for empty history |
| 2026-11-23 | hybrid_e_content_cumctr | val | 0.6603 | 0.2960 | 0.3201 | 0.3827 | 09 | content + cum_ctr, α per history group (0 / 0.3 / 0.4 / 0.5) chosen on val |
| 2026-11-23 | lgbm_minilm_pop15 | val | 0.6655 | 0.3045 | 0.3316 | 0.3933 | 11 | doc 04 ranker (trained Nov 9–13, not retrained), 5 MiniLM + 10 popularity features |
| 2026-11-23 | group_switch_auc | val | 0.6676 | 0.3030 | 0.3298 | 0.3917 | 12 | best val-AUC method per history group: popularity / Hybrid E / Hybrid E / LightGBM; chosen on val (in-sample) |
| 2026-11-23 | lgbm_pop15_base | val | 0.6650 | 0.3031 | 0.3302 | 0.3923 | 13 | doc 04 ranker retrained (batched input), no weights |
| 2026-11-23 | lgbm_pop15_w_sqrt | val | 0.6660 | 0.3019 | 0.3292 | 0.3912 | 13 | as base, impression weight ∝ 1/√(group share) |
| 2026-11-23 | lgbm_pop15_w_equal | val | 0.6666 | 0.3019 | 0.3295 | 0.3913 | 13 | as base, equal total weight per history group |
| 2026-11-23 | lgbm_pop_g0 | val | 0.5530 | 0.2253 | 0.2323 | 0.2983 | 13 | 10 popularity features only, trained on empty histories only |
| 2026-11-23 | lgbm_pop_all | val | 0.5606 | 0.2266 | 0.2347 | 0.3011 | 13 | 10 popularity features only, trained on all Nov 9–13 impressions |
| 2026-11-23 | lgbm_minilm_cumctr | val | 0.6733 | 0.3040 | 0.3320 | 0.3928 | 13 | 5 MiniLM features + cum_ctr |
| 2026-11-23 | lgbm_minilm_cumctr_mono | val | 0.6750 | 0.3047 | 0.3324 | 0.3935 | 13 | 5 MiniLM features + cum_ctr, monotone rising in cum_ctr |
| 2026-11-24 | nrms_user_minilm | val | 0.6531 | 0.3004 | 0.3256 | 0.3854 | 14 | learned user encoder (self-attention + pooling) on frozen MiniLM vectors; 4 negatives, 3 epochs; no popularity |
| 2026-11-24 | nrms_user_pop | val | 0.6786 | 0.3156 | 0.3431 | 0.4033 | 14 | + popularity term w[history group] · standardised log cum_ctr |
| 2026-11-24 | nrms_user_pop_pos | val | 0.6788 | 0.3151 | 0.3425 | 0.4029 | 14 | + learned recency vector per history slot |
| 2026-11-24 | nrms_user_pop_pos_neg8 | val | 0.6796 | 0.3167 | 0.3435 | 0.4038 | 14 | + 8 negatives per click |
| 2026-11-24 | nrms_user_pop_pos_neg8_long | val | 0.6758 | 0.3141 | 0.3407 | 0.4010 | 14 | as pop_pos_neg8, dropout 0.1, 5 epochs (epoch 2 chosen) |
| 2026-11-24 | nrms_user_pop_pos_neg8_no9 | val | 0.6765 | 0.3135 | 0.3406 | 0.4011 | 14 | as pop_pos_neg8, trained on Nov 10–13 only |
| 2026-11-24 | nrms_user_pop_pos_neg8_cscale | val | 0.6834 | 0.3192 | 0.3469 | 0.4070 | 14 | as pop_pos_neg8, + content weight per history group |
| 2026-11-24 | nrms_switch_g0_cumctr__pop_pos_neg8_cscale | val | 0.6840 | 0.3195 | 0.3474 | 0.4074 | 14 | empty history: cum_ctr; otherwise nrms_user_pop_pos_neg8_cscale (group-0 rule of doc 12) |
| 2026-11-25 | nrms_user_pop_pos_neg8_seed1 | val | 0.6809 | 0.3175 | 0.3453 | 0.4054 | 14 | seed check: pop_pos_neg8 with seed 1 |
| 2026-11-25 | nrms_user_pop_pos_neg8_cscale_seed1 | val | 0.6819 | 0.3179 | 0.3460 | 0.4063 | 14 | seed check: pop_pos_neg8_cscale with seed 1 |
| 2026-11-25 | nrms_user_pop_pos_neg8_seed2 | val | 0.6781 | 0.3140 | 0.3404 | 0.4012 | 14 | seed check: pop_pos_neg8 with seed 2 |
| 2026-11-25 | nrms_user_pop_pos_neg8_cscale_seed2 | val | 0.6825 | 0.3190 | 0.3464 | 0.4068 | 14 | seed check: pop_pos_neg8_cscale with seed 2; cscale > pop_pos_neg8 for all 3 seeds (mean 0.6826 vs 0.6795) |
| 2026-11-25 | nrms_cscale_seedavg3 | val | 0.6855 | 0.3209 | 0.3493 | 0.4094 | 15 | mean of within-impression standardised scores of pop_pos_neg8_cscale, seeds 42, 1, 2 |
| 2026-11-25 | nrms_cscale_seedavg3_switch | val | 0.6859 | 0.3212 | 0.3496 | 0.4098 | 15 | empty history: cum_ctr; otherwise nrms_cscale_seedavg3 |
| 2026-11-25 | blend_seedavg3_m6_equal | val | 0.6919 | 0.3195 | 0.3489 | 0.4105 | 15 | 0.5 × seed average + 0.5 × M6 (lgbm_minilm_cumctr_mono), both standardised within impressions; weight fixed in advance |
| 2026-11-25 | blend_seedavg3_m6_equal_switch | val | 0.6921 | 0.3197 | 0.3491 | 0.4107 | 15 | empty history: cum_ctr; otherwise blend_seedavg3_m6_equal |
| 2026-11-25 | nrms_user_pop_pos_neg8_cscale_cat | val | 0.6907 | 0.3230 | 0.3522 | 0.4131 | 16 | as pop_pos_neg8_cscale, + learned category and subcategory vectors (32 each) on the article input; epoch 3 of 3 |
| 2026-11-25 | nrms_user_pop_pos_neg8_cscale_fresh | val | 0.6854 | 0.3208 | 0.3489 | 0.4090 | 16 | as pop_pos_neg8_cscale, + age, showings in the last hour and older_than_log next to cum_ctr (weight per input and group); epoch 2 of 3 |
| 2026-11-25 | nrms_switch_g0_cumctr__pop_pos_neg8_cscale_cat | val | 0.6909 | 0.3233 | 0.3526 | 0.4134 | 16 | empty history: cum_ctr; otherwise nrms_user_pop_pos_neg8_cscale_cat |
| 2026-11-25 | nrms_user_pop_pos_neg8_cscale_cat_fresh | val | 0.6937 | 0.3255 | 0.3549 | 0.4159 | 16 | cat + fresh in one model; epoch 3 of 3; empty histories 0.6046 vs popularity 0.6049 |
| 2026-11-25 | nrms_switch_g0_cumctr__pop_pos_neg8_cscale_cat_fresh | val | 0.6937 | 0.3256 | 0.3551 | 0.4159 | 16 | empty history: cum_ctr; otherwise nrms_user_pop_pos_neg8_cscale_cat_fresh |
| 2026-11-26 | nrms_user_pop_pos_neg8_cscale_cat_fresh_seed1 | val | 0.6973 | 0.3271 | 0.3567 | 0.4179 | 16 | seed check: cat + fresh with seed 1; +0.0154 AUC over cscale seed 1 |
| 2026-11-26 | nrms_user_pop_pos_neg8_cscale_cat_fresh_seed2 | val | 0.6940 | 0.3251 | 0.3541 | 0.4156 | 16 | seed check: cat + fresh with seed 2; +0.0114 AUC over cscale seed 2; mean over 3 seeds 0.6950 / 0.4165 |
| 2026-11-26 | nrms_catfresh_seedavg3 | val | 0.6996 | 0.3293 | 0.3596 | **0.4208** | 16 | mean of within-impression standardised scores of cat + fresh, seeds 42, 1, 2; empty histories 0.6072 (popularity 0.6049) |
| 2026-11-26 | nrms_catfresh_seedavg3_switch | val | 0.6996 | **0.3294** | **0.3597** | **0.4208** | 16 | empty history: cum_ctr; otherwise nrms_catfresh_seedavg3 |
| 2026-11-26 | blend_catfresh_seedavg3_m6_equal | val | **0.7005** | 0.3248 | 0.3554 | 0.4174 | 16 | 0.5 × cat + fresh seed average + 0.5 × M6, both standardised within impressions; weight fixed in advance (doc 15 recipe); empty histories 0.6125 |
| 2026-11-26 | blend_catfresh_seedavg3_m6_equal_switch | val | 0.7003 | 0.3249 | 0.3555 | 0.4174 | 16 | empty history: cum_ctr; otherwise blend_catfresh_seedavg3_m6_equal |
| 2026-11-26 | l1_logreg | val | 0.6662 | 0.3134 | 0.3382 | 0.3980 | 17 | stack level 1: logistic regression on 17 transformed features + missing flags + category; 20% of Nov 9-13 |
| 2026-11-26 | l1_mlp | val | 0.6624 | 0.3035 | 0.3287 | 0.3916 | 17 | stack level 1: MLP 256-128, pointwise log loss, same inputs as logreg; 20% of Nov 9-13 |
| 2026-11-26 | l1_xgb_rank | val | 0.6824 | 0.3246 | 0.3527 | 0.4131 | 17 | stack level 1: XGBoost rank:ndcg (GPU), 18 extended features incl. age, older_than_log, category; 20% of Nov 9-13; 896 trees |
| 2026-11-26 | l1_lgbm_binary | val | 0.6580 | 0.3024 | 0.3262 | 0.3892 | 17 | stack level 1: LightGBM binary (pointwise), 18 extended features; 20% of Nov 9-13; 1,356 trees |
| 2026-11-26 | l2_mlp_list | val | 0.7461 | 0.3723 | 0.4096 | 0.4672 | 18 | **LEAKY, not a valid result:** MLP stacker trained and tested on Nov 14 (5 folds by user); learns Nov 14 article clicks from other users; empty histories 0.6628 vs popularity 0.6049 |
| 2026-11-26 | sd_l1_nrms_catfresh | val | 0.6924 | 0.3233 | 0.3520 | 0.4134 | 18 | stack by day, level 1: cat + fresh seed average (42, 1, 2), trained on Nov 9-12 for a fixed 3 epochs; fair baseline for the stack |
| 2026-11-26 | sd_l1_nrms_base | val | 0.6449 | 0.2940 | 0.3170 | 0.3762 | 18 | stack by day, level 1: content-only neural encoder, Nov 9-12, 3 epochs |
| 2026-11-26 | sd_l1_lgbm15 | val | 0.6707 | 0.3144 | 0.3411 | 0.4015 | 18 | stack by day, level 1: M4 settings, all Nov 9-12 impressions |
| 2026-11-26 | sd_l1_lgbm_mono | val | 0.6744 | 0.3046 | 0.3325 | 0.3932 | 18 | stack by day, level 1: M6 settings, all Nov 9-12 impressions |
| 2026-11-26 | sd_l1_xgb_rank | val | 0.6810 | 0.3226 | 0.3509 | 0.4108 | 18 | stack by day, level 1: doc 17 XGBoost ranker, 20% of Nov 9-12 |
| 2026-11-26 | sd_l1_lgbm_binary | val | 0.6711 | 0.3083 | 0.3343 | 0.3957 | 18 | stack by day, level 1: doc 17 LightGBM binary, 20% of Nov 9-12 |
| 2026-11-26 | sd_l1_mlp | val | 0.6664 | 0.3066 | 0.3307 | 0.3928 | 18 | stack by day, level 1: doc 17 MLP, 20% of Nov 9-12 |
| 2026-11-26 | sd_l1_logreg | val | 0.6638 | 0.3137 | 0.3392 | 0.3980 | 18 | stack by day, level 1: doc 17 logistic regression, 20% of Nov 9-12 |
| 2026-11-26 | sd_l2_mlp_list | val | 0.6899 | 0.3272 | 0.3563 | 0.4174 | 18 | stack by day, level 2: MLP 128-64 listwise stacker on 10 level-1 scores + 7 inputs, trained on Nov 13 |
| 2026-11-26 | sd_l2_xgb_over_nn | val | 0.6877 | 0.3246 | 0.3531 | 0.4141 | 18 | stack by day, level 2: XGBoost rank:ndcg starting from the neural score (base_margin), trained on Nov 13; 2,091 rounds |
| 2026-11-26 | sd_l2_xgb_rank | val | 0.6862 | 0.3236 | 0.3519 | 0.4128 | 18 | stack by day, level 2: XGBoost rank:ndcg stacker, trained on Nov 13; 2,039 rounds |
| 2026-11-26 | sd_l3_mean | val | 0.6909 | 0.3275 | 0.3567 | 0.4178 | 18 | stack by day, level 3: equal mean of the 3 standardised level-2 scores; vs sd_l1_nrms_catfresh −0.0015 AUC, +0.0044 nDCG@10; empty histories 0.5878 (popularity 0.6049) |
| 2026-11-27 | leak_ctr_otherfolds | val | 0.6561 | 0.2871 | 0.3045 | 0.3674 | 18 | **LEAK CHECK, uses Nov 14 labels:** article's Nov 14 click rate among the other 4 user folds, used as the score |
| 2026-11-27 | leak_ctr_earlier | val | 0.6535 | 0.2835 | 0.3000 | 0.3633 | 18 | **LEAK CHECK, uses Nov 14 labels:** article's Nov 14 click rate in strictly earlier impressions (any user) |
| 2026-11-27 | leak_mlp_article_userfold | val | 0.6726 | 0.3102 | 0.3309 | 0.3877 | 18 | **LEAKY, not a valid result:** listwise MLP stacker on article-only inputs (z_pop, impression size, cum_ctr, age, category), trained on other Nov 14 users (5 folds by user) |
| 2026-11-27 | leak_mlp_article_day | val | 0.6007 | 0.2496 | 0.2613 | 0.3240 | 18 | leak check: the same article-only stacker trained on Nov 13 (level 1 Nov 9-12) |
| 2026-11-27 | leak_mlp_noarticle_userfold | val | 0.7260 | 0.3551 | 0.3902 | 0.4491 | 18 | **LEAKY, not a valid result:** listwise MLP stacker without cum_ctr, age, category, trained on other Nov 14 users |
| 2026-11-27 | leak_mlp_noarticle_day | val | 0.6988 | 0.3367 | 0.3680 | 0.4287 | 18 | the same no-article stacker trained on Nov 13 (level 1 Nov 9-12); vs sd_l1_nrms_catfresh +0.0063 AUC, +0.0153 nDCG@10; input set chosen after seeing Nov 14 results |
| 2026-11-27 | sd_na_l2_linear | val | 0.7002 | 0.3342 | 0.3652 | 0.4258 | 19 | stack by day, no article inputs, level 2: listwise linear stacker, one weight per level-1 z-score and history group + z sd; trained on Nov 13; empty histories 0.6042 |
| 2026-11-27 | sd_na_l2_lgbm_rank | val | 0.6969 | 0.3336 | 0.3646 | 0.4254 | 19 | stack by day, no article inputs, level 2: LightGBM lambdarank, trained on Nov 13; 385 rounds |
| 2026-11-27 | sd_na_l2_xgb_rank | val | 0.6974 | 0.3343 | 0.3660 | 0.4263 | 19 | stack by day, no article inputs, level 2: XGBoost rank:ndcg, trained on Nov 13; 1,316 rounds |
| 2026-11-27 | sd_na_l2_xgb_over_nn | val | 0.6972 | 0.3346 | 0.3660 | 0.4264 | 19 | stack by day, no article inputs, level 2: XGBoost from the neural score (base_margin), trained on Nov 13; 1,310 rounds |
| 2026-11-27 | sd_na_l3_mean | val | **0.7007** | **0.3370** | **0.3689** | **0.4292** | 19 | stack by day, level 3: equal mean of the 5 no-article stackers (mlp_list = leak_mlp_noarticle_day); vs neural model trained Nov 9-12 +0.0083 AUC / +0.0159 nDCG@10; vs M8 +0.0011 / +0.0085; input set chosen on Nov 14 |
| 2026-11-28 | M1 | final | 0.6294 | 0.2870 | 0.3137 | 0.3730 | 20 | popularity (cum_ctr); empty histories 0.6233 |
| 2026-11-28 | M2 | final | 0.6350 | 0.3076 | 0.3352 | 0.3947 | 20 | content alone; empty histories 0.5005 |
| 2026-11-28 | M3 | final | 0.6732 | 0.3192 | 0.3528 | 0.4135 | 20 | Hybrid E, alpha 0 / 0.3 / 0.4 / 0.5; H1 confirmed (+0.0438 over M1) |
| 2026-11-28 | M4 | final | 0.6821 | 0.3353 | 0.3723 | 0.4313 | 20 | LightGBM 15 features, Nov 9-13; H4 confirmed (empty histories −0.0196 vs M1) |
| 2026-11-28 | M5 | final | 0.6847 | 0.3335 | 0.3701 | 0.4293 | 20 | per-group switch; H5 rejected (beats M6 by 0.0045) |
| 2026-11-28 | M6 | final | 0.6803 | 0.3350 | 0.3714 | 0.4300 | 20 | LightGBM 5 MiniLM + monotone cum_ctr; H2 rejected (−0.0018 vs M4), H3 rejected (empty histories −0.0089 vs M1) |
| 2026-11-28 | M8 | final | 0.6853 | 0.3382 | 0.3738 | 0.4359 | 20 | neural seed average; H7 confirmed (+0.0050 over M6), H9 rejected (empty histories −0.0189 vs M1) |
| 2026-11-28 | M9 | final | **0.6970** | **0.3468** | **0.3847** | **0.4463** | 20 | no-article stack (frozen); H8 confirmed (+0.0117 over M8); best on every metric |
| 2026-11-28 | nrms_ft_ft2 | val | 0.7045 | 0.3336 | 0.3648 | 0.4256 | 21 | MiniLM top 2 layers fine-tuned inside M8's seed-42 model, 1 epoch; +0.0108 AUC over its start, +0.0048 over M8 (seed average); empty histories 0.6103 |
| 2026-11-29 | nrms_ft_ft2e2 | val | 0.7041 | 0.3330 | 0.3644 | 0.4254 | 21 | a second fine-tuning epoch from ft2 (step 21,192 of 42,385 chosen on the val sample); vs ft2 −0.0003 AUC (p = 0.70), −0.0002 nDCG@10 (p = 0.67): no gain |
| 2026-11-29 | sd_l1_nrms_ft | val | 0.6901 | 0.3226 | 0.3509 | 0.4122 | 21 | day-split fine-tune (trained Nov 9-12, last checkpoint); −0.0023 AUC vs sd_l1_nrms_catfresh (0.6924); +0.0144 on Nov 13, its next day |
| 2026-11-29 | sdft_add_l3_mean | val | 0.7020 | 0.3384 | 0.3703 | 0.4306 | 21 | doc 19 stack + z_nrms_ft (day split: level 2 trained Nov 13); +0.0013 AUC (+0.0010 to +0.0016), +0.0014 nDCG@10 over sd_na_l3_mean (M9 design); all 5 stackers gain |
| 2026-11-29 | sdft_swap_l3_mean | val | 0.7020 | 0.3386 | 0.3707 | 0.4307 | 21 | z_nrms_ft in place of z_nrms_catfresh (day split); +0.0012 AUC, +0.0014 nDCG@10 over sd_na_l3_mean |
| 2026-11-29 | m1_cum_ctr | val_llm | 0.6002 | 0.2628 | 0.2735 | 0.3358 | 22 | M1 popularity on the LLM sample |
| 2026-11-29 | sd_na_l3_mean | val_llm | 0.6602 | 0.3172 | 0.3384 | 0.4032 | 22 | M9 design on the LLM sample |
| 2026-11-29 | llm_r1_k10 | val_llm | 0.6512 | 0.3034 | 0.3257 | 0.3920 | 22 | deepseek-v4.1-flash reranks M9's top 10; prompt r1 (titles) |
| 2026-11-29 | llm_r2_k10 | val_llm | 0.6495 | 0.3030 | 0.3254 | 0.3917 | 22 | as r1 + category/subcategory + first abstract sentence |
| 2026-11-29 | llm_r3_k10 | val_llm | 0.6588 | 0.3003 | 0.3219 | 0.3892 | 22 | as r2 + clicks/showings so far + article age |
| 2026-11-29 | sd_na_l3_mean | val_llm_halfB | 0.6678 | 0.3199 | 0.3407 | 0.4064 | 22 | M9 on half B |
| 2026-11-29 | llm_r1_k10_fusion | val_llm_halfB | 0.6661 | 0.3094 | 0.3393 | 0.3983 | 22 | rank fusion with M9, w = 0.5 chosen on half A |
| 2026-11-29 | llm_r2_k10_fusion | val_llm_halfB | 0.6681 | 0.3132 | 0.3374 | 0.4013 | 22 | rank fusion with M9, w = 0.3 chosen on half A |
| 2026-11-29 | llm_r3_k10_fusion | val_llm_halfB | 0.6679 | 0.3088 | 0.3354 | 0.3967 | 22 | rank fusion with M9, w = 0.7 chosen on half A |
| 2026-11-29 | llm_r3_k20 | val_llm | 0.6476 | 0.2955 | 0.3113 | 0.3738 | 22 | DeepSeek reranks M9's top 20, prompt r3; −0.0112 AUC vs K = 10 (p = 2e-9) |
| 2026-11-29 | llm_r3_k20_fusion | val_llm_halfB | 0.6715 | 0.3130 | 0.3407 | 0.4014 | 22 | rank fusion with M9, w = 0.4 chosen on half A; +0.0037 AUC vs M9 (p = 0.25) |
| 2026-11-29 | llm_r3_k10_mimo-v2.6-pro | val_llm | 0.6606 | 0.3097 | 0.3282 | 0.3968 | 22 | MiMo V2.6 Pro reranks M9's top 10, prompt r3; vs M9 +0.0004 AUC (p = 0.41); vs DeepSeek r3 +0.0076 nDCG@10 (p = 0.043) |
| 2026-11-29 | llm_r3_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6680 | 0.3133 | 0.3417 | 0.4010 | 22 | rank fusion with M9, w = 0.6 chosen on half A; +0.0002 AUC vs M9 (p = 0.93) |
| 2026-11-29 | sdft_add_l3_mean | val_llm | 0.6569 | 0.3175 | 0.3428 | 0.4009 | 22 | fine-tuned stack (doc 21) on the LLM sample; M9 0.6602 there |
| 2026-11-29 | llm_r3_k10_mimo-v2.6-pro_on-sdft | val_llm | 0.6597 | 0.3084 | 0.3290 | 0.3932 | 22 | MiMo reranks the fine-tuned stack's top 10, r3; vs its base +0.0028 AUC (p = 0.82) |
| 2026-11-29 | llm_r3_k10_mimo-v2.6-pro_on-sdft_fusion | val_llm_halfB | 0.6696 | 0.3194 | 0.3458 | 0.4032 | 22 | fusion with the fine-tuned stack, w = 0.6 chosen on half A; +0.0039 AUC vs base (p = 0.061) |
| 2026-11-29 | llm_r3_k10_mimo-v2.6-pro_think | val_llm | 0.6577 | 0.3068 | 0.3280 | 0.3949 | 22 | MiMo with reasoning on, r3, M9's top 10; vs reasoning off −0.0029 AUC (p = 0.93); $1.76 per 2,000 |
| 2026-11-29 | llm_r3_k10_mimo-v2.6-pro_think_fusion | val_llm_halfB | 0.6659 | 0.3097 | 0.3392 | 0.3988 | 22 | fusion with M9, w = 0.7 chosen on half A; −0.0019 AUC vs M9 (p = 0.96) |

**Internal validation (Nov 14, 431,517 impressions; scikit-learn nDCG, not `mind_eval`; not comparable with the table above):**

| Run | nDCG@5 | nDCG@10 | File |
|---|---|---|---|
| news_mlp_3feat | 0.2811 | 0.3411 | `output/news/news_mlp_3feat_internal_val.json` |
| lgbm_minilm_5feat | 0.3250 | 0.3832 | `output/news/lgbm_minilm_5feat_internal_val.json` |
