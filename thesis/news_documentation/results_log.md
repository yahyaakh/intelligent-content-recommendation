# News results log

One row per run, newest last. The numbers are copied from `output/news/results/<split>_summary.csv` (written by `mind_eval.evaluate()`). Per-impression results are in `output/news/results/<split>/<name>/per_impression.csv.gz`.

**Split** says where the numbers come from:
- **dev (development):** runs before the protocol of doc 05;
- **val:** Nov 14, the validation day;
- **final:** the pre-registered final test.
- **val_llm:** the 2,000-impression Nov 14 sample of doc 22 (500 per history group); **val_llm_halfB:** its held-out half for the fusion weight.
- **val_new:** 2,000 Nov 14 impressions with an empty history (doc 22 section 15); **val_new_halfB:** its held-out half for the fusion weight.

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
| 2026-11-29 | m1_cum_ctr | val_new | 0.6045 | 0.2486 | 0.2592 | 0.3222 | 22 | M1 popularity on the empty-history sample (the base) |
| 2026-11-29 | sd_na_l3_mean | val_new | 0.5975 | 0.2524 | 0.2570 | 0.3274 | 22 | M9 design on the empty-history sample |
| 2026-11-29 | sdft_add_l3_mean | val_new | 0.5977 | 0.2564 | 0.2678 | 0.3299 | 22 | fine-tuned stack on the empty-history sample |
| 2026-11-29 | llm_r2_k10_mimo-v2.6-pro_on-m1 | val_new | 0.5909 | 0.2386 | 0.2471 | 0.3147 | 22 | MiMo V2.6 Pro reranks M1's top 10, prompt n1 (text only); −0.0136 AUC vs M1 (p = 0.011) |
| 2026-11-29 | llm_r2_k20_mimo-v2.6-pro_on-m1 | val_new | 0.5838 | 0.2364 | 0.2439 | 0.3079 | 22 | MiMo V2.6 Pro reranks M1's top 20, prompt n1 (text only); −0.0207 AUC vs M1 (p = 0.00029) |
| 2026-11-29 | llm_r2_k50_mimo-v2.6-pro_on-m1 | val_new | 0.5653 | 0.2296 | 0.2362 | 0.2963 | 22 | MiMo V2.6 Pro reranks M1's top 50, prompt n1 (text only); −0.0392 AUC vs M1 (p = 2e-08) |
| 2026-11-29 | llm_r3_k10_mimo-v2.6-pro_on-m1 | val_new | 0.6059 | 0.2475 | 0.2553 | 0.3205 | 22 | MiMo V2.6 Pro reranks M1's top 10, prompt n2 (+ clicks, age); +0.0015 AUC vs M1 (p = 0.26) |
| 2026-11-29 | llm_r3_k20_mimo-v2.6-pro_on-m1 | val_new | 0.6093 | 0.2493 | 0.2569 | 0.3207 | 22 | MiMo V2.6 Pro reranks M1's top 20, prompt n2 (+ clicks, age); +0.0049 AUC vs M1 (p = 0.41) |
| 2026-11-29 | llm_r3_k50_mimo-v2.6-pro_on-m1 | val_new | 0.6042 | 0.2469 | 0.2541 | 0.3188 | 22 | MiMo V2.6 Pro reranks M1's top 50, prompt n2 (+ clicks, age); −0.0003 AUC vs M1 (p = 0.19) |
| 2026-11-29 | llm_r3_k10_on-m1 | val_new | 0.6040 | 0.2474 | 0.2544 | 0.3201 | 22 | DeepSeek V4.1 Flash reranks M1's top 10, prompt n2 (+ clicks, age); −0.0005 AUC vs M1 (p = 0.11) |
| 2026-11-29 | llm_r3_k20_on-m1 | val_new | 0.6050 | 0.2463 | 0.2530 | 0.3192 | 22 | DeepSeek V4.1 Flash reranks M1's top 20, prompt n2 (+ clicks, age); +0.0006 AUC vs M1 (p = 0.26) |
| 2026-11-29 | llm_r3_k50_on-m1 | val_new | 0.5975 | 0.2464 | 0.2545 | 0.3179 | 22 | DeepSeek V4.1 Flash reranks M1's top 50, prompt n2 (+ clicks, age); −0.0069 AUC vs M1 (p = 0.023) |
| 2026-11-29 | llm_r3_k10_gemma4_on-m1 | val_new | 0.6045 | 0.2484 | 0.2542 | 0.3209 | 22 | gemma4:31b reranks M1's top 10, prompt n2 (+ clicks, age); +0.0001 AUC vs M1 (p = 0.17) |
| 2026-11-29 | llm_r3_k20_gemma4_on-m1 | val_new | 0.6014 | 0.2480 | 0.2543 | 0.3198 | 22 | gemma4:31b reranks M1's top 20, prompt n2 (+ clicks, age); −0.0030 AUC vs M1 (p = 0.12) |
| 2026-11-29 | llm_r3_k50_gemma4_on-m1 | val_new | 0.5971 | 0.2500 | 0.2553 | 0.3227 | 22 | gemma4:31b reranks M1's top 50, prompt n2 (+ clicks, age); −0.0074 AUC vs M1 (p = 0.067) |
| 2026-11-29 | m1_cum_ctr | val_new_halfB | 0.6184 | 0.2521 | 0.2602 | 0.3232 | 22 | M1 on half B |
| 2026-11-29 | llm_r2_k10_mimo-v2.6-pro_on-m1_fusion | val_new_halfB | 0.5931 | 0.2395 | 0.2464 | 0.3115 | 22 | MiMo V2.6 Pro n1 (text only) K = 10, fusion with M1 (w on half A); −0.0253 AUC vs M1 (p = 0.0011) |
| 2026-11-29 | llm_r2_k20_mimo-v2.6-pro_on-m1_fusion | val_new_halfB | 0.5947 | 0.2449 | 0.2502 | 0.3126 | 22 | MiMo V2.6 Pro n1 (text only) K = 20, fusion with M1 (w on half A); −0.0237 AUC vs M1 (p = 0.0014) |
| 2026-11-29 | llm_r2_k50_mimo-v2.6-pro_on-m1_fusion | val_new_halfB | 0.6121 | 0.2516 | 0.2623 | 0.3204 | 22 | MiMo V2.6 Pro n1 (text only) K = 50, fusion with M1 (w on half A); −0.0063 AUC vs M1 (p = 0.22) |
| 2026-11-29 | llm_r3_k10_mimo-v2.6-pro_on-m1_fusion | val_new_halfB | 0.6116 | 0.2522 | 0.2583 | 0.3211 | 22 | MiMo V2.6 Pro n2 (+ clicks, age) K = 10, fusion with M1 (w on half A); −0.0068 AUC vs M1 (p = 0.12) |
| 2026-11-29 | llm_r3_k20_mimo-v2.6-pro_on-m1_fusion | val_new_halfB | 0.6195 | 0.2521 | 0.2622 | 0.3226 | 22 | MiMo V2.6 Pro n2 (+ clicks, age) K = 20, fusion with M1 (w on half A); +0.0011 AUC vs M1 (p = 0.93) |
| 2026-11-29 | llm_r3_k50_mimo-v2.6-pro_on-m1_fusion | val_new_halfB | 0.6174 | 0.2512 | 0.2568 | 0.3223 | 22 | MiMo V2.6 Pro n2 (+ clicks, age) K = 50, fusion with M1 (w on half A); −0.0010 AUC vs M1 (p = 0.54) |
| 2026-11-29 | llm_r3_k10_on-m1_fusion | val_new_halfB | 0.6110 | 0.2514 | 0.2559 | 0.3203 | 22 | DeepSeek V4.1 Flash n2 (+ clicks, age) K = 10, fusion with M1 (w on half A); −0.0074 AUC vs M1 (p = 0.45) |
| 2026-11-29 | llm_r3_k20_on-m1_fusion | val_new_halfB | 0.6149 | 0.2524 | 0.2644 | 0.3224 | 22 | DeepSeek V4.1 Flash n2 (+ clicks, age) K = 20, fusion with M1 (w on half A); −0.0035 AUC vs M1 (p = 0.66) |
| 2026-11-29 | llm_r3_k50_on-m1_fusion | val_new_halfB | 0.6127 | 0.2524 | 0.2628 | 0.3253 | 22 | DeepSeek V4.1 Flash n2 (+ clicks, age) K = 50, fusion with M1 (w on half A); −0.0057 AUC vs M1 (p = 0.37) |
| 2026-11-29 | llm_r3_k10_gemma4_on-m1_fusion | val_new_halfB | 0.6125 | 0.2501 | 0.2559 | 0.3194 | 22 | gemma4:31b n2 (+ clicks, age) K = 10, fusion with M1 (w on half A); −0.0059 AUC vs M1 (p = 0.058) |
| 2026-11-29 | llm_r3_k20_gemma4_on-m1_fusion | val_new_halfB | 0.6117 | 0.2513 | 0.2564 | 0.3212 | 22 | gemma4:31b n2 (+ clicks, age) K = 20, fusion with M1 (w on half A); −0.0067 AUC vs M1 (p = 0.11) |
| 2026-11-29 | llm_r3_k50_gemma4_on-m1_fusion | val_new_halfB | 0.6126 | 0.2520 | 0.2578 | 0.3235 | 22 | gemma4:31b n2 (+ clicks, age) K = 50, fusion with M1 (w on half A); −0.0058 AUC vs M1 (p = 0.6) |
| 2026-11-30 | llm_c0_k10_mimo-v2.6-pro | val_llm | 0.6587 | 0.3067 | 0.3316 | 0.3951 | 22 | MiMo reranks M9's top 10, prompt cleaned r3 (abbreviation-aware sentence, no rate below 20 showings); vs r3 −0.0019 AUC (p = 0.57); vs M9 −0.0015 AUC (p = 0.4) |
| 2026-11-30 | llm_c0_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6713 | 0.3189 | 0.3462 | 0.4059 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0035 AUC (p = 0.046) |
| 2026-11-30 | llm_c0+ent_k10_mimo-v2.6-pro | val_llm | 0.6605 | 0.3067 | 0.3331 | 0.3949 | 22 | MiMo reranks M9's top 10, prompt c0 + Wikidata entity names; vs c0 +0.0019 AUC (p = 0.41); vs M9 +0.0003 AUC (p = 0.61) |
| 2026-11-30 | llm_c0+ent_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6692 | 0.3151 | 0.3472 | 0.4031 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0014 AUC (p = 0.38) |
| 2026-11-30 | llm_c0+abs_k10_mimo-v2.6-pro | val_llm | 0.6604 | 0.3090 | 0.3321 | 0.3967 | 22 | MiMo reranks M9's top 10, prompt c0 + full abstracts (up to 150 words); vs c0 +0.0018 AUC (p = 0.56); vs M9 +0.0002 AUC (p = 0.48) |
| 2026-11-30 | llm_c0+abs_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6719 | 0.3163 | 0.3460 | 0.4042 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0041 AUC (p = 0.28) |
| 2026-11-30 | llm_c0+log_k10_mimo-v2.6-pro | val_llm | 0.6641 | 0.3191 | 0.3430 | 0.4046 | 22 | MiMo reranks M9's top 10, prompt c0 + the reader's in-week clicks with times (at most 20); vs c0 +0.0054 AUC (p = 0.12); vs M9 +0.0039 AUC (p = 0.9) |
| 2026-11-30 | llm_c0+log_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6754 | 0.3283 | 0.3611 | 0.4139 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0076 AUC (p = 0.02) |
| 2026-11-30 | llm_c0+ent+abs+log_k10_mimo-v2.6-pro | val_llm | 0.6634 | 0.3179 | 0.3424 | 0.4038 | 22 | MiMo reranks M9's top 10, prompt c0 + entities + full abstracts + in-week clicks; vs c0+log −0.0008 AUC (p = 0.83); vs M9 +0.0031 AUC (p = 0.65) |
| 2026-11-30 | llm_c0+ent+abs+log_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6746 | 0.3247 | 0.3541 | 0.4109 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0068 AUC (p = 0.0013) |
| 2026-11-30 | llm_r3+log_k10_mimo-v2.6-pro | val_llm | 0.6659 | 0.3185 | 0.3438 | 0.4042 | 22 | MiMo reranks M9's top 10, prompt r3 + the reader's in-week clicks with times; vs r3 +0.0053 AUC (p = 0.025); vs M9 +0.0056 AUC (p = 0.28) |
| 2026-11-30 | llm_r3+log_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6740 | 0.3247 | 0.3556 | 0.4107 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0062 AUC (p = 0.067) |
| 2026-11-30 | ctl_inweek_cos_mean_k10 | val_llm | 0.6432 | 0.2977 | 0.3151 | 0.3868 | 22 | control without an LLM: M9's top 10 sorted by cos_mean to the reader's in-week clicks |
| 2026-11-30 | ctl_inweek_cos_max_k10 | val_llm | 0.6408 | 0.2969 | 0.3140 | 0.3860 | 22 | control without an LLM: M9's top 10 sorted by cos_max to the reader's in-week clicks |
| 2026-11-30 | ctl_inweek_cat_k10 | val_llm | 0.6533 | 0.3055 | 0.3283 | 0.3936 | 22 | control without an LLM: M9's top 10 sorted by cat to the reader's in-week clicks |
| 2026-11-30 | ctl_inweek_sub_k10 | val_llm | 0.6596 | 0.3130 | 0.3367 | 0.3997 | 22 | control without an LLM: M9's top 10 sorted by sub to the reader's in-week clicks |
| 2026-11-30 | ctl_inweek_k10_fusion | val_llm_halfB | 0.6683 | 0.3214 | 0.3435 | 0.4076 | 22 | control fusion with M9 (cos_mean, w = 0.3, both chosen on half A); vs M9 +0.0005 AUC (p = 0.58); c0+log fusion minus this +0.0071 AUC (p = 0.0095) |
| 2026-11-30 | ctl_inweek_cos_mean_k10_fusion | val_llm_halfB | 0.6683 | 0.3214 | 0.3435 | 0.4076 | 22 | for the record: control fusion with cos_mean at its best half-A weight; vs M9 +0.0005 AUC (p = 0.58) |
| 2026-11-30 | ctl_inweek_cos_max_k10_fusion | val_llm_halfB | 0.6678 | 0.3209 | 0.3445 | 0.4068 | 22 | for the record: control fusion with cos_max at its best half-A weight; vs M9 −0.0000 AUC (p = 0.84) |
| 2026-11-30 | ctl_inweek_cat_k10_fusion | val_llm_halfB | 0.6673 | 0.3147 | 0.3405 | 0.4021 | 22 | for the record: control fusion with cat at its best half-A weight; vs M9 −0.0005 AUC (p = 0.54) |
| 2026-11-30 | ctl_inweek_sub_k10_fusion | val_llm_halfB | 0.6656 | 0.3183 | 0.3429 | 0.4053 | 22 | for the record: control fusion with sub at its best half-A weight; vs M9 −0.0022 AUC (p = 0.12) |
| 2026-11-30 | llm_r3+log+h50_k10_mimo-v2.6-pro | val_llm | 0.6658 | 0.3174 | 0.3429 | 0.4034 | 22 | MiMo reranks M9's top 10, prompt r3 + in-week clicks + the last 50 history articles; vs r3+log −0.0001 AUC (p = 0.75); vs M9 +0.0056 AUC (p = 0.16) |
| 2026-11-30 | llm_r3+log+h50_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6735 | 0.3278 | 0.3577 | 0.4132 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0057 AUC (p = 0.068); vs r3+log fusion −0.0005 AUC (p = 0.45) |
| 2026-11-30 | llm_r3+log+prof_k10_mimo-v2.6-pro | val_llm | 0.6667 | 0.3193 | 0.3455 | 0.4049 | 22 | MiMo reranks M9's top 10, prompt r3 + in-week clicks + a topic profile of the whole history; vs r3+log +0.0008 AUC (p = 0.62); vs M9 +0.0065 AUC (p = 0.41) |
| 2026-11-30 | llm_r3+log+prof_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6750 | 0.3247 | 0.3549 | 0.4107 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0072 AUC (p = 0.07); vs r3+log fusion +0.0010 AUC (p = 0.73) |
| 2026-11-30 | llm_r3+log+sc_k10_mimo-v2.6-pro | val_llm | 0.6646 | 0.3201 | 0.3452 | 0.4054 | 22 | MiMo reranks M9's top 10, prompt r3+log with a 0-10 score per candidate, ordered by the ranking; vs r3+log −0.0013 AUC (p = 0.83); vs M9 +0.0044 AUC (p = 0.21) |
| 2026-11-30 | llm_r3+log+sc_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6693 | 0.3259 | 0.3553 | 0.4117 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0015 AUC (p = 0.17); vs r3+log fusion −0.0047 AUC (p = 0.9) |
| 2026-11-30 | llm_r3+log+sc_k10_mimo-v2.6-pro_sc | val_llm | 0.6658 | 0.3214 | 0.3476 | 0.4068 | 22 | MiMo reranks M9's top 10, prompt r3+log with a 0-10 score per candidate, ordered by the scores (ties in M9's order); vs r3+log −0.0000 AUC (p = 0.26); vs M9 +0.0056 AUC (p = 0.17) |
| 2026-11-30 | llm_r3+log+sc_k10_mimo-v2.6-pro_sc_fusion | val_llm_halfB | 0.6704 | 0.3272 | 0.3551 | 0.4127 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0026 AUC (p = 0.1); vs r3+log fusion −0.0036 AUC (p = 0.72) |
| 2026-12-01 | llm_r3+log+m9o_k10_mimo-v2.6-pro | val_llm | 0.6685 | 0.3232 | 0.3498 | 0.4082 | 22 | MiMo reranks M9's top 10, prompt r3+log with the candidates in M9's order (unshuffled, stated in the prompt); vs r3+log +0.0026 AUC (p = 0.35); vs M9 +0.0083 AUC (p = 0.14) |
| 2026-12-01 | llm_r3+log+m9o_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6696 | 0.3219 | 0.3491 | 0.4086 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0018 AUC (p = 0.53); vs r3+log fusion −0.0044 AUC (p = 0.27) |
| 2026-12-01 | llm_r3+log+ex_k10_mimo-v2.6-pro | val_llm | 0.6623 | 0.3156 | 0.3412 | 0.4019 | 22 | MiMo reranks M9's top 10, prompt r3+log with four Nov 13 impressions of other readers as examples; vs r3+log −0.0035 AUC (p = 0.56); vs M9 +0.0021 AUC (p = 0.36) |
| 2026-12-01 | llm_r3+log+ex_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6675 | 0.3198 | 0.3489 | 0.4064 | 22 | fusion with M9, w chosen on half A; vs M9 −0.0003 AUC (p = 0.24); vs r3+log fusion −0.0065 AUC (p = 0.5) |
| 2026-12-01 | llm_r3+log+td_k10_mimo-v2.6-pro | val_llm | 0.6658 | 0.3169 | 0.3406 | 0.4028 | 22 | MiMo reranks M9's top 10, prompt r3+log with the weekday, date and clock time of the impression; vs r3+log −0.0000 AUC (p = 0.39); vs M9 +0.0056 AUC (p = 0.49) |
| 2026-12-01 | llm_r3+log+td_k10_mimo-v2.6-pro_fusion | val_llm_halfB | 0.6749 | 0.3272 | 0.3552 | 0.4125 | 22 | fusion with M9, w chosen on half A; vs M9 +0.0071 AUC (p = 0.14); vs r3+log fusion +0.0009 AUC (p = 0.8) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_cat_sid_fresh | val | 0.6927 | 0.3247 | 0.3534 | 0.4142 | 23 | S2: (c) cat + residual semantic-ID tokens (3 x 256); model seed 42, ID seed 42; epoch 2 of 3 |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_sid_fresh | val | 0.6881 | 0.3233 | 0.3525 | 0.4126 | 23 | S2: (b) residual semantic-ID tokens in place of cat; model seed 42, ID seed 42; epoch 2 of 3 |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_cat_rnd_fresh | val | 0.6900 | 0.3210 | 0.3497 | 0.4106 | 23 | S2: (d) cat + random ID tokens (control); model seed 42, ID seed 42; epoch 3 of 3 |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_cat_flat_fresh | val | 0.6960 | 0.3298 | 0.3600 | 0.4205 | 23 | S2: (e) cat + flat k-means tokens (64/256/1024); model seed 42, ID seed 42; epoch 2 of 3 |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_cat_sid_fresh_seed1 | val | 0.6920 | 0.3234 | 0.3521 | 0.4131 | 23 | S2: (c) cat + residual semantic-ID tokens (3 x 256); model seed 1, ID seed 43; epoch 3 of 3 |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_sid_fresh_seed1 | val | 0.6885 | 0.3231 | 0.3522 | 0.4127 | 23 | S2: (b) residual semantic-ID tokens in place of cat; model seed 1, ID seed 43; epoch 3 of 3 |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_cat_rnd_fresh_seed1 | val | 0.6963 | 0.3245 | 0.3536 | 0.4145 | 23 | S2: (d) cat + random ID tokens (control); model seed 1, ID seed 43; epoch 3 of 3 |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_cat_flat_fresh_seed1 | val | 0.6980 | 0.3307 | 0.3610 | 0.4212 | 23 | S2: (e) cat + flat k-means tokens (64/256/1024); model seed 1, ID seed 43; epoch 3 of 3 |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_cat_sid_fresh_seed2 | val | 0.6908 | 0.3240 | 0.3533 | 0.4148 | 23 | S2: (c) cat + residual semantic-ID tokens (3 x 256); model seed 2, ID seed 44; epoch 3 of 3; not kept (doc 23 section 9) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_sid_fresh_seed2 | val | 0.6876 | 0.3211 | 0.3493 | 0.4106 | 23 | S2: (b) residual semantic-ID tokens in place of cat; model seed 2, ID seed 44; epoch 3 of 3; not kept (doc 23 section 9) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_cat_rnd_fresh_seed2 | val | 0.6919 | 0.3218 | 0.3507 | 0.4117 | 23 | S2: (d) cat + random ID tokens (control); model seed 2, ID seed 44; epoch 3 of 3; not kept (doc 23 section 9) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_cat_flat_fresh_seed2 | val | 0.6957 | 0.3287 | 0.3586 | 0.4194 | 23 | S2: (e) cat + flat k-means tokens (64/256/1024); model seed 2, ID seed 44; epoch 3 of 3; not kept (doc 23 section 9) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_sidonly_fresh | val | 0.6758 | 0.3122 | 0.3380 | 0.3985 | 23 | plan A: (g) residual semantic-ID tokens only (3 x 256), no MiniLM vector; model seed 42, ID seed 42; epoch 3 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_flatonly_fresh | val | 0.6796 | 0.3194 | 0.3461 | 0.4069 | 23 | plan A: (h) flat k-means tokens only (64/256/1024), no MiniLM vector; model seed 42, ID seed 42; epoch 3 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_catonly_fresh | val | 0.6766 | 0.3125 | 0.3369 | 0.3979 | 23 | plan A: (i) category and subcategory tokens only, no MiniLM vector; model seed 42; epoch 3 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_rndonly_fresh | val | 0.5935 | 0.2556 | 0.2655 | 0.3254 | 23 | plan A: (j) random ID tokens only (3 x 256), no MiniLM vector (control); model seed 42, ID seed 42; epoch 1 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_fresh_seed1 | val | 0.6849 | 0.3203 | 0.3488 | 0.4091 | 23 | plan A: (f) MiniLM vector only (as doc 16 pop_pos_neg8_cscale_fresh); model seed 1; epoch 3 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_sidonly_fresh_seed1 | val | 0.6724 | 0.3087 | 0.3333 | 0.3951 | 23 | plan A: (g) residual semantic-ID tokens only (3 x 256), no MiniLM vector; model seed 1, ID seed 43; epoch 3 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_flatonly_fresh_seed1 | val | 0.6748 | 0.3149 | 0.3405 | 0.4015 | 23 | plan A: (h) flat k-means tokens only (64/256/1024), no MiniLM vector; model seed 1, ID seed 43; epoch 3 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_catonly_fresh_seed1 | val | 0.6758 | 0.3113 | 0.3355 | 0.3969 | 23 | plan A: (i) category and subcategory tokens only, no MiniLM vector; model seed 1; epoch 2 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_rndonly_fresh_seed1 | val | 0.6036 | 0.2559 | 0.2643 | 0.3278 | 23 | plan A: (j) random ID tokens only (3 x 256), no MiniLM vector (control); model seed 1, ID seed 43; epoch 1 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_fresh_seed2 | val | 0.6850 | 0.3206 | 0.3481 | 0.4086 | 23 | plan A: (f) MiniLM vector only (as doc 16 pop_pos_neg8_cscale_fresh); model seed 2; epoch 3 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_sidonly_fresh_seed2 | val | 0.6740 | 0.3080 | 0.3336 | 0.3952 | 23 | plan A: (g) residual semantic-ID tokens only (3 x 256), no MiniLM vector; model seed 2, ID seed 44; epoch 3 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_flatonly_fresh_seed2 | val | 0.6713 | 0.3148 | 0.3397 | 0.4011 | 23 | plan A: (h) flat k-means tokens only (64/256/1024), no MiniLM vector; model seed 2, ID seed 44; epoch 3 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_catonly_fresh_seed2 | val | 0.6774 | 0.3123 | 0.3363 | 0.3977 | 23 | plan A: (i) category and subcategory tokens only, no MiniLM vector; model seed 2; epoch 3 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | nrms_user_pop_pos_neg8_cscale_rndonly_fresh_seed2 | val | 0.5943 | 0.2455 | 0.2561 | 0.3181 | 23 | plan A: (j) random ID tokens only (3 x 256), no MiniLM vector (control); model seed 2, ID seed 44; epoch 2 of 3; descriptive, not a candidate (doc 23 section 14) |
| 2026-12-01 | S5_M9_group0_P | final | 0.6971 | 0.3470 | 0.3852 | 0.4466 | 23 | S5 (frozen pre-registration, commit 6af77da): M9 with its empty-history scores replaced by the 20-nearest-vector prior P (untested overall); empty histories P 0.6226 vs M1 0.6233, M9 0.6201; H1 P−M1 −0.0007 (p = 0.14) not confirmed; H2 P−M9 +0.0025 (p = 0.37) not confirmed |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_fresh | val | 0.6878 | 0.3237 | 0.3497 | 0.4122 | 23 | both design: (k) cat + learned article vector (32, starts at 0); model seed 42; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_pref_fresh | val | 0.6903 | 0.3251 | 0.3518 | 0.4141 | 23 | both design: (l) cat + article vector + residual-code prefix vectors (1, 2, 3 tokens, summed); model seed 42, ID seed 42; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_rndpref_fresh | val | 0.6865 | 0.3232 | 0.3484 | 0.4109 | 23 | both design: (m) cat + article vector + random-code prefix vectors (control); model seed 42, ID seed 42; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_pref_fresh | val | 0.6873 | 0.3225 | 0.3495 | 0.4114 | 23 | both design: (n) cat + residual-code prefix vectors only; model seed 42, ID seed 42; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_flatsum_fresh | val | 0.6949 | 0.3290 | 0.3563 | 0.4183 | 23 | both design: (o) cat + article vector + flat k-means vectors (64/256/1024, summed); model seed 42, ID seed 42; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_fresh_seed1 | val | 0.6867 | 0.3222 | 0.3485 | 0.4103 | 23 | both design: (k) cat + learned article vector (32, starts at 0); model seed 1; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_pref_fresh_seed1 | val | 0.6881 | 0.3256 | 0.3527 | 0.4145 | 23 | both design: (l) cat + article vector + residual-code prefix vectors (1, 2, 3 tokens, summed); model seed 1, ID seed 43; epoch 2 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_rndpref_fresh_seed1 | val | 0.6850 | 0.3208 | 0.3459 | 0.4079 | 23 | both design: (m) cat + article vector + random-code prefix vectors (control); model seed 1, ID seed 43; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_pref_fresh_seed1 | val | 0.6948 | 0.3311 | 0.3599 | 0.4204 | 23 | both design: (n) cat + residual-code prefix vectors only; model seed 1, ID seed 43; epoch 2 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_flatsum_fresh_seed1 | val | 0.6927 | 0.3297 | 0.3580 | 0.4189 | 23 | both design: (o) cat + article vector + flat k-means vectors (64/256/1024, summed); model seed 1, ID seed 43; epoch 2 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_fresh_seed2 | val | 0.6777 | 0.3191 | 0.3440 | 0.4064 | 23 | both design: (k) cat + learned article vector (32, starts at 0); model seed 2; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_pref_fresh_seed2 | val | 0.6863 | 0.3211 | 0.3482 | 0.4103 | 23 | both design: (l) cat + article vector + residual-code prefix vectors (1, 2, 3 tokens, summed); model seed 2, ID seed 44; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_rndpref_fresh_seed2 | val | 0.6823 | 0.3182 | 0.3437 | 0.4064 | 23 | both design: (m) cat + article vector + random-code prefix vectors (control); model seed 2, ID seed 44; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_pref_fresh_seed2 | val | 0.6892 | 0.3215 | 0.3493 | 0.4113 | 23 | both design: (n) cat + residual-code prefix vectors only; model seed 2, ID seed 44; epoch 1 of 3; not kept (doc 23 section 17) |
| 2026-12-02 | nrms_user_pop_pos_neg8_cscale_cat_art_flatsum_fresh_seed2 | val | 0.6908 | 0.3235 | 0.3505 | 0.4128 | 23 | both design: (o) cat + article vector + flat k-means vectors (64/256/1024, summed); model seed 2, ID seed 44; epoch 1 of 3; not kept (doc 23 section 17) |

**Internal validation (Nov 14, 431,517 impressions; scikit-learn nDCG, not `mind_eval`; not comparable with the table above):**

| Run | nDCG@5 | nDCG@10 | File |
|---|---|---|---|
| news_mlp_3feat | 0.2811 | 0.3411 | `output/news/news_mlp_3feat_internal_val.json` |
| lgbm_minilm_5feat | 0.3250 | 0.3832 | `output/news/lgbm_minilm_5feat_internal_val.json` |
