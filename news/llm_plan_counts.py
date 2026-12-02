"""Sizes for doc 22 sections 15-16: day sizes, empty-history impressions, new candidates. Output in
output/news/llm_rerank/plan_counts_2026-11-29.txt."""
import sys, numpy as np
sys.path.insert(0, "news")
import mind_eval as me, news_protocol as npr
train = me.load_impressions("train")
day = train.times.astype("datetime64[D]")
hl_all = np.diff(train.history_offsets)
ev_all = npr._evaluable(train)
for d in ["2019-11-13", "2019-11-14"]:
    m = day == np.datetime64(d)
    print(d, "impr", m.sum(), "evaluable", (m & ev_all).sum(), "empty-hist", (m & (hl_all == 0)).sum(),
          "empty-hist evaluable", (m & (hl_all == 0) & ev_all).sum(), "cand slots", train.sizes[m].sum())
# empty-history Nov 14 users with clicks in Nov 9-13 impressions
vm = npr.val_mask(train)
clicks = np.add.reduceat(train.labels.astype(np.int64), train.offsets[:-1])
users_clicked_before = set(train.users[(~vm) & (clicks > 0)])
e14 = vm & (hl_all == 0) & ev_all
share = np.mean([u in users_clicked_before for u in train.users[e14]])
print("empty-hist evaluable Nov14 with earlier train clicks:", round(share, 4))
print("mean cands empty-hist eval Nov14", train.sizes[e14].mean().round(1), "median", np.median(train.sizes[e14]))
# cold candidates in empty-hist Nov 14
vslot = np.repeat(vm, train.sizes)
shows = np.load(me.ROOT / "output/news/features/cum_shows_train.npy")
slot = np.repeat(e14, train.sizes)
lab = train.labels[slot].astype(bool); s = shows[slot]
for t in [1, 10, 100]:
    c = s < t
    print(f"shows<{t}: slot share {c.mean():.4f}, click share {lab[c].sum()/lab.sum():.4f}, ctr cold {lab[c].mean():.4f} vs warm {lab[~c].mean():.4f}")
imp_has_cold = np.add.reduceat((shows < 1).astype(int), train.offsets[:-1]) > 0
imp_click_cold = np.add.reduceat(((shows < 1) & train.labels.astype(bool)).astype(int), train.offsets[:-1]) > 0
print("empty-hist eval Nov14 impressions with >=1 new cand:", (e14 & imp_has_cold).sum(), " with a click on a new cand:", (e14 & imp_click_cold).sum())
for sp in ["dev", "test"]:
    d = me.load_impressions(sp); h = np.diff(d.history_offsets)
    print(sp, "impr", d.n_impressions, "empty-hist", (h == 0).sum())
