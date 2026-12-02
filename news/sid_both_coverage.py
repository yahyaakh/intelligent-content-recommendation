"""news/sid_both_coverage.py. Doc 23 section 16 (planning, before any run): how many Nov 14 candidates would have a trained article vector or a
trained semantic-ID prefix, if training sees Nov 9-13 (candidates and histories). Val labels used only for the share
of clicked slots, as doc 23 section 3B."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'news')
import mind_eval as me, news_protocol as npr
tr = me.load_impressions('train'); vm = npr.val_mask(tr)
fit = npr.subset(tr, ~vm, 'fit'); val = npr.subset(tr, vm, 'val')
size = int(max(tr.candidates.max(), tr.history.max())) + 1
seen = np.zeros(size, bool); seen[fit.candidates] = True; seen[fit.history] = True
seen_c = np.zeros(size, bool); seen_c[fit.candidates] = True
c, y = val.candidates, val.labels.astype(bool)
rows = [{'what': 'article in a Nov 9-13 impression (candidate or history)', 'slots': seen[c].mean(), 'clicked slots': seen[c][y].mean()},
        {'what': 'article a Nov 9-13 candidate', 'slots': seen_c[c].mean(), 'clicked slots': seen_c[c][y].mean()}]
for kind in ('res', 'rnd'):
    for s in (42, 43, 44):
        z = np.load(f'output/news/semantic_ids/{kind}_seed{s}.npz'); ids, codes = z['ids'], z['codes']
        for L in (1, 2, 3):
            key = pd.factorize(pd.Series(list(map(tuple, codes[:, :L]))))[0]
            pref = np.full(size, -1); ok = ids < size; pref[ids[ok]] = key[ok]
            seen_pref = np.zeros(key.max() + 1, bool); seen_pref[pref[seen & (pref >= 0)]] = True
            has = (pref[c] >= 0) & seen_pref[np.maximum(pref[c], 0)]
            rows.append({'what': f'{kind} prefix of {L} token(s) seen in training, ID seed {s}', 'slots': has.mean(), 'clicked slots': has[y].mean()})
            new = ~seen[c]
            rows.append({'what': f'  same, among never-trained candidate articles, ID seed {s}', 'slots': has[new].mean(), 'clicked slots': has[new & y].mean() if (new & y).any() else np.nan})
t = pd.DataFrame(rows); t.to_csv('output/news/analysis/sid/both_coverage.csv', index=False)
pd.set_option('display.width', 200); print(t.to_string(index=False, float_format='%.4f'))

# ---- second planning step (run separately on 2026-12-02; output both_seed_spread.log): seed spread of the slot AUC
# of clicked never-trained articles in the existing S2 runs, to set the margin of the secondary readout of section 16.
#
# from sid_analysis import slot_auc
# from sid_tokens_compare import folder
# fit = npr.subset(tr, ~vm, 'fit'); seen as above; lab = val.labels.astype(np.int8)
# imp = np.repeat(np.arange(val.n_impressions), val.sizes); cn = (~seen[val.candidates])[lab == 1]
# for v in [cat_fresh, cat_sid_fresh, cat_rnd_fresh, cat_flat_fresh]:
#     per seed 42/1/2: np.nanmean(slot_auc(imp, scores_val, lab, all slots)[cn])
