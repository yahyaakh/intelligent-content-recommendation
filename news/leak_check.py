'''
Leak check for the user-split stack (doc 18, section 1). Was the 0.7461 AUC of l2_mlp_list a leak?

The suspected channel: level 2 was trained on Nov 14 labels of other users (5 folds by user) and tested on the
remaining users of the same day. Folds split users, not articles, so the stacker can learn which articles were
clicked on Nov 14 itself. A model applied to Nov 15 cannot know that.

Two tests, both on Nov 14 (val):

  ctr        Same-day article click rates used directly as the score (no model):
               leak_ctr_otherfolds   click rate of the article on Nov 14 among the users of the other 4 folds,
                                     whole day (what the user-split stacker could learn)
               leak_ctr_earlier      click rate of the article on Nov 14 in impressions strictly before this one
                                     (any user; what a live system could know)
             Smoothing as doc 03: (clicks + m p) / (shows + m), m = 10, p = Nov 14 click rate of the rows used.

  mlp <set> <protocol>
             The listwise MLP stacker of stack_level2.py (same settings), on a subset of its inputs:
               article     z_pop, log_impression_size, cum_ctr, age_hours, category   (no user information)
               noarticle   the 17 inputs minus cum_ctr, age_hours, category
             protocol:
               userfold    trained on Nov 14, 5 folds by user (the folds of the leaky run), out of fold
               day         trained on Nov 13 (level-1 models fit on Nov 9-12, as stack_day.py), tested on Nov 14
             The full 17-input versions of both protocols already exist (l2_mlp_list, sd_l2_mlp_list).

Command line (repository root):
    python news/leak_check.py ctr
    python news/leak_check.py mlp <article|noarticle> <userfold|day>

Output: output/news/leak_check/; results via mind_eval (split val) as leak_ctr_* and leak_mlp_<set>_<protocol>.
'''
import json
import sys
import time

import numpy as np
import pandas as pd

import mind_eval as me
import news_protocol as npr
import stack_level2 as s2
import stack_day as sd
from hybrid_e import group_means

OUT = me.ROOT / "output" / "news" / "leak_check"
M_SMOOTH = 10
SEED = 42
SETS = {"article": ["z_pop", "log_impression_size", "cum_ctr", "age_hours", "category"],
        "noarticle": [n for n in s2.INPUTS if n not in ("cum_ctr", "age_hours", "category")]}
assert s2.INPUTS == sd.L2_INPUTS


def smoothed(clicks, shows, p):
    return (clicks + M_SMOOTH * p) / (shows + M_SMOOTH)


def evaluate(data, scores, name, notes, folder):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{name}.npy", scores.astype(np.float32))
    res = me.evaluate(data, scores, name=name, notes=notes)
    print(group_means(data, scores).round(4), flush=True)
    for other in ("single_cum_ctr", "nrms_catfresh_seedavg3"):
        for metric in ("AUC", "nDCG@10"):
            npr.compare("val", name, other, metric).to_csv(
                folder / f"{name}_vs_{other}_{metric.replace('@', '')}.csv", index=False)
    return res


# ---------------------------------------------------------------------------------------------------- test 1
def run_ctr():
    val, _ = s2.load_val()
    fold = np.load(s2.L2 / "fold_imp.npy")
    art, art_idx = np.unique(val.candidates, return_inverse=True)
    y = val.labels.astype(np.int64)
    fold_row = np.repeat(fold, val.sizes).astype(np.int64)
    n_art, n_fold = len(art), s2.N_FOLDS
    folder = OUT / "ctr"
    info = {}

    # other folds, whole day
    shows_f = np.bincount(fold_row * n_art + art_idx, minlength=n_fold * n_art).reshape(n_fold, n_art)
    clicks_f = np.bincount(fold_row * n_art + art_idx, weights=y, minlength=n_fold * n_art).reshape(n_fold, n_art)
    shows_o = shows_f.sum(axis=0)[None, :] - shows_f
    clicks_o = clicks_f.sum(axis=0)[None, :] - clicks_f
    p_o = clicks_o.sum(axis=1) / shows_o.sum(axis=1)
    score = smoothed(clicks_o[fold_row, art_idx], shows_o[fold_row, art_idx], p_o[fold_row])
    seen = shows_o[fold_row, art_idx] > 0
    info["otherfolds_candidate_share_seen"] = float(seen.mean())
    info["otherfolds_median_shows"] = float(np.median(shows_o[fold_row, art_idx]))
    evaluate(val, score, "leak_ctr_otherfolds",
             "leak check (doc 18): same-day click rate of the article among the other 4 user folds, Nov 14, "
             "whole day", folder)

    # strictly earlier impressions of the same day, any user
    t = np.repeat(val.times.astype(np.int64), val.sizes)
    frame = pd.DataFrame({"a": art_idx, "t": t, "y": y})
    per = frame.groupby(["a", "t"], sort=True)["y"].agg(["size", "sum"]).reset_index()
    per["shows_before"] = per.groupby("a")["size"].cumsum() - per["size"]
    per["clicks_before"] = per.groupby("a")["sum"].cumsum() - per["sum"]
    m = frame.merge(per[["a", "t", "shows_before", "clicks_before"]], on=["a", "t"], how="left", sort=False)
    assert len(m) == len(frame)
    p = float(y.mean())
    score = smoothed(m["clicks_before"].to_numpy(float), m["shows_before"].to_numpy(float), p)
    info["earlier_candidate_share_seen"] = float((m["shows_before"].to_numpy() > 0).mean())
    info["earlier_median_shows"] = float(np.median(m["shows_before"].to_numpy()))
    info["earlier_p"] = p
    evaluate(val, score, "leak_ctr_earlier",
             "leak check (doc 18): click rate of the article on Nov 14 in strictly earlier impressions (any user)",
             folder)
    (folder / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


# ---------------------------------------------------------------------------------------------------- test 2
def prep(X, names):
    """inputs -> (numeric float32 matrix, category int64), with log cum_ctr and log1p age as stack_level2."""
    num = [n for n in names if n != "category"]
    Z = np.column_stack([X[:, s2.INPUTS.index(n)] for n in num]).astype(np.float32)
    if "cum_ctr" in num:
        Z[:, num.index("cum_ctr")] = np.log(Z[:, num.index("cum_ctr")])
    if "age_hours" in num:
        Z[:, num.index("age_hours")] = np.log1p(Z[:, num.index("age_hours")])
    C = (X[:, s2.INPUTS.index("category")].astype(np.int64) if "category" in names
         else np.zeros(len(X), dtype=np.int64))
    return Z, C


def fit_score(data, Z, C, tr_cl, st_cl, seed, Zt, Ct):
    """Listwise MLP of stack_level2.mlp_oof, trained on click rows tr_cl of data; returns the scores of every row of
    (Zt, Ct)."""
    net, mean, sd_, history = fit_listwise(data, Z, C, tr_cl, st_cl, seed, int(max(C.max(), Ct.max())) + 1)
    return predict_listwise(net, mean, sd_, Zt, Ct), history


def predict_listwise(net, mean, sd_, Zt, Ct):
    import torch
    dev = next(net.parameters()).device
    out = np.empty(len(Zt), dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for a in range(0, len(Zt), 1_000_000):
            z = torch.from_numpy(((Zt[a:a + 1_000_000] - mean) / sd_).astype(np.float32))
            out[a:a + 1_000_000] = net(z.to(dev), torch.from_numpy(Ct[a:a + 1_000_000]).to(dev)).cpu().numpy()
    return out


def fit_listwise(data, Z, C, tr_cl, st_cl, seed, n_cat, make_net=None):
    """Listwise MLP of stack_level2.mlp_oof (128-64, dropout 0.1, 8 negatives, batch 4096, Adam 0.001, at most 20
    epochs, stop after 2 epochs without a better early-stopping loss), trained on click rows tr_cl of data.
    Returns the net (best epoch), the input mean and sd, and the early-stopping history."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    NEG, BATCH = 8, 4096
    labels, starts, sizes = data.labels, data.offsets[:-1], data.sizes
    imp_of_row = np.repeat(np.arange(data.n_impressions), sizes)
    tr_imp = np.zeros(data.n_impressions, dtype=bool)
    tr_imp[imp_of_row[tr_cl]] = True
    tr_rows = np.flatnonzero(tr_imp[imp_of_row])
    mean, sd_ = Z[tr_rows].mean(axis=0), Z[tr_rows].std(axis=0) + 1e-6
    Zs = torch.from_numpy((Z - mean) / sd_)
    Cs = torch.from_numpy(C)

    class Net(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.cat = nn.Embedding(n_cat, 8)
            self.body = nn.Sequential(nn.Linear(d + 8, 128), nn.ReLU(), nn.Dropout(0.1),
                                      nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, z, c):
            return self.body(torch.cat([z, self.cat(c)], dim=-1)).squeeze(-1)

    def batch(cl, r):
        imp = imp_of_row[cl]
        a, size = starts[imp], sizes[imp]
        negs = a[:, None] + (r.random((len(cl), NEG)) * size[:, None]).astype(np.int64)
        rows = np.concatenate([cl[:, None], negs], axis=1)
        mask = np.zeros(rows.shape, dtype=bool)
        mask[:, 1:] = labels[negs] == 1
        return rows, mask

    net = (make_net(Z.shape[1]) if make_net is not None else Net(Z.shape[1])).to(dev)   # make_net: another net
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    def loss_of(rows, mask):
        r = torch.from_numpy(rows)
        logits = net(Zs[r].to(dev), Cs[r].to(dev)).masked_fill(torch.from_numpy(mask).to(dev), float("-inf"))
        return F.cross_entropy(logits, torch.zeros(len(rows), dtype=torch.long, device=dev))

    st_rows, st_mask = batch(st_cl, np.random.default_rng(0))
    best, best_state, bad, history = np.inf, None, 0, []
    for _ in range(20):
        net.train()
        order = rng.permutation(tr_cl)
        for a in range(0, len(order), BATCH):
            loss = loss_of(*batch(order[a:a + BATCH], rng))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            sl = sum(loss_of(st_rows[a:a + 50_000], st_mask[a:a + 50_000]).item() * len(st_rows[a:a + 50_000])
                     for a in range(0, len(st_rows), 50_000)) / len(st_rows)
        history.append(round(sl, 5))
        if sl < best - 1e-5:
            best, bad = sl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad == 2:
                break
    net.load_state_dict(best_state)
    net.eval()
    del Zs
    return net, mean, sd_, {"early_stop_loss": history, "best_epoch": int(np.argmin(history)) + 1}


def run_mlp(input_set, protocol):
    name = f"leak_mlp_{input_set}_{protocol}"
    folder = OUT / name
    if (folder / "info.json").exists():
        sys.exit(f"{folder / 'info.json'} exists; not overwritten")
    start = time.time()
    names = SETS[input_set]
    info = {"inputs": names, "protocol": protocol}
    if protocol == "userfold":
        val, _ = s2.load_val()
        X = np.load(s2.L2 / "inputs_val.npy", mmap_mode="r")
        fold = np.load(s2.L2 / "fold_imp.npy")
        es = np.load(s2.L2 / "es_imp.npy")
        Z, C = prep(X, names)
        del X
        imp_of_row = np.repeat(np.arange(val.n_impressions), val.sizes)
        clicks = np.flatnonzero(val.labels == 1)
        ci = imp_of_row[clicks]
        scores = np.empty(val.n_candidates, dtype=np.float32)
        info["folds"] = []
        for k in range(s2.N_FOLDS):
            te = np.flatnonzero(fold[imp_of_row] == k)
            s, h = fit_score(val, Z, C, clicks[(fold[ci] != k) & ~es[ci]], clicks[(fold[ci] != k) & es[ci]],
                             SEED + k, Z[te], C[te])
            scores[te] = s
            info["folds"].append(h)
            print(f"fold {k}: {h}", flush=True)
        test = val
    else:
        _, days, _ = sd.load_days()
        d13, d14 = days["d13"], days["d14"]
        Z13, C13 = prep(np.load(sd.L2D / "inputs_d13.npy", mmap_mode="r"), names)
        Z14, C14 = prep(np.load(sd.L2D / "inputs_d14.npy", mmap_mode="r"), names)
        es = sd.es_rows(d13)
        clicks = np.flatnonzero(d13.labels == 1)
        scores, h = fit_score(d13, Z13, C13, clicks[~es[clicks]], clicks[es[clicks]], SEED, Z14, C14)
        info.update(h)
        test = d14
    assert np.isfinite(scores).all()
    info["val"] = evaluate(test, scores, name,
                           f"leak check (doc 18): listwise MLP stacker, inputs {input_set}, protocol {protocol}",
                           folder)
    info["minutes"] = round((time.time() - start) / 60, 1)
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")


def check_article_inputs():
    """The article-only inputs are the same numbers in the leaky (inputs_val) and the day-split (inputs_d14) files."""
    a = np.load(s2.L2 / "inputs_val.npy", mmap_mode="r")
    b = np.load(sd.L2D / "inputs_d14.npy", mmap_mode="r")
    for n in SETS["article"]:
        j = s2.INPUTS.index(n)
        print(n, "identical" if np.allclose(a[:, j], b[:, j], atol=1e-5) else "DIFFERENT", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "ctr":
        run_ctr()
    elif mode == "check":
        check_article_inputs()
    elif mode == "mlp" and len(sys.argv) == 4 and sys.argv[2] in SETS and sys.argv[3] in ("userfold", "day"):
        run_mlp(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
