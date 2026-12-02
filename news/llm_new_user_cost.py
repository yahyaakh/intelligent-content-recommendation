"""Cost estimate for doc 22 section 15 (val_new): billed tokens per shown candidate, fitted on the group-0 rows of the
existing rerank caches, times the mean number shown at K = 10/20/50 over the Nov 14 empty-history impressions.
Output in output/news/llm_rerank/new_user_cost_estimate_2026-11-29.txt."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "news")
import mind_eval as me, news_protocol as npr
OUT = me.ROOT / "output/news/llm_rerank"
s = pd.read_csv(npr.PROTOCOL / "sample_val_llm.csv").set_index("impression_id")
train = me.load_impressions("train"); vm = npr.val_mask(train); hl = np.diff(train.history_offsets)
sizes = train.sizes[vm & (hl == 0)]
fits = {}
for f in ["mimo-v2.6-pro_cloud_r3_k10", "deepseek-v4.1-flash_cloud_r3_k10", "deepseek-v4.1-flash_cloud_r3_k20",
          "deepseek-v4.1-flash_cloud_r2_k10"]:
    rows = [json.loads(l) for l in open(OUT / f"{f}.jsonl", encoding="utf-8")]
    d = pd.DataFrame([{"n": len(r["shown"]), "pin": r["prompt_tokens"], "pout": r["output_tokens"],
                       "g": s.loc[r["impression_id"], "group"]} for r in rows])
    d = d[d.g.astype(str) == "0"]
    bi = np.polyfit(d.n, d.pin, 1); bo = np.polyfit(d.n, d.pout, 1)
    print(f"{f}: group-0 rows {len(d)}, mean in {d.pin.mean():.0f} out {d.pout.mean():.1f}; "
          f"in = {bi[1]:.0f} + {bi[0]:.1f}/cand, out = {bo[1]:.1f} + {bo[0]:.2f}/cand")
    fits[f] = (bi, bo)
# expected shown per impression over all empty-history Nov 14 impressions
for k in [10, 20, 50]:
    n = np.minimum(sizes, k).mean()
    print(f"K={k}: mean shown {n:.1f}")
    for f, (bi, bo) in fits.items():
        pin, pout = np.polyval(bi, n), np.polyval(bo, n)
        print(f"   {f}: in {pin:.0f} out {pout:.0f} tokens per impression")

# cost per 2,000 val_new impressions; tokens: own fit for MiMo and DeepSeek, MiMo's fit as proxy for the others;
# n1 (= r2 without history) scaled from n2 by DeepSeek's r2/r3 input ratio at the same K
PRICES = {"mimo-v2.6-pro": (0.435, 0.87), "deepseek-v4.1-flash": (0.30, 1.20), "gemma4:31b-cloud": (0.14, 0.40),
          "mimo-v2.6-flash": (0.14, 0.28), "kimi-k3.1-pro": (2.00, 10.00)}
print("\ncost per 2,000 impressions (n2 / n1), $")
total = {}
for k in [10, 20, 50]:
    n = np.minimum(sizes, k).mean()
    ratio = np.polyval(fits["deepseek-v4.1-flash_cloud_r2_k10"][0], n) / np.polyval(fits["deepseek-v4.1-flash_cloud_r3_k20"][0], n)
    for m, (pi, po) in PRICES.items():
        key = "deepseek-v4.1-flash_cloud_r3_k20" if m.startswith("deepseek") else "mimo-v2.6-pro_cloud_r3_k10"
        tin, tout = np.polyval(fits[key][0], n), np.polyval(fits[key][1], n)
        c2 = 2000 * (tin * pi + tout * po) / 1e6
        c1 = 2000 * (tin * ratio * pi + tout * po) / 1e6
        total[m] = total.get(m, 0) + c1 + c2
        print(f"K={k} {m}: n2 {c2:.2f}  n1 {c1:.2f}")
print("full grid (n1+n2 x K=10/20/50):", {m: round(v, 2) for m, v in total.items()})
