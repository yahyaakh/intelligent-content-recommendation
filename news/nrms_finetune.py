'''
Step 3 of the neural plan (doc 14): fine-tune MiniLM inside the neural model (development on Nov 14 only).

M8's model reads each article as a frozen MiniLM vector (all-MiniLM-L6-v2: mean of the token outputs, L2-normalised,
over title + abstract + entity labels; output/minilm_title_abstract_entities_all). Here the same MiniLM computes
those vectors inside the training loop, and its top layers learn from the click loss:

    text      the exact text of the frozen vectors (embed_missing_news.article_text), pre-tokenised once,
              truncated to MAX_TOKENS word pieces (`tokens`; the check shows how close the vectors stay)
    encoder   all-MiniLM-L6-v2; embeddings and the lower layers frozen, the top TRAIN_LAYERS layers trained
    per step  the candidates of a batch (click + 8 negatives per sample) are encoded with gradients; history
              articles are read from a cache of the current encoder's vectors (no gradient), which is rebuilt in
              full at the start and at every checkpoint and updated with every candidate vector computed. The
              vectors replace rows of the article table, so the rest of the model (nrms_user.UserEncoder) is
              unchanged. (Encoding every history article with gradients costs about 30 h per epoch on the 6 GB
              GPU: `probe`.)
    start     warm start from M8's seed-42 model (pop_pos_neg8_cscale_cat_fresh, epoch 3): at step 0 the model is
              M8's seed-42 member, apart from truncated texts
    scoring   all articles re-encoded with the trained encoder, then nrms_user.score as before

Command line (repository root):
    python news/nrms_finetune.py tokens          # tokenise every article; check the encoder reproduces the vectors
    python news/nrms_finetune.py probe           # memory and seconds per step for a few batch sizes; writes nothing
    python news/nrms_finetune.py val <name>      # train on Nov 9-13, choose the epoch on the val sample, score val
                                                 # (ftday: train on Nov 9-12, last checkpoint, score Nov 13 and 14)
    python news/nrms_finetune.py smoke <name> [steps]   # a short run that writes nothing

Output: output/news/nrms_ft/ (tokens, <name>/ checkpoints, info.json); results via mind_eval.evaluate.
Dev and test are not touched. The final test of the pre-registration is closed; a model from here is development
work and needs its own pre-registration before any dev use.
'''
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mind_eval as me
import nrms_user as nu
from hybrid_e import load_embeddings

OUT = me.ROOT / "output" / "news" / "nrms_ft"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 128
VARIANT = "pop_pos_neg8_cscale_cat_fresh"            # M8's variant
WARM_SEED, WARM_EPOCH = 42, 3
DEVICE = nu.DEVICE

RUNS = {   # name -> settings; every run is reported, whatever its result
    # one epoch over the Nov 9-13 clicks from M8's seed-42 model; val sample checked at each quarter epoch
    "ft2": {"train_layers": 2, "batch": 64, "lr_head": 1e-4, "lr_encoder": 2e-5, "warmup": 500,
            "checks": (0.25, 0.5, 0.75, 1.0), "seed": 42},
    # a second epoch: the same settings, warm start from ft2's last checkpoint (model + trained layers); a new
    # shuffle (seed 43); the optimiser restarts with the same 500 warm-up steps (ft2 saved no optimiser state)
    "ft2e2": {"train_layers": 2, "batch": 64, "lr_head": 1e-4, "lr_encoder": 2e-5, "warmup": 500,
              "checks": (0.25, 0.5, 0.75, 1.0), "seed": 43, "warm": "ft2/step42385"},
    # the day split of doc 18/19, for stacking: ft2's settings on the Nov 9-12 clicks, warm start from the Nov 9-12
    # model of the stack (nrms_user.py stackday, seed 42, epoch 3); monitor = the fixed Nov 13 sample; no choice:
    # the last checkpoint scores every Nov 13 and Nov 14 candidate (scores_d13.npy, scores_d14.npy)
    "ftday": {"train_layers": 2, "batch": 64, "lr_head": 1e-4, "lr_encoder": 2e-5, "warmup": 500,
              "checks": (0.25, 0.5, 0.75, 1.0), "seed": 42, "warm": "stackday", "data": "stackday",
              "choose": "last"},
}


# ---------------------------------------------------------------------------------------------------- text
def tokens_path():
    return OUT / f"tokens_{MAX_TOKENS}.npz"


def build_tokens():
    """Token ids of every article-table row (row 0 = padding), in the order of the frozen vectors."""
    from transformers import AutoTokenizer
    import embed_missing_news as emn
    path = tokens_path()
    if path.exists():
        sys.exit(f"{path} exists; not overwritten")
    import hybrid_e as he
    ids = json.loads((he.EMB_DIR / "article_ids.json").read_text("utf-8"))
    news = emn.all_news()
    texts = [emn.article_text(news.loc[int(s[1:])]) for s in ids]
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    full = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
    lengths = np.array([len(t) for t in full])
    print("word pieces per article (with [CLS], [SEP]): "
          + ", ".join(f"p{q} {np.percentile(lengths, q):.0f}" for q in (50, 75, 90, 95, 99)) + f", max {lengths.max()}")
    print(f"share truncated at {MAX_TOKENS}: {(lengths > MAX_TOKENS).mean():.1%} (all-MiniLM-L6-v2 itself cuts at 256: "
          f"{(lengths > 256).mean():.1%})")
    enc = tok(texts, add_special_tokens=True, truncation=True, max_length=MAX_TOKENS, padding="max_length",
              return_tensors="np")
    input_ids = np.vstack([np.zeros((1, MAX_TOKENS), dtype=np.int32), enc["input_ids"].astype(np.int32)])
    lens = np.concatenate([[0], enc["attention_mask"].sum(1)]).astype(np.int16)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, input_ids=input_ids, lengths=lens, full_lengths=np.concatenate([[0], lengths]).astype(np.int32))

    # the encoder of this file must give the frozen vectors (exactly for texts that were not truncated)
    vectors, _ = load_embeddings()
    encoder = TextEncoder(train_layers=0).to(DEVICE).eval()
    tokens = Tokens()
    rng = np.random.default_rng(0)
    rows = rng.choice(np.arange(1, len(input_ids)), 2000, replace=False)
    with torch.no_grad():
        got = torch.cat([encoder(*tokens.batch(torch.from_numpy(rows[a:a + 250]).to(DEVICE)))
                         for a in range(0, len(rows), 250)]).float().cpu().numpy()
    cos = (got * vectors[rows - 1]).sum(1)
    short = lengths[rows - 1] <= MAX_TOKENS
    report = {"tokens": {f"p{q}": float(np.percentile(lengths, q)) for q in (50, 75, 90, 95, 99)},
              "share_truncated": float((lengths > MAX_TOKENS).mean()),
              "cos_not_truncated_min": float(cos[short].min()), "cos_truncated_mean": float(cos[~short].mean()),
              "cos_truncated_min": float(cos[~short].min()) if (~short).any() else None}
    print(json.dumps(report, indent=2))
    (OUT / f"tokens_{MAX_TOKENS}_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


class Tokens:
    """Token ids on the GPU; batch(rows) -> (input_ids, attention_mask) cut to the longest row of the batch."""

    def __init__(self):
        z = np.load(tokens_path())
        self.ids = torch.from_numpy(z["input_ids"].astype(np.int64)).to(DEVICE)
        self.lens = torch.from_numpy(z["lengths"].astype(np.int64)).to(DEVICE)

    def batch(self, rows):
        L = int(self.lens[rows].max().item())
        ids = self.ids[rows, :L]
        mask = (torch.arange(L, device=DEVICE)[None, :] < self.lens[rows][:, None]).long()
        return ids, mask


# ---------------------------------------------------------------------------------------------------- encoder
class TextEncoder(nn.Module):
    """all-MiniLM-L6-v2 as sentence-transformers uses it (mean pooling over tokens, L2 normalisation); only the top
    train_layers transformer layers are trainable."""

    def __init__(self, train_layers):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        for p in self.bert.parameters():
            p.requires_grad = False
        layers = self.bert.encoder.layer
        for layer in layers[len(layers) - train_layers:] if train_layers else []:
            for p in layer.parameters():
                p.requires_grad = True

    def forward(self, ids, mask):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        h = h.float()
        m = mask.unsqueeze(-1).float()
        v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return F.normalize(v, dim=-1)


def batch_table(base, encoder, tokens, hist, cand):
    """The article table with the rows of this batch re-encoded (differentiable in those rows)."""
    rows = torch.unique(torch.cat([hist.reshape(-1), cand.reshape(-1)]))
    rows = rows[rows > 0]
    vec = encoder(*tokens.batch(rows))
    return base.index_put((rows,), vec), len(rows)


@torch.no_grad()
def encode_all(encoder, tokens, n_rows, chunk=1024):
    encoder.eval()
    out = torch.zeros((n_rows, 384), dtype=torch.float32, device=DEVICE)
    for a in range(1, n_rows, chunk):
        rows = torch.arange(a, min(a + chunk, n_rows), device=DEVICE)
        out[rows] = encoder(*tokens.batch(rows))
    return out


def warm_model(table, cat_rows):
    cfg = nu.VARIANTS[VARIANT]
    model = nu.new_model(table, cfg, WARM_SEED, cat_rows)
    model.load_state_dict(torch.load(nu.out_dir(VARIANT, WARM_SEED) / f"epoch{WARM_EPOCH}.pt", map_location=DEVICE))
    return model


def warm_start(s, table, cat_rows, encoder):
    """The start of a run: M8's seed-42 model ("m8"), the stack's Nov 9-12 seed-42 model ("stackday"), or a saved
    fine-tuning checkpoint "<run>/step<N>" (model and trained encoder layers)."""
    w = s.get("warm", "m8")
    if w == "m8":
        return warm_model(table, cat_rows)
    model = nu.new_model(table, nu.VARIANTS[VARIANT], WARM_SEED, cat_rows)
    if w == "stackday":
        path = nu.OUT / "stackday" / VARIANT / f"seed{WARM_SEED}" / f"epoch{WARM_EPOCH}.pt"
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        return model
    ck = torch.load(OUT / f"{w}.pt", map_location=DEVICE)
    model.load_state_dict(ck["model"])
    _, unexpected = encoder.load_state_dict(ck["encoder"], strict=False)
    assert not unexpected and len(ck["encoder"]) > 0
    return model


def load_data(s, cfg):
    """(fit, monitor sample, popularity inputs, {name: (data, popularity input)} to score at the end).
    Default: fit Nov 9-13, monitor the val sample, score val (Nov 14). "stackday": fit Nov 9-12, monitor the fixed
    Nov 13 sample of nrms_user.run_stackday, score d13 and d14 (Nov 14, the val impressions in the val order)."""
    if s.get("data") != "stackday":
        fit, val, val_sample, pops = nu.load_splits(cfg)
        return fit, val_sample, pops, {"val": (val, pops["val"])}
    import news_protocol as npr
    train_all = me.load_impressions("train")
    day = train_all.times.astype("datetime64[D]")
    masks = {"fit": train_all.times < nu.STACK_FIT_END, **{k: day == d for k, d in nu.STACK_DAYS.items()}}
    assert np.array_equal(masks["d14"], npr.val_mask(train_all))
    sizes = train_all.sizes
    data = {k: npr.subset(train_all, m, k) for k, m in masks.items()}
    del train_all
    keep = np.zeros(data["d13"].n_impressions, dtype=bool)
    keep[np.random.default_rng(nu.VAL_SAMPLE_SEED).choice(len(keep), nu.VAL_SAMPLE, replace=False)] = True
    sample = npr.subset(data["d13"], keep, "d13_sample")
    slot = {k: np.repeat(m, sizes) for k, m in masks.items()}
    p_fit, p13, p14, stats = nu.fresh_inputs(lambda n: np.load(nu.FEATURES / f"{n}_train.npy", mmap_mode="r"),
                                             slot["fit"], slot["d13"], slot["d14"])
    pops = {"fit": p_fit, "val_sample": p13[np.repeat(keep, data["d13"].sizes)], "stats": stats}
    print({k: v.n_impressions for k, v in data.items()}, flush=True)
    return data["fit"], sample, pops, {"d13": (data["d13"], p13), "d14": (data["d14"], p14)}


# ---------------------------------------------------------------------------------------------------- probe
def probe():
    cfg = nu.VARIANTS[VARIANT]
    fit, val, val_sample, pops = nu.load_splits(cfg)
    vectors, row_of = load_embeddings()
    base, lookup = nu.article_table(vectors), row_of + 1
    cat_rows = nu.category_rows(len(base), row_of)
    tokens = Tokens()
    pos, imp = nu.click_samples(fit)
    rng = np.random.default_rng(0)
    for train_layers in (2, 6):
        for batch in (32, 64, 128):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model, encoder = warm_model(base, cat_rows), TextEncoder(train_layers).to(DEVICE)
            params = [{"params": model.parameters(), "lr": 1e-4},
                      {"params": [p for p in encoder.parameters() if p.requires_grad], "lr": 2e-5}]
            opt = torch.optim.AdamW(params)
            times, uniq = [], []
            try:
                for step in range(12):
                    b = rng.choice(len(pos), batch, replace=False)
                    hist, cand, group, pop = nu.make_batch(fit, lookup, pos[b], imp[b], rng, cfg["neg"], pops["fit"])
                    torch.cuda.synchronize()
                    t = time.time()
                    table, n = batch_table(base, encoder, tokens, hist, cand)
                    loss = nu.batch_loss(model, table, hist, cand, group, pop)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    torch.cuda.synchronize()
                    if step >= 2:
                        times.append(time.time() - t)
                        uniq.append(n)
                steps = int(np.ceil(len(pos) / batch))
                print(f"train_layers {train_layers}, batch {batch}: {np.mean(times):.3f}s/step, {np.mean(uniq):.0f} "
                      f"articles/step, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB -> one epoch "
                      f"{steps:,} steps, about {steps * np.mean(times) / 3600:.1f} h", flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"train_layers {train_layers}, batch {batch}: out of GPU memory", flush=True)
            del model, encoder, opt
    print(f"{len(pos):,} training clicks")


# ---------------------------------------------------------------------------------------------------- training
def evaluate_sample(model, cache, lookup, data, pop):
    model.eval()
    return me.evaluate(data, nu.score(model, cache, lookup, data, pop), save=False, verbose=False)


def run_val(name, limit_steps=None):
    """Fine-tune, choose the checkpoint on the val sample, score all of val. limit_steps: a short smoke run that
    writes nothing (checks at the given fractions of limit_steps)."""
    import news_protocol as npr
    s = RUNS[name]
    smoke = limit_steps is not None
    folder = OUT / name
    if not smoke:
        if (folder / "info.json").exists():
            sys.exit(f"{folder / 'info.json'} exists; not overwritten")
        folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    cfg = nu.VARIANTS[VARIANT]
    fit, val_sample, pops, to_score = load_data(s, cfg)
    if smoke:                                               # a small val sample keeps the smoke run short
        keep = np.zeros(val_sample.n_impressions, dtype=bool)
        keep[:2000] = True
        pops["val_sample"] = pops["val_sample"][np.repeat(keep, val_sample.sizes)]
        val_sample = npr.subset(val_sample, keep, "val_sample_small")
    vectors, row_of = load_embeddings()
    base, lookup = nu.article_table(vectors), row_of + 1
    cat_rows = nu.category_rows(len(base), row_of)
    tokens = Tokens()
    encoder = TextEncoder(s["train_layers"]).to(DEVICE)
    model = warm_start(s, base, cat_rows, encoder)
    n_rows = len(base)

    info = {"run": name, "settings": s, "variant": VARIANT, "max_tokens": MAX_TOKENS, "checks": [],
            "warm_start": s.get("warm", "m8") + ("" if "/" in s.get("warm", "m8")
                                                 else f", seed {WARM_SEED}, epoch {WARM_EPOCH}"),
            "fit": "Nov 9-12" if s.get("data") == "stackday" else "Nov 9-13",
            "monitor": "Nov 13 sample (50,000)" if s.get("data") == "stackday" else "val sample (50,000)",
            "popularity_input": pops.get("stats")}
    cache = encode_all(encoder, tokens, n_rows)
    info["start_frozen_vectors"] = evaluate_sample(model, base, lookup, val_sample, pops["val_sample"])
    info["start_encoder_vectors"] = evaluate_sample(model, cache, lookup, val_sample, pops["val_sample"])
    print(f"start, val sample AUC: frozen vectors {info['start_frozen_vectors']['AUC']:.4f}, encoder vectors "
          f"(truncated at {MAX_TOKENS}) {info['start_encoder_vectors']['AUC']:.4f}", flush=True)

    pos, imp = nu.click_samples(fit)
    rng = np.random.default_rng(s["seed"])
    order = rng.permutation(len(pos))
    n_steps = int(np.ceil(len(order) / s["batch"])) if not smoke else limit_steps
    check_at = sorted({max(1, int(round(f * n_steps))) for f in s["checks"]})
    trainable = [p for p in encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": s["lr_head"]},
                             {"params": trainable, "lr": s["lr_encoder"]}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / s["warmup"]))
    model.train()
    encoder.train()
    total, seen, t0 = 0.0, 0, time.time()
    for step in range(1, n_steps + 1):
        b = order[(step - 1) * s["batch"]:step * s["batch"]]
        hist, cand, group, pop = nu.make_batch(fit, lookup, pos[b], imp[b], rng, cfg["neg"], pops["fit"])
        rows = torch.unique(cand)
        vec = encoder(*tokens.batch(rows))
        table = cache.index_put((rows,), vec)
        loss = nu.batch_loss(model, table, hist, cand, group, pop)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        cache[rows] = vec.detach()
        total += loss.item() * len(b)
        seen += len(b)
        if step % 1000 == 0:
            print(f"  step {step:,}/{n_steps:,}  mean loss {total / seen:.4f}  {time.time() - t0:.0f}s", flush=True)
        if step in check_at:
            encoder.eval()
            cache = encode_all(encoder, tokens, n_rows)
            res = evaluate_sample(model, cache, lookup, val_sample, pops["val_sample"])
            row = {"step": step, "fraction": round(step / n_steps, 3), "train_loss": total / seen,
                   "seconds": round(time.time() - t0), **{f"val_sample_{m}": res[m] for m in me.METRICS},
                   "content_weight": [round(w, 4) for w in model.content_weight.detach().cpu().tolist()]}
            info["checks"].append(row)
            print(f"check at step {step:,}: loss {row['train_loss']:.4f}, val sample AUC {res['AUC']:.4f} nDCG@10 "
                  f"{res['nDCG@10']:.4f} ({row['seconds']}s)", flush=True)
            if not smoke:
                torch.save({"model": model.state_dict(),
                            "encoder": {k: v for k, v in encoder.state_dict().items()
                                        if any(k.startswith(f"bert.encoder.layer.{i}.")
                                               for i in range(6 - s["train_layers"], 6))}},
                           folder / f"step{step}.pt")
            model.train()
            encoder.train()
            total, seen = 0.0, 0
    if smoke:
        print(json.dumps({k: v for k, v in info.items() if k != "settings"}, indent=1, default=str)[:3000])
        return

    if s.get("choose", "best") == "last":
        best = info["checks"][-1]
    else:
        best = max(info["checks"], key=lambda r: r["val_sample_AUC"])
    info["chosen_step"] = best["step"]
    ck = torch.load(folder / f"step{best['step']}.pt", map_location=DEVICE)
    model.load_state_dict(ck["model"])
    encoder.load_state_dict(ck["encoder"], strict=False)
    model.eval()
    table = encode_all(encoder, tokens, n_rows)
    for part, (data, pop) in to_score.items():
        scores = nu.score(model, table, lookup, data, pop)
        np.save(folder / f"scores_{part}.npy", scores)
        if part != "val":
            info[part] = me.evaluate(data, scores, save=False, verbose=False)
            print(f"{part}: AUC {info[part]['AUC']:.4f} nDCG@10 {info[part]['nDCG@10']:.4f}", flush=True)
            continue
        info["val"] = me.evaluate(data, scores, name=f"nrms_ft_{name}",
                                  notes=f"MiniLM fine-tuned (top {s['train_layers']} layers) inside M8's model, warm "
                                        f"start {info['warm_start']}, step {best['step']} of {n_steps} "
                                        f"(val sample AUC)")
        others = ["nrms_user_pop_pos_neg8_cscale_cat_fresh", "nrms_catfresh_seedavg3"]
        others += ["nrms_ft_ft2"] if name != "ft2" else []
        for other in others:
            for metric in ("AUC", "nDCG@10"):
                npr.compare("val", f"nrms_ft_{name}", other, metric).to_csv(
                    folder / f"compare_vs_{other}_{metric.replace('@', '')}.csv", index=False)
    info["minutes"] = round((time.time() - start) / 60, 1)
    (folder / "info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"done in {info['minutes']} min; chosen step {best['step']}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "tokens":
        build_tokens()
    elif mode == "probe":
        probe()
    elif mode == "smoke" and len(sys.argv) > 2 and sys.argv[2] in RUNS:
        run_val(sys.argv[2], limit_steps=int(sys.argv[3]) if len(sys.argv) > 3 else 200)
    elif mode == "val" and len(sys.argv) > 2 and sys.argv[2] in RUNS:
        run_val(sys.argv[2])
    else:
        sys.exit(__doc__)
