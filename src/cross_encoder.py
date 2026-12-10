"""Step 7. Cross-encoder re-ranking (lecture 11: multi-stage ranking, bi-encoder vs cross-encoder).
Stage-1 (bi-encoder + BM25 + LambdaRank) gives the top-K candidates. A cross-encoder reads
[5 reviews] [SEP] [product text] jointly and scores the pair. For training products the product
text also contains a few of their known reviews (review memory), so the cross-encoder can compare
reviews with reviews directly.
  --do train   : fine-tune on dense_train queries, list-wise softmax over 1 positive + BM25 hard negatives
  --do score   : score stage-1 top-K for held-out and test queries
  --do combine : 2nd LambdaRank on [stage-1 score/rank, cross-encoder score/rank] -> final submission"""
import argparse
import os
import random
import warnings

import lightgbm as lgb
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import SEED, load_pkl, memory_for, set_seed, split_view, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--work_dir", default="work_v2")
ap.add_argument("--do", default="train,score,combine")
ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")  # MS MARCO only
ap.add_argument("--out", default="", help="fine-tuned model dir (default: <work_dir>/ce_model)")
ap.add_argument("--stage1", default="sub_round1", help="stage-1 name saved by rerank.py")
ap.add_argument("--topk", type=int, default=30, help="candidates re-scored by the cross-encoder")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--bs", type=int, default=8, help="queries per batch (each with 1+n_neg pairs)")
ap.add_argument("--n_neg", type=int, default=7)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--n_mem", type=int, default=2, help="known reviews appended to a product's text")
ap.add_argument("--seen_p", type=float, default=0.5, help="training: prob. a query simulates a seen product")
ap.add_argument("--max_train", type=int, default=0, help="limit #training queries (0 = all)")
ap.add_argument("--train_seen_mem", type=int, default=1,
                help="1 = also train on memory reviews of held-out seen products (mirrors the test setting)")
ap.add_argument("--seen_weight", type=float, default=0.47)
ap.add_argument("--out_name", default="sub_ce")
ap.add_argument("--extra_tags", default="",
                help="combine only: comma-separated tags of other cross-encoder score files to use as extra "
                     "features (ensemble), e.g. _l6")
ap.add_argument("--tag", default="", help="suffix for score files, e.g. _l12_k50 (keeps experiments apart)")
args = ap.parse_args()
set_seed(SEED)
warnings.filterwarnings("ignore", category=Warning, module="lightgbm")
W = args.work_dir
OUT = args.out or f"{W}/ce_model"
D = load_pkl(f"{W}/data.pkl")
metas = D["metas"]
device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"


def short(t, n_words):
    w = t.split()
    return " ".join(w[:n_words])


def doc_text(i, mem_reviews=None):
    m = metas[i]
    parts = [m["title"]]
    if m["store"]:
        parts.append(f"Store: {m['store']}")
    if mem_reviews:
        parts.append("Known reviews: " + " / ".join(short(r, 40) for r in mem_reviews))
    if m["features"]:
        parts.append(short(m["features"], 80))
    if m["description"]:
        parts.append(short(m["description"], 80))
    return " | ".join(parts)


def query_str(reviews):
    return " / ".join(short(r, 80) for r in reviews)


def load_model(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1).to(device)
    return tok, model


def forward(tok, model, qs, ds):
    enc = tok(qs, ds, padding=True, truncation="longest_first", max_length=args.max_len,
              return_tensors="pt").to(device)
    with torch.autocast("cuda", enabled=use_amp):
        return model(**enc).logits.squeeze(-1).float()


# =============================== train ===============================
if "train" in args.do and not os.path.exists(f"{OUT}/DONE"):
    qs, gold, _, _ = split_view(D, "dense_train")
    bm = np.load(f"{W}/bm25_dense_train.npz")["idx"]
    mem_all = D["mem_eval"]  # full reviews of dense_train products (+ 2-review memory of simulated ltr)
    EX = [(qs[r]["reviews"], int(gold[r]), [int(c) for c in bm[r][:30] if c != gold[r]], True)
          for r in range(len(qs))]
    if args.max_train:
        EX = EX[:args.max_train]
    if args.train_seen_mem:
        _, lg, _, _ = split_view(D, "ltr")
        bm_l = np.load(f"{W}/bm25_ltr.npz")["idx"]
        for i in np.where(D["ltr_seen"])[0]:
            g = int(lg[i])
            EX.append((mem_all[g], g, [int(c) for c in bm_l[i][:30] if c != g], False))
        print(f"training queries: {len(EX)} (incl. held-out seen-product memory reviews)")
    ex = list(range(len(EX)))
    tok, model = load_model(args.model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(ex) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = random.Random(SEED)
    G = 1 + args.n_neg
    for ep in range(args.epochs):
        rng.shuffle(ex)
        model.train()
        pbar = tqdm(range(0, len(ex) - args.bs + 1, args.bs), desc=f"CE epoch {ep + 1}")
        for s in pbar:
            q_in, d_in = [], []
            for r in ex[s:s + args.bs]:
                revs, g, pool, can_split = EX[r]
                revs = list(revs)
                pos_mem = None
                if can_split and rng.random() < args.seen_p:   # simulate a product with known reviews
                    rng.shuffle(revs)
                    pos_mem, revs = revs[:args.n_mem], revs[args.n_mem:]
                negs = rng.sample(pool, min(args.n_neg, len(pool)))
                while len(negs) < args.n_neg:
                    negs.append(rng.randrange(len(metas)))
                qstr = query_str(revs)
                for j, it in enumerate([g] + negs):
                    if j == 0:
                        mr = pos_mem
                    else:
                        mr = rng.sample(mem_all[it], min(args.n_mem, len(mem_all[it]))) if it in mem_all else None
                    q_in.append(qstr)
                    d_in.append(doc_text(it, mr))
            logits = forward(tok, model, q_in, d_in).view(-1, G)
            loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    open(f"{OUT}/DONE", "w").write("ok\n")
    print("saved cross-encoder ->", OUT)

# =============================== score ===============================
if "score" in args.do:
    tok, model = load_model(OUT)
    model.eval()
    for split in ["ltr", "test"]:
        path = f"{W}/ce_{args.stage1}{args.tag}_{split}.npy"
        if os.path.exists(path):
            print("skip scoring (exists):", path)
            continue
        qs, _, _, _ = split_view(D, split)
        mem = memory_for(D, split)
        cand = np.load(f"{W}/stage1_{args.stage1}_{split}.npz")["idx"][:, :args.topk]
        out = np.full(cand.shape, -1e4, np.float32)
        pairs = [(i, j) for i in range(len(qs)) for j in range(cand.shape[1]) if cand[i, j] >= 0]
        qcache = {}
        bs = 128
        with torch.no_grad():
            for s in tqdm(range(0, len(pairs), bs), desc=f"CE score {split}"):
                b = pairs[s:s + bs]
                q_in, d_in = [], []
                for i, j in b:
                    if i not in qcache:
                        qcache[i] = query_str(qs[i]["reviews"])
                    it = int(cand[i, j])
                    q_in.append(qcache[i])
                    d_in.append(doc_text(it, mem[it][:args.n_mem] if it in mem else None))
                sc = forward(tok, model, q_in, d_in).cpu().numpy()
                for (i, j), v in zip(b, sc):
                    out[i, j] = v
        np.save(path, out)
        print("saved", path)

# =============================== combine ===============================
if "combine" in args.do:
    def load_ce(split, tag, k):
        ce = np.load(f"{W}/ce_{args.stage1}{tag}_{split}.npy")
        if ce.shape[1] < k:                 # fewer candidates scored -> pad with the minimum
            ce = np.pad(ce, ((0, 0), (0, k - ce.shape[1])), constant_values=ce.min())
        return ce[:, :k]

    def ce_feats(ce):
        rank = np.argsort(np.argsort(-ce, 1), 1).astype(np.float32)
        return [ce, ce - ce.max(1, keepdims=True), rank,
                (ce - ce.mean(1, keepdims=True)) / (ce.std(1, keepdims=True) + 1e-6)]

    extra = [t for t in args.extra_tags.split(",") if t]

    def feats(split):
        s1 = np.load(f"{W}/stage1_{args.stage1}_{split}.npz")
        ce = np.load(f"{W}/ce_{args.stage1}{args.tag}_{split}.npy")
        k = ce.shape[1]                     # number of candidates that were actually scored
        cand, s1s = s1["idx"][:, :k], s1["scores"][:, :k]
        mem = memory_for(D, split)
        rank_s1 = np.tile(np.arange(k, dtype=np.float32), (len(cand), 1))
        hm = np.vectorize(lambda x: float(x in mem))(cand).astype(np.float32)
        cols = [s1s, s1s - s1s[:, :1], rank_s1, hm] + ce_feats(ce)
        for t in extra:
            cols += ce_feats(load_ce(split, t, k))
        return cand, np.stack(cols, -1)

    names = ["s1", "s1_rel", "s1_rank", "has_mem", "ce", "ce_rel", "ce_rank", "ce_z"]
    for t in extra:
        names += [f"ce{t}", f"ce{t}_rel", f"ce{t}_rank", f"ce{t}_z"]
    cand_l, X_l = feats("ltr")
    _, gold, _, _ = split_view(D, "ltr")
    seen = D["ltr_seen"]
    y_l = (cand_l == gold[:, None]).astype(np.int32)
    nq, K = cand_l.shape

    def rep(label, score):
        top = np.take_along_axis(cand_l, np.argsort(-score, 1, kind="stable")[:, :10], 1)
        hit = (top == gold[:, None]).any(1)
        mix = args.seen_weight * hit[seen].mean() + (1 - args.seen_weight) * hit[~seen].mean()
        print(f"{label:26s}: all {hit.mean():.4f} | seen {hit[seen].mean():.4f} | "
              f"unseen {hit[~seen].mean():.4f} | test-like {mix:.4f}")

    print(f"\n===== held-out Recall@10 (top-{K} coverage {y_l.any(1).mean():.4f}) =====")
    rep("stage-1 (LambdaRank)", -X_l[:, :, 2])
    rep("cross-encoder only", X_l[:, :, 4])
    params = dict(objective="lambdarank", n_estimators=400, learning_rate=0.05, num_leaves=31,
                  min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                  random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1)
    oof = np.zeros((nq, K))
    its = []
    for tr, va in GroupKFold(5).split(np.arange(nq), groups=np.arange(nq)):
        m = lgb.LGBMRanker(**params)
        m.fit(X_l[tr].reshape(-1, X_l.shape[-1]), y_l[tr].ravel(), group=[K] * len(tr),
              eval_set=[(X_l[va].reshape(-1, X_l.shape[-1]), y_l[va].ravel())], eval_group=[[K] * len(va)],
              eval_at=[10], callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = m.predict(X_l[va].reshape(-1, X_l.shape[-1])).reshape(len(va), K)
        its.append(m.best_iteration_ or 400)
    rep("stage-1 + cross-encoder", oof)
    params["n_estimators"] = int(np.mean(its))
    final = lgb.LGBMRanker(**params).fit(X_l.reshape(-1, X_l.shape[-1]), y_l.ravel(), group=[K] * nq)
    print("feature importance:", sorted(zip(names, final.booster_.feature_importance("gain").round(1)),
                                        key=lambda x: -x[1]))
    cand_t, X_t = feats("test")
    st = final.predict(X_t.reshape(-1, X_t.shape[-1])).reshape(len(cand_t), -1)
    st[cand_t < 0] = -1e9
    top = np.take_along_axis(cand_t, np.argsort(-st, 1, kind="stable")[:, :10], 1)
    np.savez(f"{W}/final_{args.out_name}_test.npz", idx=cand_t, scores=st.astype(np.float32))
    np.savez(f"{W}/final_{args.out_name}_ltr.npz", idx=cand_l, scores=oof.astype(np.float32))
    mem_t = memory_for(D, "test")
    s1_top = cand_t[:, 0]
    print(f"[sanity] test top-1 that are training products: stage-1 {np.mean([x in mem_t for x in s1_top]):.3f} "
          f"-> final {np.mean([x in mem_t for x in top[:, 0]]):.3f}  (expected ~0.35-0.45; a big drop = bias)")
    qs, _, _, _ = split_view(D, "test")
    write_submission([q["query_id"] for q in qs], [[D["item_ids"][j] for j in row] for row in top],
                     f"{W}/submissions/{args.out_name}.csv")
