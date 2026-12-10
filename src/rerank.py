"""Step 6. Multi-stage ranking (lecture 11): candidate generation -> feature-based learning-to-rank.
Stage 1 candidates : union of BM25 top-K and fine-tuned dense top-K (hybrid retrieval).
Stage 2 re-ranker  : LightGBM LambdaRank (list-wise LTR) on features
                     [BM25 full/title, dense cosine(s), ranks, RRF, category agreement (leaf/top),
                      store/brand mention, title-token overlap, metadata completeness].
The re-ranker is trained on the held-out split (its features are not over-fitted by the
bi-encoder) and evaluated there with 5-fold GroupKFold; then refit on the whole split.
Also reports simple fusion baselines (RRF, score interpolation) for the report table."""
import argparse
import json
import warnings

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

from common import (SEED, load_pkl, memory_for, query_text, recall_at_k, set_seed, split_view, tokenize,
                    write_submission)

ap = argparse.ArgumentParser()
ap.add_argument("--work_dir", default="work")
ap.add_argument("--dense_tags", default="ft,zeroshot", help="first tag is used for candidates")
ap.add_argument("--k_bm25", type=int, default=100)
ap.add_argument("--k_dense", type=int, default=100)
ap.add_argument("--k_mem", type=int, default=50, help="candidates from review-memory BM25 / dense")
ap.add_argument("--seen_weight", type=float, default=0.47,
                help="share of test queries whose product is a training product (estimated from Kaggle)")
ap.add_argument("--n_estimators", type=int, default=600)
ap.add_argument("--use_category", type=int, default=1)
ap.add_argument("--pseudo_prec", type=float, default=0.85,
                help="pick the margin threshold whose held-out top-1 precision reaches this value")
ap.add_argument("--out_name", default="sub_final")
args = ap.parse_args()
set_seed(SEED)
warnings.filterwarnings("ignore", category=Warning, module="lightgbm")
W = args.work_dir
D = load_pkl(f"{W}/data.pkl")
tags = [t for t in args.dense_tags.split(",") if t]
bm25_full, bm25_title = load_pkl(f"{W}/bm25_full.pkl"), load_pkl(f"{W}/bm25_title.pkl")
item_emb = {t: np.load(f"{W}/emb_{t}_items.npy").astype(np.float32) for t in tags}

title_tok = [set(tokenize(m["title"])) for m in D["metas"]]
store_tok = [set(tokenize(m["store"])) for m in D["metas"]]
doc_len = np.log1p([len(t) for t in D["item_texts"]]).astype(np.float32)
has_desc = np.array([bool(m["description"]) for m in D["metas"]], np.float32)
has_feat = np.array([bool(m["features"]) for m in D["metas"]], np.float32)

if args.use_category:
    tops = sorted({c.split(" > ")[0] for c in D["categories"]})
    M = np.zeros((len(D["categories"]), len(tops)), np.float32)
    for i, c in enumerate(D["categories"]):
        M[i, tops.index(c.split(" > ")[0])] = 1

FEATS = None


def rank_map(idx_row):
    return {int(j): r for r, j in enumerate(idx_row)}


def build(split):
    """Returns candidate matrix-free flat arrays: rows (query index), items, features, group sizes."""
    global FEATS
    qs, gold, _, _ = split_view(D, split)
    bm = np.load(f"{W}/bm25_{split}.npz")["idx"]
    dn = {t: np.load(f"{W}/dense_{t}_{split}.npz")["idx"] for t in tags}
    q_emb = {t: np.load(f"{W}/emb_{t}_{split}.npy").astype(np.float32) for t in tags}
    qtexts = [query_text(q) for q in qs]
    if args.use_category:
        p_item = np.load(f"{W}/cat_p_item_{split}.npy").astype(np.float32)
        p_item_top = p_item @ M
        p_q = np.load(f"{W}/cat_p_{split}.npy").astype(np.float32)
        p_q_top = p_q @ M
    # review memory (known reviews of training products)
    mem = memory_for(D, split)
    has_mem = np.zeros(len(D["item_ids"]), np.float32)
    has_mem[list(mem)] = 1
    bm25_mem = load_pkl(f"{W}/bm25mem_{split}.pkl")
    bmm = np.load(f"{W}/bm25mem_{split}.npz")["idx"]
    dnm = {t: np.load(f"{W}/densemem_{t}_{split}.npz")["idx"] for t in tags}
    m_emb = {t: np.load(f"{W}/emb_{t}_mem_{split}.npy").astype(np.float32) for t in tags}

    cands = []
    for i in range(len(qs)):
        extra = list(dn[tags[0]][i, :args.k_dense]) if tags else []
        extra += list(bmm[i, :args.k_mem])
        extra += list(dnm[tags[0]][i, :args.k_mem]) if tags else []
        c = list(dict.fromkeys(list(bm[i, :args.k_bm25]) + extra))
        cands.append(np.array(c, dtype=np.int64))
    sizes = np.array([len(c) for c in cands])
    width = sizes.max()
    pad = np.zeros((len(qs), width), np.int64)
    for i, c in enumerate(cands):
        pad[i, :len(c)] = c
        pad[i, len(c):] = c[0]
    s_full = bm25_full.pair_scores(qtexts, pad)
    s_title = bm25_title.pair_scores(qtexts, pad)
    s_mem = bm25_mem.pair_scores(qtexts, pad)

    feats, names = [], None
    for i in range(len(qs)):
        c, n = cands[i], sizes[i]
        qtok = set(tokenize(qtexts[i]))
        bmr, f = rank_map(bm[i]), {}
        f["bm25"] = s_full[i, :n]
        f["bm25_rel"] = f["bm25"] - f["bm25"].max()
        f["bm25_title"] = s_title[i, :n]
        f["bm25_title_rel"] = f["bm25_title"] - f["bm25_title"].max()
        f["bm25_rank"] = np.array([bmr.get(int(j), len(bm[i])) for j in c], np.float32)
        rrf = 1.0 / (60 + f["bm25_rank"])
        for t in tags:
            cos = item_emb[t][c] @ q_emb[t][i]
            f[f"cos_{t}"] = cos
            f[f"cos_{t}_rel"] = cos - cos.max()
            dr = rank_map(dn[t][i])
            f[f"rank_{t}"] = np.array([dr.get(int(j), len(dn[t][i])) for j in c], np.float32)
            rrf = rrf + 1.0 / (60 + f[f"rank_{t}"])
        # --- review-memory features ---
        f["has_mem"] = has_mem[c]
        f["mem_bm25"] = s_mem[i, :n]
        f["mem_bm25_rel"] = f["mem_bm25"] - f["mem_bm25"].max()
        mr = rank_map(bmm[i])
        f["mem_bm25_rank"] = np.array([mr.get(int(j), len(bmm[i])) for j in c], np.float32)
        rrf = rrf + 1.0 / (60 + f["mem_bm25_rank"])
        for t in tags:
            mc = m_emb[t][c] @ q_emb[t][i]          # 0 for products without memory
            f[f"mem_cos_{t}"] = mc
            f[f"mem_cos_{t}_rel"] = mc - mc.max()
            dmr = rank_map(dnm[t][i])
            f[f"mem_rank_{t}"] = np.array([dmr.get(int(j), len(dnm[t][i])) for j in c], np.float32)
        f["rrf"] = rrf
        if args.use_category:
            f["cat_leaf"] = p_item[c] @ p_q[i]
            f["cat_top"] = p_item_top[c] @ p_q_top[i]
            f["cat_argmax_eq"] = (p_item[c].argmax(1) == p_q[i].argmax()).astype(np.float32)
        f["title_overlap"] = np.array([len(title_tok[j] & qtok) / (len(title_tok[j]) + 1) for j in c], np.float32)
        f["store_match"] = np.array([len(store_tok[j] & qtok) / len(store_tok[j]) if store_tok[j] else -1
                                     for j in c], np.float32)
        f["doc_len"], f["has_desc"], f["has_feat"] = doc_len[c], has_desc[c], has_feat[c]
        names = list(f.keys())
        feats.append(np.stack([np.asarray(v, np.float32) for v in f.values()], 1))
    FEATS = names
    X = np.vstack(feats)
    items = np.concatenate(cands)
    rows = np.repeat(np.arange(len(qs)), sizes)
    y = None if gold is None else (items == gold[rows]).astype(np.int32)
    cov = None if gold is None else np.mean([gold[i] in set(cands[i].tolist()) for i in range(len(qs))])
    return dict(qs=qs, gold=gold, X=X, y=y, items=items, rows=rows, sizes=sizes, coverage=cov)


def topk_from_scores(B, scores, k=10):
    out, start = [], 0
    for n in B["sizes"]:
        s, it = scores[start:start + n], B["items"][start:start + n]
        out.append(it[np.argsort(-s, kind="stable")[:k]])
        start += n
    return np.array(out)


def lgb_params(n_est):
    return dict(objective="lambdarank", n_estimators=n_est, learning_rate=0.05, num_leaves=63,
                min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1,
                lambdarank_truncation_level=20)


L = build("ltr")
print(f"[candidates] held-out coverage (upper bound of R@10) = {L['coverage']:.4f}, "
      f"avg #cands = {L['sizes'].mean():.1f}")
fi = {n: i for i, n in enumerate(FEATS)}
seen = D["ltr_seen"]


def rep(label, scores):
    """held-out R@10: all / simulated-seen / unseen / test-like mixture (seen share = --seen_weight)."""
    hit = topk_from_scores(L, scores) == L["gold"][:, None]
    hit = hit.any(1)
    mix = args.seen_weight * hit[seen].mean() + (1 - args.seen_weight) * hit[~seen].mean()
    print(f"{label:26s}: all {hit.mean():.4f} | seen {hit[seen].mean():.4f} | unseen {hit[~seen].mean():.4f}"
          f" | test-like {mix:.4f}")
    return mix


def zq(B, v):
    out, start = np.empty_like(v), 0
    for n in B["sizes"]:
        s = v[start:start + n]
        out[start:start + n] = (s - s.mean()) / (s.std() + 1e-6)
        start += n
    return out


print("\n===== held-out Recall@10 (for the report table) =====")
rep("BM25 (metadata)", L["X"][:, fi["bm25"]])
rep("BM25 (review memory)", L["X"][:, fi["mem_bm25"]])
for t in tags:
    rep(f"Dense {t} (metadata)", L["X"][:, fi[f"cos_{t}"]])
    rep(f"Dense {t} (review memory)", L["X"][:, fi[f"mem_cos_{t}"]])
rep("Hybrid RRF", L["X"][:, fi["rrf"]])
if tags:
    zb, zd = zq(L, L["X"][:, fi["bm25"]]), zq(L, L["X"][:, fi[f"cos_{tags[0]}"]])
    best_a, best_r = 0, -1
    for a in np.linspace(0, 1, 11):
        r = recall_at_k(topk_from_scores(L, a * zb + (1 - a) * zd), L["gold"])
        best_a, best_r = (a, r) if r > best_r else (best_a, best_r)
    rep(f"Hybrid interp (a={best_a:.1f})", best_a * zb + (1 - best_a) * zd)

# ---------------- LambdaRank with 5-fold CV on held-out split ----------------
oof = np.zeros(len(L["y"]))
best_iters = []
gkf = GroupKFold(n_splits=5)
for tr_q, va_q in gkf.split(np.arange(len(L["sizes"])), groups=np.arange(len(L["sizes"]))):
    tr, va = np.isin(L["rows"], tr_q), np.isin(L["rows"], va_q)
    m = lgb.LGBMRanker(**lgb_params(args.n_estimators))
    m.fit(L["X"][tr], L["y"][tr], group=L["sizes"][np.sort(tr_q)],
          eval_set=[(L["X"][va], L["y"][va])], eval_group=[L["sizes"][np.sort(va_q)]],
          eval_at=[10], callbacks=[lgb.early_stopping(50, verbose=False)])
    oof[va] = m.predict(L["X"][va])
    best_iters.append(m.best_iteration_ or args.n_estimators)
rep("LambdaRank re-ranker (CV)", oof)
print("best iters =", best_iters)

final = lgb.LGBMRanker(**lgb_params(int(np.mean(best_iters))))
final.fit(L["X"], L["y"], group=L["sizes"])
imp = sorted(zip(FEATS, final.booster_.feature_importance("gain")), key=lambda x: -x[1])
print("feature importance (gain):", [(n, round(float(v), 1)) for n, v in imp])

# ---------------- test prediction ----------------
T = build("test")
st = final.predict(T["X"])
top = topk_from_scores(T, st, 10)
_mt = memory_for(D, "test")
print(f"[sanity] test top-1 that are training products: {np.mean([x in _mt for x in top[:, 0]]):.3f} (expected ~0.35-0.45)")
write_submission([q["query_id"] for q in T["qs"]], [[D["item_ids"][j] for j in row] for row in top],
                 f"{W}/submissions/{args.out_name}.csv")
write_submission([q["query_id"] for q in T["qs"]],
                 [[D["item_ids"][j] for j in row] for row in topk_from_scores(T, T["X"][:, fi["rrf"]])],
                 f"{W}/submissions/sub_hybrid_rrf.csv")

# ---------------- save stage-1 ranking (input of the cross-encoder stage) ----------------
def topk_with_scores(B, scores, k=50):
    its, scs, start = [], [], 0
    for n in B["sizes"]:
        s_, it = scores[start:start + n], B["items"][start:start + n]
        o = np.argsort(-s_, kind="stable")[:k]
        pad = k - len(o)
        its.append(np.pad(it[o], (0, pad), constant_values=-1))
        scs.append(np.pad(s_[o], (0, pad), constant_values=-1e9))
        start += n
    return np.array(its), np.array(scs, dtype=np.float32)


for nm, B, sc in [("ltr", L, oof), ("test", T, st)]:
    it, sc_ = topk_with_scores(B, sc)
    np.savez(f"{W}/stage1_{args.out_name}_{nm}.npz", idx=it, scores=sc_)
print(f"saved stage-1 top-50 -> {W}/stage1_{args.out_name}_{{ltr,test}}.npz")

# ---------------- pseudo labels for self-training (optional next round) ----------------
def margins(B, s):
    out, start = [], 0
    for n in B["sizes"]:
        v = np.sort(s[start:start + n])[::-1]
        out.append(v[0] - v[1] if n > 1 else 0.0)
        start += n
    return np.array(out)


mt = margins(T, st)
ml = margins(L, oof)
hit = topk_from_scores(L, oof, 1)[:, 0] == L["gold"]
order = np.argsort(-ml)
prec = np.cumsum(hit[order]) / np.arange(1, len(order) + 1)
ok = np.where(prec >= args.pseudo_prec)[0]
ok = ok[ok >= 49]  # need at least 50 held-out queries for a stable estimate
thr = ml[order][ok.max()] if len(ok) else np.inf
sel = ml >= thr
print(f"[pseudo] margin thr={thr:.3f}: held-out {sel.mean():.2%} selected, "
      f"top-1 precision {hit[sel].mean() if sel.any() else float('nan'):.4f}")
pseudo = [{"test_row": int(i), "item_idx": int(top[i, 0])} for i in np.where(mt >= thr)[0]]
json.dump(pseudo, open(f"{W}/pseudo_test.json", "w"))
print(f"[pseudo] wrote {len(pseudo)} pseudo-labelled test queries -> {W}/pseudo_test.json")
