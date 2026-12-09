"""Step 1. BM25 lexical retrieval (lecture 9).
Builds two BM25 indexes (full product document, title only), retrieves top-K candidates for every
split, reports Recall@10 on the held-out split and writes the BM25 Kaggle submission."""
import argparse

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from tqdm import tqdm

from common import (SEED, load_pkl, memory_texts, query_text, recall_at_k, save_pkl, set_seed, split_view,
                    tokenize, topk_masked, write_submission)


class BM25:
    def __init__(self, k1=1.2, b=0.75, min_df=1):
        self.k1, self.b, self.min_df = k1, b, min_df

    def fit(self, docs):
        self.cv = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                  min_df=self.min_df, dtype=np.float32)
        X = self.cv.fit_transform(docs).tocsr()
        N = X.shape[0]
        df = np.bincount(X.indices, minlength=X.shape[1])
        self.idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(X.sum(1)).ravel()
        avgdl = dl[dl > 0].mean() if (dl > 0).any() else 1.0   # ignore empty docs (memory index)
        norm = self.k1 * (1 - self.b + self.b * dl / avgdl)
        X = X.tocoo()
        tf = X.data
        w = self.idf[X.col] * tf * (self.k1 + 1) / (tf + norm[X.row])
        self.W = sp.csr_matrix((w.astype(np.float32), (X.row, X.col)), shape=X.shape)
        self.WT = self.W.T.tocsr()
        return self

    def query_vecs(self, texts):
        Q = self.cv.transform(texts).tocsr().astype(np.float32)
        Q.data = 1.0 + np.log(Q.data)        # sub-linear query tf (5 long reviews repeat words)
        return Q

    def search(self, texts, k, mask=None, bs=256):
        idx_all, sc_all = [], []
        for s in tqdm(range(0, len(texts), bs), desc="BM25 search"):
            S = (self.query_vecs(texts[s:s + bs]) @ self.WT).toarray()
            idx, sc = topk_masked(S, k, mask)
            idx_all.append(idx)
            sc_all.append(sc)
        return np.vstack(idx_all), np.vstack(sc_all)

    def pair_scores(self, texts, cand):
        """Exact BM25 score for given (query, candidate list) pairs. cand: (n_q, m) item indices."""
        Q = self.query_vecs(texts)
        out = np.zeros(cand.shape, np.float32)
        for i in range(len(texts)):
            out[i] = (self.W[cand[i]] @ Q[i].T).toarray().ravel()
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="work")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--k1", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--topk", type=int, default=300)
    args = ap.parse_args()
    set_seed(SEED)
    W = args.work_dir
    D = load_pkl(f"{W}/data.pkl")

    import bm25 as _mod  # instantiate via the module so the pickle is loadable from other scripts
    bm25 = _mod.BM25(args.k1, args.b).fit(D["item_texts"])
    bm25_title = _mod.BM25(args.k1, args.b).fit([m["title"] for m in D["metas"]])
    save_pkl(bm25, f"{W}/bm25_full.pkl")
    save_pkl(bm25_title, f"{W}/bm25_title.pkl")
    print("vocab size:", len(bm25.idf))

    for name, k in [("dense_train", 50), ("ltr", args.topk), ("test", args.topk)]:
        qs, gold, mask, _ = split_view(D, name)
        if name == "dense_train":
            # hard negatives for the bi-encoder: exclude nothing except the positive (handled later)
            mask = None
        idx, sc = bm25.search([query_text(q) for q in qs], k, mask)
        np.savez(f"{W}/bm25_{name}.npz", idx=idx, scores=sc)
        if gold is not None:
            print(f"[BM25] {name}: R@10={recall_at_k(idx, gold, 10):.4f}  "
                  f"R@100={recall_at_k(idx, gold, 100):.4f}  R@{k}={recall_at_k(idx, gold, k):.4f}")
        if name == "test":
            write_submission([q["query_id"] for q in qs],
                             [[D["item_ids"][j] for j in row[:10]] for row in idx],
                             f"{W}/submissions/sub_bm25.csv")

    # ---------------- review memory index (match against known reviews of training products) ----
    for name in ["ltr", "test"]:
        mem_bm25 = _mod.BM25(args.k1, args.b).fit(memory_texts(D, name))
        save_pkl(mem_bm25, f"{W}/bm25mem_{name}.pkl")
        qs, gold, mask, _ = split_view(D, name)
        idx, sc = mem_bm25.search([query_text(q) for q in qs], 100, mask)
        np.savez(f"{W}/bm25mem_{name}.npz", idx=idx, scores=sc)
        if gold is not None:
            seen = D["ltr_seen"]
            print(f"[BM25-memory] {name}: seen R@10={recall_at_k(idx[seen], gold[seen], 10):.4f}  "
                  f"unseen R@10={recall_at_k(idx[~seen], gold[~seen], 10):.4f}")
