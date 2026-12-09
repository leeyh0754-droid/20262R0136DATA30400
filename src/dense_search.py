"""Step 2 / 4. Dense retrieval with a (pre-trained or fine-tuned) bi-encoder.
Usage:
  python dense_search.py --model <hf-name>          --tag zeroshot   # dense retrieval, no fine-tuning
  python dense_search.py --model work/biencoder_ft  --tag ft         # after learning-to-rank fine-tuning
Saves embeddings + top-K candidates, prints held-out Recall@10, writes a Kaggle submission."""
import argparse

import numpy as np
import torch

from common import SEED, load_pkl, memory_for, recall_at_k, set_seed, split_view, write_submission
from dense import BiEncoder, dense_search, encode_all_docs, encode_all_queries

ap = argparse.ArgumentParser()
ap.add_argument("--work_dir", default="work")
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--topk", type=int, default=300)
ap.add_argument("--q_max_len", type=int, default=128)
ap.add_argument("--d_max_len", type=int, default=256)
args = ap.parse_args()
set_seed(SEED)
W = args.work_dir
D = load_pkl(f"{W}/data.pkl")
device = "cuda" if torch.cuda.is_available() else "cpu"

model = BiEncoder(args.model, args.q_max_len, args.d_max_len).to(device)
d_emb = encode_all_docs(model, D["item_texts"])
np.save(f"{W}/emb_{args.tag}_items.npy", d_emb.astype(np.float16))

for name in ["ltr", "test"]:
    qs, gold, mask, _ = split_view(D, name)
    q_emb = encode_all_queries(model, [q["reviews"] for q in qs])
    np.save(f"{W}/emb_{args.tag}_{name}.npy", q_emb.astype(np.float16))
    idx, sc = dense_search(q_emb, d_emb, args.topk, mask)
    np.savez(f"{W}/dense_{args.tag}_{name}.npz", idx=idx, scores=sc)
    if gold is not None:
        print(f"[Dense-{args.tag}] {name}: R@10={recall_at_k(idx, gold, 10):.4f}  "
              f"R@100={recall_at_k(idx, gold, 100):.4f}  R@{args.topk}={recall_at_k(idx, gold, args.topk):.4f}")
    else:
        write_submission([q["query_id"] for q in qs],
                         [[D["item_ids"][j] for j in row[:10]] for row in idx],
                         f"{W}/submissions/sub_dense_{args.tag}.csv")

# ---------------- review memory: query-encoder embedding of each training product's known reviews --------
for name in ["ltr", "test"]:
    mem = memory_for(D, name)
    keys = sorted(mem)
    m_emb = np.zeros_like(d_emb)
    m_emb[keys] = encode_all_queries(model, [mem[k] for k in keys])
    np.save(f"{W}/emb_{args.tag}_mem_{name}.npy", m_emb.astype(np.float16))
    qs, gold, mask, _ = split_view(D, name)
    q_emb = np.load(f"{W}/emb_{args.tag}_{name}.npy").astype(np.float32)
    idx, sc = dense_search(q_emb, m_emb, 100, mask)
    np.savez(f"{W}/densemem_{args.tag}_{name}.npz", idx=idx, scores=sc)
    if gold is not None:
        seen = D["ltr_seen"]
        print(f"[Dense-memory-{args.tag}] {name}: seen R@10={recall_at_k(idx[seen], gold[seen], 10):.4f}")
