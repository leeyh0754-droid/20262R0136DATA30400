"""Step 8. One-product-one-query post-processing (no GPU).
In train_gold every product appears in exactly one instance, so each product most likely appears in
at most one test query as well. When several test queries put the same product on top, at most one
of them can be right. We turn each query's scores into probabilities (softmax over its candidates)
and down-weight a product that is strongly claimed by many queries (Sinkhorn-style column
normalisation), then re-rank each query's candidates.
  adjusted(q, i) = p(q, i) / max(1, sum_q' p(q', i)) ** alpha  (capacity 1 per product; alpha = 0: off)"""
import argparse

import numpy as np

from common import load_pkl, recall_at_k, split_view, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--work_dir", default="work_v3")
ap.add_argument("--scores", required=True, help="npz with idx/scores (e.g. final_sub_ce_test.npz)")
ap.add_argument("--ltr_scores", default="", help="same for the held-out split (sanity check)")
ap.add_argument("--temp", type=float, default=1.0, help="softmax temperature on the ranking scores")
ap.add_argument("--alpha", type=float, default=1.0, help="strength of the column normalisation")
ap.add_argument("--iters", type=int, default=1, help="Sinkhorn iterations")
ap.add_argument("--out_name", default="sub_pp")
args = ap.parse_args()
D = load_pkl(f"{args.work_dir}/data.pkl")


def adjust(idx, sc):
    valid = idx >= 0
    z = np.where(valid, sc / args.temp, -np.inf)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    q = p.copy()
    flat = np.where(valid, idx, 0)
    for _ in range(args.iters):
        col = np.bincount(flat[valid], weights=q[valid], minlength=len(D["item_ids"]))
        q = np.where(valid, q / np.maximum(col[flat], 1.0) ** args.alpha, 0)   # only over-claimed products (capacity 1)
        q /= q.sum(1, keepdims=True)                     # rows sum to 1 again
    order = np.argsort(-q, 1, kind="stable")
    return np.take_along_axis(idx, order, 1)


if args.ltr_scores:
    z = np.load(args.ltr_scores)
    _, gold, _, _ = split_view(D, "ltr")
    before = recall_at_k(np.take_along_axis(z["idx"], np.argsort(-z["scores"], 1, kind="stable"), 1), gold)
    after = recall_at_k(adjust(z["idx"], z["scores"]), gold)
    print(f"[held-out] R@10 before {before:.4f} -> after {after:.4f} (few collisions here; should not drop)")

z = np.load(args.scores)
base = np.take_along_axis(z["idx"], np.argsort(-z["scores"], 1, kind="stable"), 1)
top = adjust(z["idx"], z["scores"])
dup = lambda t: np.mean(np.bincount(t[:, 0], minlength=len(D["item_ids"]))[t[:, 0]] > 1)
print(f"[test] queries sharing their top-1 product: before {dup(base):.3f} -> after {dup(top):.3f}; "
      f"top-1 changed for {np.mean(base[:, 0] != top[:, 0]):.3f}")
qs, _, _, _ = split_view(D, "test")
write_submission([q["query_id"] for q in qs], [[D["item_ids"][j] for j in row[:10]] for row in top],
                 f"{args.work_dir}/submissions/{args.out_name}.csv")
