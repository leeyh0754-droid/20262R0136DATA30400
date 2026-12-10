"""Print success / failure examples on the held-out split for the report's case study.
Usage: python src/case_study.py --work_dir work_v4 --scores work_v4/final_sub_ce_ltr.npz > case_study.txt
Reads only local files (no external services)."""
import argparse

import numpy as np

from common import SEED, load_pkl, memory_for, split_view

ap = argparse.ArgumentParser()
ap.add_argument("--work_dir", default="work_v4")
ap.add_argument("--scores", default="", help="held-out final scores (default: <work_dir>/final_sub_ce_ltr.npz)")
ap.add_argument("--n", type=int, default=3, help="examples per group")
ap.add_argument("--chars", type=int, default=250, help="characters shown per review")
args = ap.parse_args()
W = args.work_dir
D = load_pkl(f"{W}/data.pkl")
z = np.load(args.scores or f"{W}/final_sub_ce_ltr.npz")
order = np.argsort(-z["scores"], 1, kind="stable")
ranked = np.take_along_axis(z["idx"], order, 1)
qs, gold, _, rows = split_view(D, "ltr")
seen = D["ltr_seen"]
mem = memory_for(D, "ltr")
cats = D["categories"]


def show_item(i, tag):
    m = D["metas"][i]
    c = cats[D["train_cat"][list(D["gold"]).index(i)]] if i in set(D["gold"].tolist()) else "(unknown)"
    print(f"   {tag} {D['item_ids'][i]} | title: {m['title'][:120]}")
    print(f"        store: {m['store'] or '-'} | category: {c} | has description: {bool(m['description'])}"
          f" | known reviews: {'yes' if i in mem else 'no'}")


def show(qi, label):
    g = int(gold[qi])
    pos = np.where(ranked[qi] == g)[0]
    rank = int(pos[0]) + 1 if len(pos) else None
    print("=" * 100)
    print(f"[{label}] query {qs[qi]['query_id']} | {'seen' if seen[qi] else 'unseen'} product | "
          f"rank of correct product: {rank if rank else '> ' + str(ranked.shape[1])}")
    for k, r in enumerate(qs[qi]["reviews"]):
        print(f"   review {k + 1}: {r[:args.chars]}")
    show_item(g, "CORRECT  ")
    for k in range(3):
        show_item(int(ranked[qi, k]), f"pred #{k + 1}  ")


rng = np.random.RandomState(SEED)
hit1 = ranked[:, 0] == gold
miss10 = ~(ranked[:, :10] == gold[:, None]).any(1)
for label, mask in [("SUCCESS (rank 1)", hit1), ("FAILURE (not in top-10)", miss10)]:
    cand = np.where(mask)[0]
    for qi in rng.choice(cand, min(args.n, len(cand)), replace=False):
        show(int(qi), label)
print("=" * 100)
print(f"held-out: top-1 accuracy {hit1.mean():.3f}, Recall@10 {1 - miss10.mean():.3f}")
