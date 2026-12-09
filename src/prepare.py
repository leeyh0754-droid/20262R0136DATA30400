"""Step 0. Load raw data, print diagnostics, split train_gold into
   - dense_train : used to fine-tune the bi-encoder and the category classifiers
   - ltr         : held-out split = local validation set AND training data for the LTR re-ranker
and build the candidate masks."""
import argparse
from collections import Counter

import numpy as np

from common import (SEED, item_text, load_catalog, load_instances, load_taxonomy, norm_path,
                    save_pkl, set_seed)

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="data")
ap.add_argument("--work_dir", default="work")
ap.add_argument("--n_ltr", type=int, default=3000, help="size of held-out split")
ap.add_argument("--exclude_train_items", type=int, default=0,
                help="1 = remove training products from the test candidate pool. Kaggle showed this is WRONG "
                     "(about half of the test products also appear in train_gold), so keep 0.")
ap.add_argument("--seen_frac", type=float, default=0.5,
                help="fraction of held-out queries simulated as 'seen products' (product has known reviews)")
ap.add_argument("--n_mem", type=int, default=2, help="reviews moved to memory for simulated seen queries")
args = ap.parse_args()
set_seed(SEED)

item_ids, metas = load_catalog(f"{args.data_dir}/catalog.json")
train = load_instances(f"{args.data_dir}/train_gold.json")
test = load_instances(f"{args.data_dir}/test_queries.json")
taxonomy = [norm_path(p) for p in load_taxonomy(f"{args.data_dir}/category_taxonomy.txt")]
id2idx = {iid: i for i, iid in enumerate(item_ids)}

# ---------------- diagnostics ----------------
print(f"catalog={len(item_ids)}  train={len(train)}  test={len(test)}  taxonomy={len(taxonomy)}")
cnt = Counter(t["item_id"] for t in train)
print(f"unique train products={len(cnt)}  products appearing >1 time={sum(c > 1 for c in cnt.values())}")
missing = sum(t["item_id"] not in id2idx for t in train)
print(f"train item_ids missing from catalog={missing}")
print("reviews per instance:", Counter(len(t["reviews"]) for t in train + test).most_common(3))
cats = Counter(norm_path(t["category_path"]) for t in train)
print(f"distinct category paths in train={len(cats)}  in taxonomy={len(set(cats) & set(taxonomy))}")
empty = {f: sum(not m[f] for m in metas) for f in ["title", "store", "features", "description"]}
print("empty metadata fields:", empty)
print("example review:", train[0]["reviews"][0][:200])
print("example item  :", item_text(metas[id2idx[train[0]['item_id']]])[:200])

# ---------------- split ----------------
rng = np.random.RandomState(SEED)
perm = rng.permutation(len(train))
ltr_set = set(perm[: args.n_ltr].tolist())
split = np.array(["ltr" if i in ltr_set else "dense_train" for i in range(len(train))])

gold = np.array([id2idx[t["item_id"]] for t in train])
n = len(item_ids)
mask_test = np.ones(n, bool)
mask_ltr = np.ones(n, bool)
if args.exclude_train_items:
    mask_test[gold] = False                       # all 20k training products
    mask_ltr[gold[split == "dense_train"]] = False  # mimic the test setting on the held-out split
print(f"candidate pool: test={mask_test.sum()}  ltr={mask_ltr.sum()}")

# ---------------- review memory ("seen products") ----------------
# Test-time: every training product has 5 known reviews (memory) -> test reviews can be matched against them.
# Held-out simulation: for seen_frac of held-out queries, n_mem reviews go to memory and the rest is the query.
ltr_rows = np.where(split == "ltr")[0]
seen_rows = set(rng.choice(ltr_rows, int(len(ltr_rows) * args.seen_frac), replace=False).tolist())
mem_eval, mem_test = {}, {}
for i, t in enumerate(train):
    mem_test[int(gold[i])] = list(t["reviews"])
    if split[i] == "dense_train":
        mem_eval[int(gold[i])] = list(t["reviews"])
    elif i in seen_rows:
        revs = list(t["reviews"])
        order = rng.permutation(len(revs))
        mem_eval[int(gold[i])] = [revs[j] for j in order[:args.n_mem]]
        t = dict(t)
        t["reviews"] = [revs[j] for j in order[args.n_mem:]]
        train[i] = t
ltr_seen = np.array([i in seen_rows for i in ltr_rows])
print(f"memory: eval={len(mem_eval)} products, test={len(mem_test)} products; "
      f"held-out seen-simulated queries={ltr_seen.sum()}/{len(ltr_rows)}")

cat2id = {c: i for i, c in enumerate(taxonomy)}
for c in cats:  # in case some train paths are not literally in the taxonomy file
    cat2id.setdefault(c, len(cat2id))
train_cat = np.array([cat2id[norm_path(t["category_path"])] for t in train])
known_cat_test = {int(g): int(c) for g, c in zip(gold, train_cat)}
known_cat_eval = {int(gold[i]): int(train_cat[i]) for i in range(len(train))
                  if split[i] == "dense_train" or i in seen_rows}

save_pkl({
    "item_ids": item_ids,
    "metas": metas,
    "item_texts": [item_text(m) for m in metas],
    "train": train, "test": test,
    "split": split, "gold": gold, "train_cat": train_cat,
    "categories": list(cat2id.keys()),
    "mask_test": mask_test, "mask_ltr": mask_ltr,
    "mem_eval": mem_eval, "mem_test": mem_test, "ltr_seen": ltr_seen,
    "known_cat_eval": known_cat_eval, "known_cat_test": known_cat_test,
}, f"{args.work_dir}/data.pkl")
print("saved", f"{args.work_dir}/data.pkl")
