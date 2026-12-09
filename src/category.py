"""Step 5. Category signal (lectures 5-8 text classification + limited labels / self-training).
The catalog has no categories, but 20k training products do (via train_gold.json).
 (a) product classifier : product metadata -> 500 leaf categories, trained on labelled products,
                          then one round of self-training (pseudo-labels on unlabelled products)
 (b) review classifier  : 5 reviews -> 500 leaf categories
Re-ranking feature: category agreement  p(c | reviews) . p(c | product)  at leaf and top level."""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer

from common import SEED, load_pkl, query_text, set_seed, split_view, tokenize

ap = argparse.ArgumentParser()
ap.add_argument("--work_dir", default="work")
ap.add_argument("--max_features", type=int, default=60000)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--self_train_thr", type=float, default=0.9)
args = ap.parse_args()
set_seed(SEED)
W = args.work_dir
D = load_pkl(f"{W}/data.pkl")
C = len(D["categories"])
device = "cuda" if torch.cuda.is_available() else "cpu"


class SparseLinear(nn.Module):
    """Softmax regression on sparse TF-IDF input (EmbeddingBag = efficient sparse matmul)."""
    def __init__(self, V, C):
        super().__init__()
        self.emb = nn.EmbeddingBag(V, C, mode="sum")
        nn.init.zeros_(self.emb.weight)   # default N(0,1) init is far too large for a linear model
        self.bias = nn.Parameter(torch.zeros(C))

    def forward(self, X):  # X: scipy csr batch
        X = X.tocsr()
        idx = torch.from_numpy(X.indices.astype(np.int64)).to(device)
        off = torch.from_numpy(X.indptr[:-1].astype(np.int64)).to(device)
        w = torch.from_numpy(X.data.astype(np.float32)).to(device)
        return self.emb(idx, off, per_sample_weights=w) + self.bias


def train_clf(X, y, epochs, X_val=None, y_val=None, bs=256, lr=1e-2, wd=1e-6):
    set_seed(SEED)
    model = SparseLinear(X.shape[1], C).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.RandomState(SEED)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(X.shape[0])
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            loss = F.cross_entropy(model(X[b]), torch.from_numpy(y[b]).to(device), label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    if X_val is not None:
        acc = (predict(model, X_val).argmax(1) == y_val).mean()
        print(f"   held-out accuracy = {acc:.4f}")
    return model


@torch.no_grad()
def predict(model, X, bs=2048):
    model.eval()
    return np.vstack([F.softmax(model(X[s:s + bs]), -1).cpu().numpy() for s in range(0, X.shape[0], bs)])


# ---------------- (a) product-side classifier ----------------
train_rows = np.where(D["split"] == "dense_train")[0]
ltr_rows = np.where(D["split"] == "ltr")[0]
vec_i = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True,
                        min_df=2, max_features=args.max_features, dtype=np.float32)
Xi = vec_i.fit_transform(D["item_texts"]).tocsr()
lab_items, lab_y = D["gold"][train_rows], D["train_cat"][train_rows]
val_items, val_y = D["gold"][ltr_rows], D["train_cat"][ltr_rows]

print("[product classifier] supervised")
m = train_clf(Xi[lab_items], lab_y, args.epochs, Xi[val_items], val_y)
P = predict(m, Xi)
# self-training: add confident pseudo-labels for unlabelled products (excluding held-out products)
unl = np.setdiff1d(np.arange(Xi.shape[0]), np.concatenate([lab_items, val_items]))
conf, plab = P[unl].max(1), P[unl].argmax(1)
keep = conf >= args.self_train_thr
print(f"[product classifier] self-training with {keep.sum()} pseudo-labelled products")
rows = np.concatenate([lab_items, unl[keep]])
m = train_clf(Xi[rows], np.concatenate([lab_y, plab[keep]]), args.epochs, Xi[val_items], val_y)
p_item = predict(m, Xi)

# ---------------- (b) review-side classifier ----------------
vec_q = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True,
                        min_df=2, max_features=args.max_features, dtype=np.float32)
q_train = [query_text(D["train"][i]) for i in train_rows]
Xq = vec_q.fit_transform(q_train + [query_text(q) for q in D["test"]]).tocsr()  # test reviews allowed
Xq_train = Xq[:len(q_train)]
ltr_qs, _, _, _ = split_view(D, "ltr")
Xq_ltr = vec_q.transform([query_text(q) for q in ltr_qs])
Xq_test = Xq[len(q_train):]
print("[review classifier]")
mq = train_clf(Xq_train, D["train_cat"][train_rows], args.epochs, Xq_ltr, val_y)

# categories of training products are KNOWN (train_gold) -> use them as one-hot rows
for name, known in [("ltr", D["known_cat_eval"]), ("test", D["known_cat_test"])]:
    p = p_item.copy()
    k = np.array(list(known.keys()))
    p[k] = 0
    p[k, np.array(list(known.values()))] = 1
    np.save(f"{W}/cat_p_item_{name}.npy", p.astype(np.float16))
np.save(f"{W}/cat_p_ltr.npy", predict(mq, Xq_ltr).astype(np.float16))
np.save(f"{W}/cat_p_test.npy", predict(mq, Xq_test).astype(np.float16))
print("saved category probabilities")
