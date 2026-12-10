"""Step 3. Fine-tune the bi-encoder with learning to rank (lectures 10-11).
Objective : list-wise softmax (InfoNCE / contrastive) loss.
Candidates: positive product + in-batch negatives (other queries' positives)
            + BM25 hard negatives (lexically similar but wrong products).
Augmentation: review dropout - each review is dropped with prob p (at least 1 kept) and the order is
            shuffled, so the encoder learns to match products from any subset of the 5 reviews.
Optional self-training: --pseudo adds confidently-predicted test queries as extra positives."""
import argparse
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from common import SEED, load_pkl, recall_at_k, set_seed, split_view
from dense import BiEncoder, dense_search, encode_all_docs, encode_all_queries

ap = argparse.ArgumentParser()
ap.add_argument("--work_dir", default="work")
ap.add_argument("--model", required=True, help="pre-trained checkpoint to start from")
ap.add_argument("--out", default="work/biencoder_ft")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--tau", type=float, default=0.05, help="softmax temperature")
ap.add_argument("--n_hard", type=int, default=1, help="BM25 hard negatives per query")
ap.add_argument("--hard_range", type=int, default=30, help="sample hard negatives from BM25 top-N")
ap.add_argument("--review_dropout", type=float, default=0.2)
ap.add_argument("--q_max_len", type=int, default=128)
ap.add_argument("--d_max_len", type=int, default=256)
ap.add_argument("--pair_weight", type=float, default=1.0,
                help="weight of the review-group <-> review-group contrastive loss (0 = off). "
                     "Each training instance's reviews are split 2/3; the two halves are a positive pair, "
                     "which teaches the encoder to match new reviews to the known reviews of a product.")
ap.add_argument("--train_seen_mem", type=int, default=1,
                help="1 = also train on the memory reviews of held-out 'seen' products, so that held-out seen "
                     "products are products the model was trained on - exactly like test products that also "
                     "appear in train_gold (prevents a 'trained product = negative' bias in the re-rankers)")
ap.add_argument("--pseudo", default="", help="json file from rerank.py for self-training")
ap.add_argument("--n_eval", type=int, default=0, help="#held-out queries for per-epoch eval (0=all)")
ap.add_argument("--grad_ckpt", type=int, default=0)
args = ap.parse_args()
set_seed(SEED)
W = args.work_dir
D = load_pkl(f"{W}/data.pkl")
texts = D["item_texts"]
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- training examples ----------------
examples = []  # (reviews, positive item idx, hard-negative pool)
qs, gold, _, _ = split_view(D, "dense_train")
bm = np.load(f"{W}/bm25_dense_train.npz")["idx"]
for q, g, cand in zip(qs, gold, bm):
    examples.append((q["reviews"], int(g), [int(c) for c in cand[:args.hard_range] if c != g]))
if args.train_seen_mem:
    lq, lg, _, _ = split_view(D, "ltr")
    bm_l = np.load(f"{W}/bm25_ltr.npz")["idx"]
    n0 = len(examples)
    for i in np.where(D["ltr_seen"])[0]:
        g = int(lg[i])
        examples.append((D["mem_eval"][g], g, [int(c) for c in bm_l[i][:args.hard_range] if c != g]))
    print(f"added {len(examples) - n0} held-out seen-product memory queries")
if args.pseudo:
    pseudo = json.load(open(args.pseudo))
    bm_t = np.load(f"{W}/bm25_test.npz")["idx"]
    for p in pseudo:
        r, g = p["test_row"], p["item_idx"]
        examples.append((D["test"][r]["reviews"], g, [int(c) for c in bm_t[r][:args.hard_range] if c != g]))
    print(f"added {len(pseudo)} pseudo-labelled test queries")
print("training examples:", len(examples))


class PairDS(Dataset):
    def __len__(self):
        return len(examples)

    def __getitem__(self, i):
        revs, pos, pool = examples[i]
        revs = [r for r in revs if random.random() > args.review_dropout] or [random.choice(revs)]
        random.shuffle(revs)
        negs = random.sample(pool, min(args.n_hard, len(pool))) if pool else []
        while len(negs) < args.n_hard:  # rare: empty pool
            negs.append(random.randrange(len(texts)))
        allr = list(examples[i][0])
        random.shuffle(allr)
        k = max(1, len(allr) * 2 // 5)
        return revs, pos, negs, allr[:k], allr[k:] or allr[:1]


def collate(batch):
    return ([b[0] for b in batch], torch.tensor([b[1] for b in batch]), torch.tensor([b[2] for b in batch]),
            [b[3] for b in batch], [b[4] for b in batch])


g = torch.Generator()
g.manual_seed(SEED)
loader = DataLoader(PairDS(), batch_size=args.bs, shuffle=True, collate_fn=collate, generator=g,
                    num_workers=0, drop_last=True)

model = BiEncoder(args.model, args.q_max_len, args.d_max_len).to(device)
if args.grad_ckpt:
    model.bert.gradient_checkpointing_enable()
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
total = args.epochs * len(loader)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
use_amp = device == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

# held-out evaluation set
ev_qs, ev_gold, ev_mask, _ = split_view(D, "ltr")
if args.n_eval:
    ev_qs, ev_gold = ev_qs[:args.n_eval], ev_gold[:args.n_eval]


def evaluate():
    d_emb = encode_all_docs(model, texts)
    q_emb = encode_all_queries(model, [q["reviews"] for q in ev_qs])
    idx, _ = dense_search(q_emb, d_emb, 100, ev_mask)
    return recall_at_k(idx, ev_gold, 10), recall_at_k(idx, ev_gold, 100)


best = -1
for ep in range(1, args.epochs + 1):
    model.train()
    pbar = tqdm(loader, desc=f"epoch {ep}")
    for revs, pos, negs, grp_a, grp_b in pbar:
        doc_ids = torch.cat([pos, negs.reshape(-1)])                       # B + B*n_hard
        with torch.autocast("cuda", enabled=use_amp):
            q = model.encode_queries(revs)
            d = model.encode_docs([texts[i] for i in doc_ids.tolist()])
            logits = (q @ d.T).float() / args.tau
        # never treat a copy of the positive product as a negative (false-negative masking)
        same = (doc_ids[None, :] == pos[:, None]).to(logits.device)
        same[torch.arange(len(pos)), torch.arange(len(pos))] = False
        logits = logits.masked_fill(same, -1e4)
        loss = F.cross_entropy(logits, torch.arange(len(pos), device=logits.device))
        if args.pair_weight > 0:
            with torch.autocast("cuda", enabled=use_amp):
                qa, qb = model.encode_queries(grp_a), model.encode_queries(grp_b)
                pl = (qa @ qb.T).float() / args.tau
            same_p = (pos[None, :] == pos[:, None]).to(pl.device)
            same_p.fill_diagonal_(False)
            pl = pl.masked_fill(same_p, -1e4)
            lab = torch.arange(len(pos), device=pl.device)
            loss = loss + args.pair_weight * 0.5 * (F.cross_entropy(pl, lab) + F.cross_entropy(pl.T, lab))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    r10, r100 = evaluate()
    print(f"[epoch {ep}] held-out R@10={r10:.4f} R@100={r100:.4f}")
    if r10 > best:
        best = r10
        model.save(args.out)
        print("  saved best ->", args.out)
print("best held-out R@10:", best)
open(f"{args.out}/DONE", "w").write(f"best_r10={best}\n")  # marker used by run_all.sh to skip finished steps
