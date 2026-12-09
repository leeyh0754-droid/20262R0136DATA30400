"""Bi-encoder used for dense retrieval (lectures 10-11).
Product side : [title | store | features | description] -> BERT -> mean pooling -> L2 norm
Review side  : each of the 5 reviews encoded separately -> mean pooling -> average of the 5 vectors
               -> L2 norm  ("multi-review mean" query representation; avoids truncating 5 reviews
               into a single 512-token window)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class BiEncoder(nn.Module):
    def __init__(self, model_name, q_max_len=128, d_max_len=256):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        self.q_max_len, self.d_max_len = q_max_len, d_max_len

    @property
    def device(self):
        return next(self.parameters()).device

    def _embed(self, texts, max_len):
        enc = self.tok(texts, padding=True, truncation=True, max_length=max_len,
                       return_tensors="pt").to(self.device)
        out = self.bert(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
        return (out * m).sum(1) / m.sum(1).clamp(min=1e-6)          # mean pooling

    def encode_docs(self, texts):
        return F.normalize(self._embed(texts, self.d_max_len), dim=-1)

    def encode_queries(self, review_lists):
        """review_lists: list of lists (5 reviews each)."""
        flat, owner = [], []
        for i, revs in enumerate(review_lists):
            revs = [r for r in revs if r] or [""]
            flat.extend(revs)
            owner.extend([i] * len(revs))
        e = F.normalize(self._embed(flat, self.q_max_len), dim=-1)
        owner = torch.tensor(owner, device=e.device)
        agg = torch.zeros(len(review_lists), e.size(1), device=e.device, dtype=e.dtype)
        agg.index_add_(0, owner, e)
        return F.normalize(agg, dim=-1)

    def save(self, path):
        self.bert.save_pretrained(path)
        self.tok.save_pretrained(path)


@torch.no_grad()
def encode_all_docs(model, texts, bs=128):
    model.eval()
    out = []
    for s in tqdm(range(0, len(texts), bs), desc="encode products"):
        with torch.autocast("cuda", enabled=model.device.type == "cuda"):
            out.append(model.encode_docs(texts[s:s + bs]).float().cpu())
    return torch.cat(out).numpy().astype(np.float32)


@torch.no_grad()
def encode_all_queries(model, review_lists, bs=32):
    model.eval()
    out = []
    for s in tqdm(range(0, len(review_lists), bs), desc="encode reviews"):
        with torch.autocast("cuda", enabled=model.device.type == "cuda"):
            out.append(model.encode_queries(review_lists[s:s + bs]).float().cpu())
    return torch.cat(out).numpy().astype(np.float32)


def dense_search(q_emb, d_emb, k, mask=None, bs=1024, device=None):
    """Exact inner-product search (50k products fit in memory, so no ANN index is needed)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    D = torch.from_numpy(d_emb).to(device)
    m = None if mask is None else torch.from_numpy(mask).to(device)
    idx_all, sc_all = [], []
    for s in range(0, len(q_emb), bs):
        S = torch.from_numpy(q_emb[s:s + bs]).to(device) @ D.T
        if m is not None:
            S = S.masked_fill(~m[None, :], float("-inf"))
        sc, idx = S.topk(min(k, S.size(1)), dim=1)
        idx_all.append(idx.cpu().numpy())
        sc_all.append(sc.cpu().numpy())
    return np.vstack(idx_all), np.vstack(sc_all)
