"""Shared utilities: seeding, robust data loading, text building, evaluation, submission writing."""
import json
import os
import pickle
import random
import re
from pathlib import Path

import numpy as np

SEED = 42


def set_seed(seed: int = SEED):
    """Fix all random seeds (required by the assignment for reproducibility)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Loading (robust to JSON list / dict / JSON-lines layouts)
# ---------------------------------------------------------------------------
def load_json_any(path):
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:  # JSON lines
        return [json.loads(line) for line in txt.splitlines() if line.strip()]


def _as_records(obj, id_key):
    """Turn {id: {...}} or [{...}] into a list of dicts that contain id_key."""
    if isinstance(obj, dict):
        # maybe {"data": [...]}
        if len(obj) == 1 and isinstance(next(iter(obj.values())), list):
            return next(iter(obj.values()))
        recs = []
        for k, v in obj.items():
            v = dict(v) if isinstance(v, dict) else {"value": v}
            v.setdefault(id_key, k)
            recs.append(v)
        return recs
    return list(obj)


def _to_text(x):
    if x is None:
        return ""
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, (list, tuple)):
        return " ".join(_to_text(t) for t in x if _to_text(t))
    if isinstance(x, dict):
        return " ".join(f"{k}: {_to_text(v)}" for k, v in x.items() if _to_text(v))
    return str(x)


def clean(text: str) -> str:
    text = re.sub(r"\[\[VIDEOID:[^\]]*\]\]", " ", text)  # video placeholders in reviews
    text = re.sub(r"<[^>]+>", " ", text)          # strip html tags (e.g. <br />)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_catalog(path):
    """Returns (item_ids, metas) where metas[i] = dict(title, store, features, description)."""
    recs = _as_records(load_json_any(path), "item_id")
    item_ids, metas = [], []
    for r in recs:
        item_ids.append(str(r["item_id"]))
        metas.append({
            "title": clean(_to_text(r.get("title"))),
            "store": clean(_to_text(r.get("store"))),
            "features": clean(_to_text(r.get("features"))),
            "description": clean(_to_text(r.get("description"))),
        })
    return item_ids, metas


def item_text(meta, max_chars=2000):
    """Product document used by every retriever. Title first: it is the most informative field."""
    parts = [meta["title"]]
    if meta["store"]:
        parts.append(f"Store: {meta['store']}")
    if meta["features"]:
        parts.append(meta["features"])
    if meta["description"]:
        parts.append(meta["description"])
    return " | ".join(p for p in parts if p)[:max_chars]


_REVIEW_TEXT_KEYS = ["title", "summary", "text", "review_text", "reviewText", "body", "content"]


def _review_to_text(r):
    if isinstance(r, str):
        return clean(r)
    if isinstance(r, dict):
        parts = [_to_text(r[k]) for k in _REVIEW_TEXT_KEYS if k in r and _to_text(r[k])]
        if not parts:  # unknown schema: keep every string field except ids / numbers
            parts = [v for k, v in r.items() if isinstance(v, str) and "id" not in k.lower()]
        return clean(". ".join(parts))
    return clean(_to_text(r))


def load_instances(path):
    """Returns list of dicts: query_id, reviews (list[str]), item_id (or None), category_path (or None)."""
    recs = _as_records(load_json_any(path), "query_id")
    out = []
    for r in recs:
        rev_key = next((k for k in r if "review" in k.lower() and isinstance(r[k], list)), None)
        if rev_key is None:
            rev_key = next(k for k in r if isinstance(r[k], list))
        cat = r.get("category_path")
        if isinstance(cat, list):
            cat = " > ".join(map(str, cat))
        out.append({
            "query_id": str(r["query_id"]),
            "reviews": [_review_to_text(x) for x in r[rev_key]],
            "item_id": str(r["item_id"]) if r.get("item_id") is not None else None,
            "category_path": cat,
        })
    return out


def load_taxonomy(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def norm_path(p: str) -> str:
    return " > ".join(t.strip() for t in re.split(r">", p) if t.strip())


from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # noqa: E402

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str):
    """Lowercase -> alphanumeric tokens -> stopword removal. Numbers are kept on purpose:
    sizes / model numbers / counts ("12 pack", "4k") are strong product identifiers."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


def query_text(inst):
    """All five reviews concatenated (used by lexical models)."""
    return " ".join(inst["reviews"])


# ---------------------------------------------------------------------------
# Pickle helpers
# ---------------------------------------------------------------------------
def save_pkl(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Evaluation & submission
# ---------------------------------------------------------------------------
def recall_at_k(ranked_idx, gold_idx, k=10):
    """ranked_idx: (n_q, >=k) array of item indices; gold_idx: (n_q,) array."""
    ranked_idx = np.asarray(ranked_idx)[:, :k]
    return float((ranked_idx == np.asarray(gold_idx)[:, None]).any(1).mean())


def write_submission(query_ids, ranked_item_ids, out_path):
    """Kaggle format (from the provided dummy baseline):
    query_id,item_id_1,...,item_id_10  - one row per test instance, original order, best first."""
    import csv
    for row in ranked_item_ids:
        assert len(row) == 10 and len(set(row)) == 10, "each row needs 10 distinct ids"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, 11)])
        for q, row in zip(query_ids, ranked_item_ids):
            w.writerow([q] + list(row))
    print(f"[submission] wrote {len(query_ids)} rows -> {out_path}")


def split_view(D, name):
    """Returns (queries, gold_idx or None, candidate mask or None, train-row indices or None)."""
    if name == "test":
        return D["test"], None, D["mask_test"], None
    rows = np.where(D["split"] == name)[0]
    mask = D["mask_ltr"] if name == "ltr" else None
    return [D["train"][i] for i in rows], D["gold"][rows], mask, rows


def memory_for(D, split):
    """{item index: list of known reviews} visible when ranking queries of this split."""
    return D["mem_test"] if split == "test" else D["mem_eval"]


def memory_texts(D, split):
    mem = memory_for(D, split)
    return [" ".join(mem[i]) if i in mem else "" for i in range(len(D["item_ids"]))]


def topk_masked(scores, k, mask=None):
    """scores: (n_q, n_items) numpy; mask: bool (n_items,) True = allowed candidate."""
    if mask is not None:
        scores = np.where(mask[None, :], scores, -np.inf)
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, 1)
    order = np.argsort(-part_scores, axis=1)
    return np.take_along_axis(part, order, 1), np.take_along_axis(part_scores, order, 1)
