# DATA304 Final Project — Which Product Are These Reviews About?

Given five reviews of one product, retrieve the top-10 candidate products from a 50,000-item catalog
(metric: Recall@10).

## Pipeline

```
5 reviews ──┬─> BM25 (full doc + title)  ──┐
            ├─> fine-tuned bi-encoder  ────┼─> candidate union (top-100 + top-100)
            │   (5 reviews encoded separately, mean-pooled)
            ├─> review memory: BM25 / dense match against the known reviews of training products
            └─> review→category classifier ┐
catalog ────┬─> BM25 index / dense index    │
            └─> product→category classifier (+ self-training)
                                              ▼
         LightGBM LambdaRank re-ranker (BM25, dense cosine, ranks, RRF, category agreement,
         store mention, title overlap, metadata completeness)  ──>  top-10 product IDs
                                              │
         confident test predictions ──> pseudo-labels ──> 2nd bi-encoder round (self-training)
```

| Step | Script | Lecture topic |
|---|---|---|
| 0 | `src/prepare.py` | data loading, held-out split, candidate pool |
| 1 | `src/bm25.py` | lexical retrieval (BM25) |
| 2 | `src/dense_search.py --tag zeroshot` | dense retrieval with a pre-trained encoder |
| 3 | `src/train_dense.py` | learning to rank: list-wise softmax loss, in-batch + BM25 hard negatives, review dropout |
| 4 | `src/category.py` | text classification, limited labels / self-training, category taxonomy |
| 5 | `src/rerank.py` | multi-stage ranking, LambdaRank, hybrid fusion (RRF / interpolation) |
| 6 | `train_dense.py --pseudo` | self-training with pseudo-labelled test queries (optional, `SELF_TRAIN=1`; no gain) |
| 7 | `src/cross_encoder.py` | cross-encoder re-ranking of the stage-1 top-50 + 2nd LambdaRank |
| 8 | `src/postprocess.py` | one-product-one-query post-processing (Sinkhorn-style, capacity 1 per product) |

**Review memory.** About half of the test instances describe products that also appear in
`train_gold.json` (verified on Kaggle: removing training products from the candidate pool halved
every score). For those products the five training reviews are known, so each query is also
matched against them (BM25 over concatenated reviews + dense similarity of review embeddings).
The bi-encoder gets an extra contrastive loss between two disjoint review groups of the same
product (2/3 split) so that it learns review-to-review matching. On the held-out split, half of
the queries simulate seen products (2 reviews go to memory, 3 remain as the query).

## Reproducing the results

### 1. Repository layout
```
20262R0136DATA30400/
├── data/                     # provided data (included in this repository)
│   ├── catalog.json
│   ├── train_gold.json
│   ├── test_queries.json
│   └── category_taxonomy.txt
├── src/                      # all code (see the pipeline table above)
├── run_all.sh                # runs the whole pipeline end-to-end
├── sagemaker_run.ipynb       # same thing as a notebook (AWS SageMaker)
└── requirements.txt
```

### 2. Environment
* Python 3.10, one NVIDIA GPU with >= 16 GB memory (we used AWS SageMaker `ml.g6.2xlarge`, NVIDIA L4 24 GB).
* `pip install -r requirements.txt`
* Pre-trained checkpoints are downloaded automatically from Hugging Face on the first run.

### 3. Run
```bash
git clone https://github.com/<YOUR_GITHUB_ID>/20262R0136DATA30400.git
cd 20262R0136DATA30400
pip install -r requirements.txt
STUDENT_ID=2024320377 bash run_all.sh
```
The final submission is written to `2024320377_final.csv` in the repository root (identical to
`work_v2/submissions/sub_ce.csv`). Every intermediate submission used in the report table is in
`work_v2/submissions/`. Total run time on one L4 GPU: about X h (fill in).

### 4. Exact reproduction with our trained models (optional, skips GPU training)
GPU training can differ very slightly between runs. To reproduce our Kaggle score exactly,
download our fine-tuned models and put them in `work_v2/` before running `run_all.sh`;
steps whose outputs already exist are skipped automatically.

* `work_v2/biencoder_ft/` : <Google Drive link>
* `work_v2/ce_model/`     : <Google Drive link>

### 5. Reproducibility notes
* All random seeds are fixed to 42 (`src/common.py::set_seed`); cuDNN is set to deterministic mode;
  LightGBM runs with `deterministic=True`.
* `run_all.sh` skips steps whose outputs exist; `FORCE=1 bash run_all.sh` re-runs everything.

## Models and data

* Pre-trained encoder: `sentence-transformers/msmarco-distilbert-cos-v5` (trained on MS MARCO only,
  no Amazon product data). Only the provided files are used.
* No LLM API calls are made.

## Held-out results (3,000 training instances held out) and Kaggle results

| Method | Held-out R@10 | Kaggle R@10 |
|---|---|---|
| BM25 | 0.3820 | 0.44052 |
| Dense retrieval (zero-shot) | | |
| Dense + learning-to-rank fine-tuning | | |
| Hybrid RRF | | |
| BM25 + memory + category + LambdaRank (CPU only) | 0.5067 | |
| + LambdaRank re-ranker | 0.6414 (test-like) | 0.62654 |
| + cross-encoder (MiniLM-L-12, top-50, no review memory in CE input) | 0.6629 (test-like) | 0.67448 |
| + one-product-one-query post-processing | - | 0.68899 |
| + self-training round | | |
