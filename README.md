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
| 7 | `src/cross_encoder.py` | cross-encoder re-ranking of the stage-1 top-30 + 2nd LambdaRank |

**Review memory.** About half of the test instances describe products that also appear in
`train_gold.json` (verified on Kaggle: removing training products from the candidate pool halved
every score). For those products the five training reviews are known, so each query is also
matched against them (BM25 over concatenated reviews + dense similarity of review embeddings).
The bi-encoder gets an extra contrastive loss between two disjoint review groups of the same
product (2/3 split) so that it learns review-to-review matching. On the held-out split, half of
the queries simulate seen products (2 reviews go to memory, 3 remain as the query).

## Reproducing the results

```bash
git clone https://github.com/<YOUR_GITHUB_ID>/20262R0136DATA30400.git
cd 20262R0136DATA30400
pip install -r requirements.txt
# put catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt into ./data
STUDENT_ID=<your id> bash run_all.sh
```

The final file `<STUDENT_ID>_final.csv` is written to the repository root; every intermediate
submission (BM25, zero-shot dense, fine-tuned dense, RRF, round 1 / round 2 re-ranker) is in
`work/submissions/`.

* Hardware used: AWS SageMaker ml.g6.2xlarge (1x NVIDIA L4 24GB). Total run time ≈ X h (fill in).
* On SageMaker, open `sagemaker_run.ipynb` (kernel `conda_pytorch`) and run the cells in order.
* `run_all.sh` skips steps whose outputs already exist; use `FORCE=1 bash run_all.sh` for a clean run.
* All seeds are fixed to 42 (`src/common.py::set_seed`); LightGBM runs with `deterministic=True`.
* Fine-tuned checkpoints (`work/biencoder_ft`, `work/biencoder_ft2`): <Google Drive link>.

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
| + cross-encoder | | |
| + self-training round | | |
