#!/usr/bin/env bash
# Reproduces the final Kaggle submission end-to-end.  Usage:  bash run_all.sh
# Finished steps are skipped when their output exists (safe to re-run after an interruption).
# FORCE=1 bash run_all.sh  re-runs everything from scratch.
set -euo pipefail

STUDENT_ID="${STUDENT_ID:-20XXXXXXXX}"                              # <- your student ID
MODEL="${MODEL:-sentence-transformers/msmarco-distilbert-cos-v5}"   # MS MARCO only (no Amazon data)
DATA="${DATA:-data}"
WORK="${WORK:-work_v3}"                                            # v3 = v2 + training on held-out seen-product memory
SELF_TRAIN="${SELF_TRAIN:-0}"                                       # 1 = 2nd round with pseudo-labels (gave no gain)
CE_MODEL="${CE_MODEL:-cross-encoder/ms-marco-MiniLM-L-12-v2}"      # MS MARCO only
CE_TOPK="${CE_TOPK:-50}"
CE_EPOCHS="${CE_EPOCHS:-2}"
CE_NMEM="${CE_NMEM:-0}"                                            # 0 = no known reviews in the CE input (avoids train-product bias)
EPOCHS="${EPOCHS:-3}"
BS="${BS:-32}"
N_LTR="${N_LTR:-3000}"                                              # held-out split size
FORCE="${FORCE:-0}"

mkdir -p "$WORK/submissions"

step() {  # step <name> <output that marks completion> <command...>
  local name="$1" out="$2"; shift 2
  if [ "$FORCE" != "1" ] && [ -e "$out" ]; then
    echo "== skip: $name (found $out) =="
  else
    echo "== $name =="
    "$@"
  fi
}

step "0. prepare" "$WORK/data.pkl" \
  python src/prepare.py --data_dir "$DATA" --work_dir "$WORK" --n_ltr "$N_LTR"
step "1. BM25" "$WORK/bm25mem_test.npz" \
  python src/bm25.py --work_dir "$WORK"
step "2. dense retrieval (zero-shot)" "$WORK/densemem_zeroshot_test.npz" \
  python src/dense_search.py --work_dir "$WORK" --model "$MODEL" --tag zeroshot
step "3a. fine-tune bi-encoder (learning to rank)" "$WORK/biencoder_ft/DONE" \
  python src/train_dense.py --work_dir "$WORK" --model "$MODEL" --out "$WORK/biencoder_ft" \
         --epochs "$EPOCHS" --bs "$BS"
step "3b. dense retrieval (fine-tuned)" "$WORK/densemem_ft_test.npz" \
  python src/dense_search.py --work_dir "$WORK" --model "$WORK/biencoder_ft" --tag ft
step "4. category classifiers" "$WORK/cat_p_test.npy" \
  python src/category.py --work_dir "$WORK"
step "5. LambdaRank re-ranking" "$WORK/stage1_sub_round1_test.npz" \
  python src/rerank.py --work_dir "$WORK" --dense_tags ft,zeroshot --out_name sub_round1
FINAL="$WORK/submissions/sub_round1.csv"

if [ "$SELF_TRAIN" = "1" ]; then
  step "6a. self-training: fine-tune with pseudo-labels" "$WORK/biencoder_ft2/DONE" \
    python src/train_dense.py --work_dir "$WORK" --model "$MODEL" --out "$WORK/biencoder_ft2" \
           --epochs "$EPOCHS" --bs "$BS" --pseudo "$WORK/pseudo_test.json"
  step "6b. dense retrieval (round 2)" "$WORK/densemem_ft2_test.npz" \
    python src/dense_search.py --work_dir "$WORK" --model "$WORK/biencoder_ft2" --tag ft2
  step "6c. LambdaRank re-ranking (round 2)" "$WORK/stage1_sub_round2_test.npz" \
    python src/rerank.py --work_dir "$WORK" --dense_tags ft2,zeroshot --out_name sub_round2
  FINAL="$WORK/submissions/sub_round2.csv"
fi

STAGE1="$(basename "$FINAL" .csv)"
step "7a. cross-encoder fine-tuning" "$WORK/ce_model/DONE" \
  python src/cross_encoder.py --work_dir "$WORK" --do train --model "$CE_MODEL" --epochs "$CE_EPOCHS" --stage1 "$STAGE1" --n_mem "$CE_NMEM"
step "7b. cross-encoder scoring" "$WORK/ce_${STAGE1}_test.npy" \
  python src/cross_encoder.py --work_dir "$WORK" --do score --stage1 "$STAGE1" --topk "$CE_TOPK" --n_mem "$CE_NMEM"
step "7c. stage-1 + cross-encoder LambdaRank" "$WORK/final_sub_ce_test.npz" \
  python src/cross_encoder.py --work_dir "$WORK" --do combine --stage1 "$STAGE1" --topk "$CE_TOPK" --out_name sub_ce
step "8. one-product-one-query post-processing" "$WORK/submissions/sub_final_pp.csv" \
  python src/postprocess.py --work_dir "$WORK" --scores "$WORK/final_sub_ce_test.npz" \
         --ltr_scores "$WORK/final_sub_ce_ltr.npz" --temp 0.5 --alpha 2 --iters 5 --out_name sub_final_pp
FINAL="$WORK/submissions/sub_final_pp.csv"

cp "$FINAL" "${STUDENT_ID}_final.csv"
echo "Final submission -> ${STUDENT_ID}_final.csv"
