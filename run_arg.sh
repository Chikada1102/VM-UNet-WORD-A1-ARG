#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 WORD_HD95_WORKERS=4 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
out="${OUT:-runs/arg}"
args=(--variant arg --data-root data/WORD/processed --output "$out" --input-size 512 --eval-batch 2 --seed 42)
train=(--audit-relations --pretrained pre_trained_weights/vmamba_small_e238_ema.pth --amp --epochs 300 --steps-per-epoch 100 --batch-size 4 --accum-steps 2 --lr 0.0003 --warmup-epochs 5 --val-interval 10 --save-interval 10)
case "${1:-train}" in
  train) exec python -u train_word_boundary.py --mode train "${args[@]}" "${train[@]}" ;;
  smoke) exec python -u train_word_boundary.py --mode train "${args[@]}" "${train[@]}" --smoke-test ;;
  test) exec python -u train_word_boundary.py --mode test "${args[@]}" --checkpoint "${CHECKPOINT:-$out/best.pt}" --save-predictions ;;
  *) echo "Usage: bash run_arg.sh [smoke|train|test]" >&2; exit 2 ;;
esac
