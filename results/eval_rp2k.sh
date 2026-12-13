#!/usr/bin/env bash
# Ewaluacja k-NN + sonda liniowa na zbiorze rp2k.
# Wyniki (metryki) dopisywane do CSV: ../csv/eval_rp2k.csv
# Użycie: ./eval_rp2k.sh [ścieżka_do_enkodera.pt]   (brak = pretrained DINOv3)
set -euo pipefail
cd "$(dirname "$0")"

DATA_ROOT="/data/rp2k_no_duplicates_N_50_M_120"
CSV_OUT="../csv/eval_rp2k.csv"
GPU="${GPU:-0}"
MODEL="${1:-}"

TAG="rp2k"
[[ -n "$MODEL" ]] && TAG="rp2k_$(basename "$MODEL" | sed 's/\.[^.]*$//')"

python knn_probe_eval.py \
    --data_root "$DATA_ROOT" \
    -g "$GPU" \
    ${MODEL:+-m "$MODEL"} \
    -t "$TAG" \
    --csv "$CSV_OUT" \
    "$@"