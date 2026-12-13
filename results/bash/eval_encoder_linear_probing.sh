#!/bin/bash

MODELS_DIR="../modele"
LOGS_DIR="../logs/lp_accuracies"

mkdir -p "$LOGS_DIR"

for model in "$MODELS_DIR"/best_encoder_dinov3_finetune_*.pt; do
    model_name=$(basename "$model" .pt)
    log_file="$LOGS_DIR/${model_name}.txt"

    echo "Uruchamiam dla modelu: $model_name"

    python linear_probe.py \
        --model "$model" \
        --dataset rp2k \
        > "$log_file"
done