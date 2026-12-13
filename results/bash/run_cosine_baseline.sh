#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Porównanie osadzeń nauczyciela PODSTAWOWEGO (pretrained DINOv3,
# --teacher_model niepodane) z:
#   1) uczniami destylowanymi metodą RSD bez regularyzacji (tbaseline, dw1/2/4),
#   2) modelami CNN uczonymi wyłącznie nadzorowanie, bez destylacji
#      (punkt odniesienia "zero transferu wiedzy").
# ============================================================

GPU=0
N_CLASSES=1076
OUT_DIR="../logs/dist"
mkdir -p "$OUT_DIR"

DISTILL_DIR="../modele/best/distill"
CNN_DIR="../modele/best/cnn"
CSV_OUT="${OUT_DIR}/cosine_baseline.csv"

declare -A ARCH_MAP=(
    ["resnet"]="resnet50"
    ["mobilenet"]="mobilenetv3"
)

ALPHAS=(1 2 4)

# --- 1) Uczniowie destylowani z nauczyciela bazowego (bez regularyzacji) ---
for file_arch in "${!ARCH_MAP[@]}"; do
    arch="${ARCH_MAP[$file_arch]}"

    for alpha in "${ALPHAS[@]}"; do
        student_path="${DISTILL_DIR}/best_${file_arch}_tbaselinedw${alpha}kd0_cls07.pt"

        if [[ ! -f "$student_path" ]]; then
            echo "!! Pominięto (brak pliku): $student_path"
            continue
        fi

        echo ">> [RSD baseline] Uczeń=${arch} | dw(alpha)=${alpha}"
        python teacher_student_cosine.py \
            --student_model "$student_path" \
            --arch "$arch" \
            --n_classes "$N_CLASSES" \
            --gpu "$GPU" \
			--n_classes 753 \
            --output_csv "$CSV_OUT"
    done
done

# --- 2) Modele nadzorowane bez destylacji (punkt odniesienia) ---
declare -A SUPERVISED=(
    ["resnet50"]="${CNN_DIR}/best_resnet50_pretrained_lr0.0001_wd0.0001.pt"
    ["mobilenetv3"]="${CNN_DIR}/best_mobilenetv3_pretrained_lr0.0001_wd0.0001.pt"
)

for arch in "${!SUPERVISED[@]}"; do
    student_path="${SUPERVISED[$arch]}"

    if [[ ! -f "$student_path" ]]; then
        echo "!! Pominięto (brak pliku): $student_path"
        continue
    fi

    echo ">> [Supervised, bez destylacji] Uczeń=${arch}"
    python teacher_student_cosine.py \
        --student_model "$student_path" \
        --arch "$arch" \
        --n_classes "$N_CLASSES" \
        --gpu "$GPU" \
        --output_csv "$CSV_OUT"
done

echo ""
echo "Gotowe. Wyniki w: ${CSV_OUT}"
