#!/usr/bin/env bash
# Pełna ablacja miejsca regularyzacji (nauczyciel × reg ucznia × miejsce), cuda:2.
# Użycie: ./run_ablation_gpu2.sh   |   SEEDS="0 1 2" ./run_ablation_gpu2.sh
set -u
cd "$(dirname "$0")"
trap 'kill 0' INT TERM

GPU="cuda:2"
SEEDS=(${SEEDS:-0})
ARCHS=(resnet50 mobilenetv3)
TEACHERS=(dino sigreg vicreg arcface)
REGS=(sigreg vicreg)
TARGETS=(backbone proj both)
OUT="$HOME/modele/best/distill/ablation"
ENC="$HOME/modele/best/encoder"

declare -A TEACHER LAM
TEACHER[sigreg]="$ENC/best_encoder_dino_ft_proj_sigreg_embedding_cls0.70_ft4_lr5e-05_lam0.1.pt"
TEACHER[vicreg]="$ENC/best_encoder_dino_ft_proj_vicreg_embedding_g1.0_mu25.0_nu1.0_cls0.70_ft4_lr5e-05_lam0.1.pt"
TEACHER[arcface]="$ENC/best_encoder_dino_ft_proj_sigreg_head_arcface_s30.0_m0.5_cls0.70_ft4_lr5e-05_lam0.001.pt"
LAM[none]=0
LAM[sigreg]=0.001   # najlepsze wartości z tabel (backbone)
LAM[vicreg]=0.01

run() {  # arch teacher reg target seed
  local arch=$1 tname=$2 reg=$3 target=$4 seed=$5
  local cfg="s-${reg}"
  [[ $reg != none ]] && cfg+="-${target}_lam${LAM[$reg]}"
  local dir="$OUT/$arch/t-${tname}/${cfg}/seed${seed}"
  local tag="${arch}_t-${tname}_${cfg}_seed${seed}"
  mkdir -p "$dir"
  if [[ -f "$dir/final_${tag}.pt" ]]; then echo "SKIP $tag"; return; fi

  local cmd=(python distill.py --student_arch "$arch" --class_fraction 0.7
             --output_dir "$dir" --log_dir "$dir" --device "$GPU"
             --patience 15 --distill_weight 1 --reg_type "$reg"
             --reg_target "$target" --lambda_reg "${LAM[$reg]}"
             --seed "$seed" --tag "$tag")
  [[ $tname != dino ]] && cmd+=(--teacher_model "${TEACHER[$tname]}")

  echo "=== $tag ==="
  "${cmd[@]}" > "$dir/stdout_${tag}.txt" 2>&1 || echo "FAIL $tag"
}

for seed in "${SEEDS[@]}"; do
  for arch in "${ARCHS[@]}"; do
    for t in "${TEACHERS[@]}"; do
      run "$arch" "$t" none backbone "$seed"
      for r in "${REGS[@]}"; do
        for tg in "${TARGETS[@]}"; do
          run "$arch" "$t" "$r" "$tg" "$seed"
        done
      done
    done
  done
done
echo "Gotowe."