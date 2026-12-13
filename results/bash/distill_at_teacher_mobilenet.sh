#!/bin/bash
# Destylacja MobileNetV3 metodą Attention Transfer – różni nauczyciele (GPU 0)

# --- Nauczyciel bazowy (baseline DINOv3) ---
python atttransfer.py --student_arch mobilenetv3 --device cuda:0 \
    --class_fraction 0.7 --output_dir ../modele/best/distill/ \
    --patience 15 --at_weight 1000 --at_p 2 \
    --tag mobilenet_at_tbaseline_atw1000_cls07

# --- Nauczyciel SIGReg ViT-S ---
python atttransfer.py --student_arch mobilenetv3 --device cuda:0 \
    --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_sigreg_embedding_cls0.70_ft4_lr5e-05_lam0.1.pt \
    --class_fraction 0.7 --output_dir ../modele/best/distill/ \
    --patience 15 --at_weight 1000 --at_p 2 \
    --tag mobilenet_at_tsigreg_atw1000_cls07

# --- Nauczyciel VICReg ViT-S ---
python atttransfer.py --student_arch mobilenetv3 --device cuda:0 \
    --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_vicreg_embedding_g1.0_mu25.0_nu1.0_cls0.70_ft4_lr5e-05_lam0.1.pt \
    --class_fraction 0.7 --output_dir ../modele/best/distill/ \
    --patience 15 --at_weight 1000 --at_p 2 \
    --tag mobilenet_at_tvicreg_atw1000_cls07
