#!/bin/bash


python distill.py --teacher_model ../modele/best/encoder/best_encoder_dino_sigreg_arcface_w1_s30_m05_l0001_proj256_unfreeze4_epochs100.pt --student_arch resnet50 --dataset rp2k --data_root /data/rp2k_no_duplicates_N_50_M_120 --epochs 100 --batch_size 256 --reg_type none --distill_weight 1.0 --device cuda:0 --tag distill_resnet50_rsd1_kd0_noreg --patience 15


python distill.py --teacher_model ../modele/best/encoder/best_encoder_dino_sigreg_arcface_w1_s30_m05_l0001_proj256_unfreeze4_epochs100.pt --student_arch resnet50 --dataset rp2k --data_root /data/rp2k_no_duplicates_N_50_M_120 --epochs 100 --batch_size 256 --reg_type none --distill_weight 4.0 --device cuda:0 --tag distill_resnet50_rsd4_kd0_noreg --patience 15


python distill.py --teacher_model ../modele/best/encoder/best_encoder_dino_sigreg_arcface_w1_s30_m05_l0001_proj256_unfreeze4_epochs100.pt --student_arch resnet50 --dataset rp2k --data_root /data/rp2k_no_duplicates_N_50_M_120 --epochs 100 --batch_size 256 --reg_type none --distill_weight 1.0 --device cuda:0 --tag distill_resnet50_rsd4_kd1_noreg --patience 15 --teacher_head ../modele/lp/best_linear_probe_best_encoder_dino_sigreg_arcface_w1_s30_m05_l0001_proj256_unfreeze4_epochs100.pt --kd_weight 1


python distill.py --teacher_model ../modele/best/encoder/best_encoder_dino_sigreg_arcface_w1_s30_m05_l0001_proj256_unfreeze4_epochs100.pt --student_arch resnet50 --dataset rp2k --data_root /data/rp2k_no_duplicates_N_50_M_120 --epochs 100 --batch_size 256 --reg_type sigreg --distill_weight 1.0 --device cuda:0 --tag distill_resnet50_rsd1_kd0_sigreg0001 --patience 15


python distill.py --teacher_model ../modele/best/encoder/best_encoder_dino_sigreg_arcface_w1_s30_m05_l0001_proj256_unfreeze4_epochs100.pt --student_arch resnet50 --dataset rp2k --data_root /data/rp2k_no_duplicates_N_50_M_120 --epochs 100 --batch_size 256 --reg_type sigreg --distill_weight 1.0 --device cuda:0 --tag distill_resnet50_rsd1_kd1_sigreg0001 --patience 15 --teacher_head ../modele/lp/best_linear_probe_best_encoder_dino_sigreg_arcface_w1_s30_m05_l0001_proj256_unfreeze4_epochs100.pt --kd_weight 1
