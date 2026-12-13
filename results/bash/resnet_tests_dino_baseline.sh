#!/bin/bash

python distill.py --student_arch resnet50 --dataset rp2k --data_root /data/rp2k_no_duplicates_N_50_M_120 --epochs 100 --batch_size 256 --reg_type none --distill_weight 1.0 --device cuda:1 --tag distill_resnet50_rsd1_kd0_noreg_baseline --patience 15


python distill.py --student_arch resnet50 --dataset rp2k --data_root /data/rp2k_no_duplicates_N_50_M_120 --epochs 100 --batch_size 256 --reg_type none --distill_weight 4.0 --device cuda:1 --tag distill_resnet50_rsd4_kd0_noreg_baseline --patience 15


python distill.py --student_arch resnet50 --dataset rp2k --data_root /data/rp2k_no_duplicates_N_50_M_120 --epochs 100 --batch_size 256 --reg_type none --distill_weight 1.0 --device cuda:1 --tag distill_resnet50_rsd4_kd1_noreg_baseline --patience 15 --teacher_head ../modele/lp/best_linear_probe_dinov3_baseline.pt --kd_weight 1


python distill.py --student_arch resnet50 --dataset rp2k --data_root /data/rp2k_no_duplicates_N_50_M_120 --epochs 100 --batch_size 256 --reg_type sigreg --distill_weight 1.0 --device cuda:1 --tag distill_resnet50_rsd1_kd0_sigreg0001_baseline --patience 15


python distill.py --student_arch resnet50 --dataset rp2k --data_root /data/rp2k_no_duplicates_N_50_M_120 --epochs 100 --batch_size 256 --reg_type sigreg --distill_weight 1.0 --device cuda:1 --tag distill_resnet50_rsd1_kd1_sigreg0001_baseline --patience 15 --teacher_head ../modele/lp/best_linear_probe_dinov3_baseline.pt --kd_weight 1
