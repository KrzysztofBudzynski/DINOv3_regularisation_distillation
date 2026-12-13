#python distill.py --student_arch resnet50 --reg_type sigreg --lambda_reg 1 --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:2 --patience 15 --tag resnet_baselineregsigregdw1kd0l1_cls07

#python distill.py --student_arch resnet50 --reg_type sigreg --lambda_reg 0.1 --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:2 --patience 15 --tag resnet_baselineregsigregdw1kd0l01_cls07

#python distill.py --student_arch resnet50 --reg_type sigreg --lambda_reg 0.01 --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:2 --patience 15 --tag resnet_baselineregsigregdw1kd0l001_cls07

#python distill.py --student_arch resnet50 --reg_type sigreg --lambda_reg 0.001 --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:2 --patience 15 --tag resnet_baselineregsigregdw1kd0l0001_cls07

#python distill.py --student_arch resnet50 --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_sigreg_embedding_cls0.70_ft4_lr5e-05_lam0.1.pt --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:2 --patience 15 --distill_weight 1 --tag resnet_tsigregdw1kd0_cls07

#python distill.py --student_arch resnet50 --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_sigreg_embedding_cls0.70_ft4_lr5e-05_lam0.1.pt --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:2 --patience 15 --distill_weight 2 --tag resnet_tsigregdw2kd0_cls07

#python distill.py --student_arch resnet50 --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_sigreg_embedding_cls0.70_ft4_lr5e-05_lam0.1.pt --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:2 --patience 15 --distill_weight 4 --tag resnet_tsigregdw4kd0_cls07


python distill.py --student_arch resnet50 --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_sigreg_head_arcface_s30.0_m0.5_cls0.70_ft4_lr5e-05_lam0.001.pt --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:2 --patience 15 --distill_weight 1 --tag resnet_tarcfacedw1kd0_cls07

python distill.py --student_arch resnet50 --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_sigreg_head_arcface_s30.0_m0.5_cls0.70_ft4_lr5e-05_lam0.001.pt --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:2 --patience 15 --distill_weight 2 --tag resnet_tarcfacedw2kd0_cls07

python distill.py --student_arch resnet50 --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_sigreg_head_arcface_s30.0_m0.5_cls0.70_ft4_lr5e-05_lam0.001.pt --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:2 --patience 15 --distill_weight 4 --tag resnet_tarcfacedw4kd0_cls07
