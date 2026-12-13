python distill.py --student_arch mobilenetv3 --reg_type vicreg --lambda_reg 1 --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:1 --patience 15 --tag mobilenet_baselineregvicregdw1kd0l1_cls07

python distill.py --student_arch mobilenetv3 --reg_type vicreg --lambda_reg 0.1 --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:1 --patience 15 --tag mobilenet_baselineregvicregdw1kd0l01_cls07

python distill.py --student_arch mobilenetv3 --reg_type vicreg --lambda_reg 0.01 --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:1 --patience 15 --tag mobilenet_baselineregvicregdw1kd0l001_cls07

python distill.py --student_arch mobilenetv3 --reg_type vicreg --lambda_reg 0.001 --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:1 --patience 15 --tag mobilenet_baselineregvicregdw1kd0l0001_cls07

python distill.py --student_arch mobilenetv3 --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_vicreg_embedding_g1.0_mu25.0_nu1.0_cls0.70_ft4_lr5e-05_lam0.1.pt --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:1 --patience 15 --distill_weight 1 --tag mobilenet_tvicregdw1kd0_cls07

python distill.py --student_arch mobilenetv3 --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_vicreg_embedding_g1.0_mu25.0_nu1.0_cls0.70_ft4_lr5e-05_lam0.1.pt --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:1 --patience 15 --distill_weight 2 --tag mobilenet_tvicregdw2kd0_cls07

python distill.py --student_arch mobilenetv3 --teacher_model ../modele/best/encoder/best_encoder_dino_ft_proj_vicreg_embedding_g1.0_mu25.0_nu1.0_cls0.70_ft4_lr5e-05_lam0.1.pt --class_fraction 0.7 --output_dir ../modele/best/distill/ --device cuda:1 --patience 15 --distill_weight 4 --tag mobilenet_tvicregdw4kd0_cls07
