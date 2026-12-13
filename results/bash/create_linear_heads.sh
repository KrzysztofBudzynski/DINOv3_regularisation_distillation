#python linear_probe.py --model ../modele/best/encoder/best_encoder_dino_ft_proj_sigreg_embedding_cls0.70_ft4_lr5e-05_lam0.1.pt --gpu 0 --unseen --tag sigreg_cls07_head_unseen

python linear_probe.py --model ../modele/best/encoder/best_encoder_dino_ft_proj_vicreg_embedding_g1.0_mu25.0_nu1.0_cls0.70_ft4_lr5e-05_lam0.1.pt --gpu 0 --unseen --tag vicreg_cls07_head_unseen

#python linear_probe.py --gpu 0 --unseen --tag baseline_cls07_head_unseen
