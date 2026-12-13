#!/bin/bash
# Destylacja ResNet50 metodą Attention Transfer – różne at_weight, nauczyciel bazowy (GPU 3)

python atttransfer.py --student_arch resnet50 --device cuda:2 \
    --class_fraction 0.7 --output_dir ../modele/best/distill/ \
    --patience 15 --at_weight 100 --at_p 2 \
    --tag resnet_at_tbaseline_atw100_cls07

python atttransfer.py --student_arch resnet50 --device cuda:2 \
    --class_fraction 0.7 --output_dir ../modele/best/distill/ \
    --patience 15 --at_weight 500 --at_p 2 \
    --tag resnet_at_tbaseline_atw500_cls07

python atttransfer.py --student_arch resnet50 --device cuda:2 \
    --class_fraction 0.7 --output_dir ../modele/best/distill/ \
    --patience 15 --at_weight 2000 --at_p 2 \
    --tag resnet_at_tbaseline_atw2000_cls07
