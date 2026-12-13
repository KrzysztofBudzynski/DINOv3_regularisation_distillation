#!/bin/bash
# Ewaluacja modeli ResNet50 z destylacji Attention Transfer

GPU=2
N=753
DIR=../modele/best/distill/
LOG=../logs/cnn/

mkdir -p $LOG

# --- Różni nauczyciele, at_weight=1000 ---
python student_eval.py --unseen --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_at_tbaseline_atw1000_cls07.pt \
    > ${LOG}resnet_at_tbaseline_atw1000_cls07_unseen.txt

python student_eval.py --unseen --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_at_tsigreg_atw1000_cls07.pt \
    > ${LOG}resnet_at_tsigreg_atw1000_cls07_unseen.txt

python student_eval.py --unseen --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_at_tvicreg_atw1000_cls07.pt \
    > ${LOG}resnet_at_tvicreg_atw1000_cls07_unseen.txt

# --- Różne at_weight, nauczyciel bazowy ---
python student_eval.py --unseen --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_at_tbaseline_atw100_cls07.pt \
    > ${LOG}resnet_at_tbaseline_atw100_cls07_unseen.txt

python student_eval.py --unseen --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_at_tbaseline_atw500_cls07.pt \
    > ${LOG}resnet_at_tbaseline_atw500_cls07_unseen.txt

python student_eval.py --unseen --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_at_tbaseline_atw2000_cls07.pt \
    > ${LOG}resnet_at_tbaseline_atw2000_cls07_unseen.txt
