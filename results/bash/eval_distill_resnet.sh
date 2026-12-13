#!/bin/bash
# Ewaluacja modeli ResNet50 z distill_sigreg_rn50.sh i distill_vicreg_rn50.sh

GPU=0
N=753
DIR=../modele/best/distill/
LOG=../logs/cnn/

mkdir -p $LOG

# --- SigReg na uczniu (baseline nauczyciel) ---
python student_eval.py --unseen --model ${DIR}best_resnet_baselineregsigregdw1kd0l1_cls07.pt    --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_baselineregsigregdw1kd0l1_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_resnet_baselineregsigregdw1kd0l01_cls07.pt   --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_baselineregsigregdw1kd0l01_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_resnet_baselineregsigregdw1kd0l001_cls07.pt  --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_baselineregsigregdw1kd0l001_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_resnet_baselineregsigregdw1kd0l0001_cls07.pt --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_baselineregsigregdw1kd0l0001_cls07_unseen.txt

# --- Nauczyciel SigReg ViT-S, różne distill_weight ---
python student_eval.py --unseen --model ${DIR}best_resnet_tsigregdw1kd0_cls07.pt --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_tsigregdw1kd0_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_resnet_tsigregdw2kd0_cls07.pt --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_tsigregdw2kd0_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_resnet_tsigregdw4kd0_cls07.pt --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_tsigregdw4kd0_cls07_unseen.txt

# --- VICReg na uczniu (baseline nauczyciel) ---
python student_eval.py --unseen --model ${DIR}best_resnet_baselineregvicregdw1kd0l1_cls07.pt    --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_baselineregvicregdw1kd0l1_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_resnet_baselineregvicregdw1kd0l01_cls07.pt   --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_baselineregvicregdw1kd0l01_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_resnet_baselineregvicregdw1kd0l001_cls07.pt  --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_baselineregvicregdw1kd0l001_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_resnet_baselineregvicregdw1kd0l0001_cls07.pt --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_baselineregvicregdw1kd0l0001_cls07_unseen.txt

# --- Nauczyciel VICReg ViT-S, różne distill_weight ---
python student_eval.py --unseen --model ${DIR}best_resnet_tvicregdw1kd0_cls07.pt --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_tvicregdw1kd0_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_resnet_tvicregdw2kd0_cls07.pt --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_tvicregdw2kd0_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_resnet_tvicregdw4kd0_cls07.pt --arch resnet50 --n_classes $N --gpu $GPU > ${LOG}resnet_tvicregdw4kd0_cls07_unseen.txt
