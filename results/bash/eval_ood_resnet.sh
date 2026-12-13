#!/bin/bash
# Ewaluacja OOD wszystkich modeli ResNet50 – wyłącznie klasy nigdy niewidziane (folder test)
# Obejmuje: RSD+reg, RSD nauczyciel reg, KD nauczyciel reg, baseline nadzorowany

GPU=3
N=753
DIR=../modele/best/distill/
LOG=../logs/cnn/

mkdir -p $LOG

# --- Punkt odniesienia: nadzorowany CNN ---
python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet50baseline_cls07.pt \
    > ${LOG}resnet50baseline_cls07_unseen_ood.txt

# --- RSD + SIGReg na uczniu (baseline nauczyciel) ---
python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_baselineregsigregdw1kd0l0001_cls07.pt \
    > ${LOG}resnet_baselineregsigregdw1kd0l0001_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_baselineregsigregdw1kd0l001_cls07.pt \
    > ${LOG}resnet_baselineregsigregdw1kd0l001_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_baselineregsigregdw1kd0l01_cls07.pt \
    > ${LOG}resnet_baselineregsigregdw1kd0l01_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_baselineregsigregdw1kd0l1_cls07.pt \
    > ${LOG}resnet_baselineregsigregdw1kd0l1_cls07_unseen_ood.txt

# --- RSD + VICReg na uczniu (baseline nauczyciel) ---
python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_baselineregvicregdw1kd0l0001_cls07.pt \
    > ${LOG}resnet_baselineregvicregdw1kd0l0001_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_baselineregvicregdw1kd0l001_cls07.pt \
    > ${LOG}resnet_baselineregvicregdw1kd0l001_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_baselineregvicregdw1kd0l01_cls07.pt \
    > ${LOG}resnet_baselineregvicregdw1kd0l01_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_baselineregvicregdw1kd0l1_cls07.pt \
    > ${LOG}resnet_baselineregvicregdw1kd0l1_cls07_unseen_ood.txt

# --- RSD nauczyciel SIGReg ViT-S, różne distill_weight ---
python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tsigregdw1kd0_cls07.pt \
    > ${LOG}resnet_tsigregdw1kd0_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tsigregdw2kd0_cls07.pt \
    > ${LOG}resnet_tsigregdw2kd0_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tsigregdw4kd0_cls07.pt \
    > ${LOG}resnet_tsigregdw4kd0_cls07_unseen_ood.txt

# --- RSD nauczyciel VICReg ViT-S, różne distill_weight ---
python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tvicregdw1kd0_cls07.pt \
    > ${LOG}resnet_tvicregdw1kd0_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tvicregdw2kd0_cls07.pt \
    > ${LOG}resnet_tvicregdw2kd0_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tvicregdw4kd0_cls07.pt \
    > ${LOG}resnet_tvicregdw4kd0_cls07_unseen_ood.txt

# --- KD nauczyciel baseline ---
python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tbaselinedw0kd1_cls07.pt \
    > ${LOG}resnet_tbaselinedw0kd1_cls07_unseen_ood.txt

# --- KD nauczyciel SIGReg ---
python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tsigregdw0kd1_cls07.pt \
    > ${LOG}resnet_tsigregdw0kd1_cls07_unseen_ood.txt

# --- KD nauczyciel VICReg ---
python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tvicregdw0kd1_cls07.pt \
    > ${LOG}resnet_tvicregdw0kd1_cls07_unseen_ood.txt
