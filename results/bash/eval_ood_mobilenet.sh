#!/bin/bash
# Ewaluacja OOD wszystkich modeli MobileNetV3 – wyłącznie klasy nigdy niewidziane (folder test)
# Obejmuje: RSD+reg, RSD nauczyciel reg, KD nauczyciel reg, baseline nadzorowany

GPU=3
N=753
DIR=../modele/best/distill/
LOG=../logs/cnn/

mkdir -p $LOG

# --- Punkt odniesienia: nadzorowany CNN ---
python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenetv3baseline_cls07.pt \
    > ${LOG}mobilenetv3baseline_cls07_unseen_ood.txt

# --- RSD + SIGReg na uczniu (baseline nauczyciel) ---
python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_baselineregsigregdw1kd0l0001_cls07.pt \
    > ${LOG}mobilenet_baselineregsigregdw1kd0l0001_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_baselineregsigregdw1kd0l001_cls07.pt \
    > ${LOG}mobilenet_baselineregsigregdw1kd0l001_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_baselineregsigregdw1kd0l01_cls07.pt \
    > ${LOG}mobilenet_baselineregsigregdw1kd0l01_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_baselineregsigregdw1kd0l1_cls07.pt \
    > ${LOG}mobilenet_baselineregsigregdw1kd0l1_cls07_unseen_ood.txt

# --- RSD + VICReg na uczniu (baseline nauczyciel) ---
python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_baselineregvicregdw1kd0l0001_cls07.pt \
    > ${LOG}mobilenet_baselineregvicregdw1kd0l0001_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_baselineregvicregdw1kd0l001_cls07.pt \
    > ${LOG}mobilenet_baselineregvicregdw1kd0l001_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_baselineregvicregdw1kd0l01_cls07.pt \
    > ${LOG}mobilenet_baselineregvicregdw1kd0l01_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_baselineregvicregdw1kd0l1_cls07.pt \
    > ${LOG}mobilenet_baselineregvicregdw1kd0l1_cls07_unseen_ood.txt

# --- RSD nauczyciel SIGReg ViT-S, różne distill_weight ---
python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tsigregdw1kd0_cls07.pt \
    > ${LOG}mobilenet_tsigregdw1kd0_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tsigregdw2kd0_cls07.pt \
    > ${LOG}mobilenet_tsigregdw2kd0_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tsigregdw4kd0_cls07.pt \
    > ${LOG}mobilenet_tsigregdw4kd0_cls07_unseen_ood.txt

# --- RSD nauczyciel VICReg ViT-S, różne distill_weight ---
python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tvicregdw1kd0_cls07.pt \
    > ${LOG}mobilenet_tvicregdw1kd0_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tvicregdw2kd0_cls07.pt \
    > ${LOG}mobilenet_tvicregdw2kd0_cls07_unseen_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tvicregdw4kd0_cls07.pt \
    > ${LOG}mobilenet_tvicregdw4kd0_cls07_unseen_ood.txt

# --- KD nauczyciel baseline ---
python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tbaselinedw0kd1_cls07.pt \
    > ${LOG}mobilenet_tbaselinedw0kd1_cls07_unseen_ood.txt

# --- KD nauczyciel SIGReg ---
python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tsigregdw0kd1_cls07.pt \
    > ${LOG}mobilenet_tsigregdw0kd1_cls07_unseen_ood.txt

# --- KD nauczyciel VICReg ---
python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tvicregdw0kd1_cls07.pt \
    > ${LOG}mobilenet_tvicregdw0kd1_cls07_unseen_ood.txt
