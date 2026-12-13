#!/bin/bash
# Ewaluacja wszystkich modeli MobileNetV3 z distill_sigreg_mobilenet.sh i distill_vicreg_mobilenet.sh

GPU=0
N=753
DIR=../modele/best/distill/
LOG=../logs/cnn/

mkdir -p $LOG

# --- SigReg na uczniu (baseline nauczyciel) ---
python student_eval.py --unseen --model ${DIR}best_mobilenet_baselineregsigregdw1kd0l1_cls07.pt    --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_baselineregsigregdw1kd0l1_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_baselineregsigregdw1kd0l01_cls07.pt   --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_baselineregsigregdw1kd0l01_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_baselineregsigregdw1kd0l001_cls07.pt  --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_baselineregsigregdw1kd0l001_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_baselineregsigregdw1kd0l0001_cls07.pt --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_baselineregsigregdw1kd0l0001_cls07_unseen.txt

# --- Nauczyciel SigReg ViT-S, różne distill_weight ---
python student_eval.py --unseen --model ${DIR}best_mobilenet_tsigregdw1kd0_cls07.pt --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_tsigregdw1kd0_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_tsigregdw2kd0_cls07.pt --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_tsigregdw2kd0_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_tsigregdw4kd0_cls07.pt --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_tsigregdw4kd0_cls07_unseen.txt

# --- VICReg na uczniu (baseline nauczyciel) ---
python student_eval.py --unseen --model ${DIR}best_mobilenet_baselineregvicregdw1kd0l1_cls07.pt    --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_baselineregvicregdw1kd0l1_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_baselineregvicregdw1kd0l01_cls07.pt   --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_baselineregvicregdw1kd0l01_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_baselineregvicregdw1kd0l001_cls07.pt  --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_baselineregvicregdw1kd0l001_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_baselineregvicregdw1kd0l0001_cls07.pt --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_baselineregvicregdw1kd0l0001_cls07_unseen.txt

# --- Nauczyciel VICReg ViT-S, różne distill_weight ---
python student_eval.py --unseen --model ${DIR}best_mobilenet_tvicregdw1kd0_cls07.pt --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_tvicregdw1kd0_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_tvicregdw2kd0_cls07.pt --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_tvicregdw2kd0_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_tvicregdw4kd0_cls07.pt --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_tvicregdw4kd0_cls07_unseen.txt
