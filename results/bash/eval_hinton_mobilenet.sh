#!/bin/bash
# Ewaluacja wszystkich modeli MobileNetV3 z distill_sigreg_mobilenet.sh i distill_vicreg_mobilenet.sh

GPU=0
N=753
DIR=../modele/best/distill/
LOG=../logs/cnn/

mkdir -p $LOG

# --- SigReg na uczniu (baseline nauczyciel) ---
python student_eval.py --unseen --model ${DIR}best_mobilenet_tbaselinedw0kd1_cls07.pt --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}mobilenet_tbaselinedw0kd1_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_tsigregdw0kd1_cls07.pt   --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}best_mobilenet_tsigregdw0kd1_cls07_unseen.txt
python student_eval.py --unseen --model ${DIR}best_mobilenet_tvicregdw0kd1_cls07.pt  --arch mobilenetv3 --n_classes $N --gpu $GPU > ${LOG}best_mobilenet_tvicregdw0kd1_cls07_unseen.txt
