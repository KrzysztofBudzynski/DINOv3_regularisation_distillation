#!/bin/bash
# Ewaluacja modeli MobileNetV3 z destylacji Attention Transfer

GPU=0
N=753
DIR=../modele/best/distill/
LOG=../logs/cnn/

mkdir -p $LOG

# --- Różni nauczyciele, at_weight=1000 ---
python student_eval.py --unseen --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_at_tbaseline_atw1000_cls07.pt \
    > ${LOG}mobilenet_at_tbaseline_atw1000_cls07_unseen.txt

python student_eval.py --unseen --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_at_tsigreg_atw1000_cls07.pt \
    > ${LOG}mobilenet_at_tsigreg_atw1000_cls07_unseen.txt

python student_eval.py --unseen --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_at_tvicreg_atw1000_cls07.pt \
    > ${LOG}mobilenet_at_tvicreg_atw1000_cls07_unseen.txt

# --- Różne at_weight, nauczyciel bazowy ---
python student_eval.py --unseen --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_at_tbaseline_atw100_cls07.pt \
    > ${LOG}mobilenet_at_tbaseline_atw100_cls07_unseen.txt

python student_eval.py --unseen --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_at_tbaseline_atw500_cls07.pt \
    > ${LOG}mobilenet_at_tbaseline_atw500_cls07_unseen.txt

python student_eval.py --unseen --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_at_tbaseline_atw2000_cls07.pt \
    > ${LOG}mobilenet_at_tbaseline_atw2000_cls07_unseen.txt
