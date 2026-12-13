#!/bin/bash

GPU=0
N=753
DIR=../modele/best/distill/
LOG=../logs/cnn/

mkdir -p $LOG


python student_eval.py --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tbaselinedw1kd0_cls07.pt \
    > ${LOG}best_mobilenet_tbaselinedw1kd0_cls07.txt

python student_eval.py --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tbaselinedw2kd0_cls07.pt \
    > ${LOG}best_mobilenet_tbaselinedw2kd0_cls07.txt

python student_eval.py --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tbaselinedw4kd0_cls07.pt \
    > ${LOG}best_mobilenet_tbaselinedw4kd0_cls07.txt

python student_eval.py --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tbaselinedw1kd0_cls07.pt \
    > ${LOG}best_resnet_tbaselinedw1kd0_cls07.txt

python student_eval.py --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tbaselinedw2kd0_cls07.pt \
    > ${LOG}best_resnet_tbaselinedw2kd0_cls07.txt

python student_eval.py --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tbaselinedw4kd0_cls07.pt \
    > ${LOG}best_resnet_tbaselinedw4kd0_cls07.txt
