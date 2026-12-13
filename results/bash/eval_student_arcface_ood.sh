#!/bin/bash

GPU=1
N=753
DIR=../modele/best/distill/
LOG=../logs/cnn/

mkdir -p $LOG


python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tarcfacedw1kd0_cls07.pt \
    > ${LOG}best_mobilenet_tarcfacedw1kd0_cls07_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tarcfacedw2kd0_cls07.pt \
    > ${LOG}best_mobilenet_tarcfacedw2kd0_cls07_ood.txt

python student_eval.py --ood 0.7 --arch mobilenetv3 --n_classes $N --gpu $GPU \
    --model ${DIR}best_mobilenet_tarcfacedw4kd0_cls07.pt \
    > ${LOG}best_mobilenet_tarcfacedw4kd0_cls07_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tarcfacedw1kd0_cls07.pt \
    > ${LOG}best_resnet_tarcfacedw1kd0_cls07_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tarcfacedw2kd0_cls07.pt \
    > ${LOG}best_resnet_tarcfacedw2kd0_cls07_ood.txt

python student_eval.py --ood 0.7 --arch resnet50 --n_classes $N --gpu $GPU \
    --model ${DIR}best_resnet_tarcfacedw4kd0_cls07.pt \
    > ${LOG}best_resnet_tarcfacedw4kd0_cls07_ood.txt
