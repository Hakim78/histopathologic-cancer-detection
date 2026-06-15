#!/bin/bash
# Histopathologic Cancer Detection — Training Launcher
# Author: Hakim DJAALAL
#
# Usage:
#   bash train.sh /path/to/data
#   bash train.sh /path/to/data --epochs 100 --batch-size 32

set -x

DATA_PATH=$1
shift

python main.py \
    --data-path ${DATA_PATH} \
    --batch-size 64 \
    --epochs 50 \
    --lr 1e-4 \
    --weight-decay 1e-5 \
    --patience 10 \
    "$@"
