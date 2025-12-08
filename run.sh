#!/bin/bash

# Setup checkpoint DIR
mkdir -p ./data/checkpoints
mkdir -p ./data/preds

# Train models
CUDA_VISIBLE_DEVICES=0 nohup python train.py -C=tst1d logger=WandbLogger save_weights=True > nohup0.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python train.py -C=wavenet1d logger=WandbLogger save_weights=True > nohup1.out 2>&1 &
wait
