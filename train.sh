#!/bin/bash

# 读取用户输入
read -p "Enter batch_size: " batch_size
read -p "Enter number of epochs: " epoch
read -p "Enter dataset (300wp/BIWI/biwi70): " dataset
read -p "Enter distill rate: " lambda
read -p "Enter ffnprune rate: " ffnprune_rate
read -p "Enter describe: " describe

# 处理不同数据集的情况read -p "Enter learning_rate: " learning_rate --lr "$learning_rate"
if [ "$dataset" == "300wp" ]; then
    python train.py --batch_size "$batch_size" --num_epochs "$epoch" --dataset Pose_300W_LP --data_dir datasets/300W_LP --filename_list datasets/300W_LP/files.txt --weights weights/TokenHPEv1-ViTB-224_224-patch16.tar --describe "$describe" --distill_rate "$lambda" --ffnprune_rate "$ffnprune_rate"
elif [ "$dataset" == "BIWI" ]; then
    python train.py --batch_size "$batch_size" --num_epochs "$epoch" --dataset BIWI --data_dir datasets/BIWI.npz --filename_list datasets/BIWI.npz --weights weights/TokenHPEv1-ViTB-224_224-patch16.tar --describe "$describe" --distill_rate "$lambda" --ffnprune_rate "$ffnprune_rate"
elif [ "$dataset" == "biwi70" ]; then
    python train.py --batch_size "$batch_size" --num_epochs "$epoch" --dataset BIWI --data_dir datasets/BIWI_train.npz --filename_list datasets/BIWI_train.npz --weights weights/TokenHPEv1-ViTB-224_224-patch16.tar --describe "$describe" --distill_rate "$lambda" --ffnprune_rate "$ffnprune_rate"
else
    echo "Invalid dataset specified!"
fi