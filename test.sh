#!/bin/bash

read -p "Enter batchsize: " batchsize
read -p "Enter model name: " model
read -p "Enter number of epochs: " epoch
read -p "Enter dataset (aflw2000/biwi30/BIWI): " dataset
read -p "Enter ffnprune rate: " ffnprune_rate

if [ "$dataset" == "aflw2000" ]; then
  for ((i=1; i<=epoch; i++))
  do
    echo "Epoch $i"
    python test.py --batch_size "$batchsize" --dataset AFLW2000 --data_dir datasets/AFLW2000 --filename_list datasets/AFLW2000/files.txt --model_path "output/snapshots/TokenHPE_${model}_batch_size${batchsize}/date_MM_DD_epoch_${i}.tar" --ffnprune_rate "$ffnprune_rate"
  done
elif [ "$dataset" == "biwi30" ]; then
  for ((i=1; i<=epoch; i++))
  do
    echo "Epoch $i"
    python test.py --batch_size "$batchsize" --dataset BIWI --data_dir datasets/BIWI_test.npz --filename_list datasets/BIWI_test.npz --model_path "output/snapshots/TokenHPE_${model}_batch_size${batchsize}/date_MM_DD_epoch_${i}.tar" --ffnprune_rate "$ffnprune_rate"
  done
elif [ "$dataset" == "BIWI" ]; then
  for ((i=1; i<=epoch; i++))
  do
    echo "Epoch $i"
    python test.py --batch_size "$batchsize"  --dataset BIWI --data_dir datasets/BIWI.npz --filename_list datasets/BIWI.npz --model_path "output/snapshots/TokenHPE_${model}_batch_size${batchsize}/date_MM_DD_epoch_${i}.tar" --ffnprune_rate "$ffnprune_rate"
  done
else
  echo "Invalid dataset specified!"
fi