@echo off
set /p batch_size=batch_size:
set /p epoch=epoch:
set /p dataset=dataset:
set /p ffnprune_rate=ffnprune rate:
set /p lambda=distill rate:
set /p describe=describe:

if %dataset%==300wp (
    python train.py --batch_size %batch_size% --num_epochs %epoch% --dataset Pose_300W_LP --data_dir datasets/300W_LP --filename_list datasets/300W_LP/files.txt --weights weights/TokenHPEv1-ViTB-224_224-lyr3.tar --distill_rate %lambda% --ffnprune_rate %ffnprune_rate% --describe %describe% --lr 0.00001
)
if %dataset%==BIWI (
    python train.py --batch_size %batch_size% --num_epochs %epoch% --dataset BIWI --data_dir datasets/BIWI.npz --filename_list datasets/BIWI.npz --weights weights/TokenHPEv1-ViTB-224_224-lyr3.tar --distill_rate %lambda% --ffnprune_rate %ffnprune_rate% --describe %describe% --lr 0.00001
)
if %dataset%==biwi70 (
    python train.py --batch_size %batch_size% --num_epochs %epoch% --dataset BIWI --data_dir datasets/BIWI_train.npz --filename_list datasets/BIWI_train.npz --weights weights/TokenHPEv1-ViTB-224_224-lyr3.tar --distill_rate %lambda% --ffnprune_rate %ffnprune_rate% --describe %describe% --lr 0.00001 
)