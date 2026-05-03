@echo off
set /p batchsize=batchsize
set /p model=model name:
set /p epoch=epoch:
set /p dataset=dataset:
set /p ffnprune_rate=ffnprune rate:
if %dataset%==aflw2000 (
for /L %%i in (1 1 %epoch%) do (
    echo %%i
    python test.py --batch_size %batchsize% --dataset AFLW2000 --data_dir datasets/AFLW2000 --filename_list datasets/AFLW2000/files.txt --model_path output/snapshots/TokenHPE_%model%_batch_size%batchsize%/date_MM_DD_epoch_%%i.tar --ffnprune_rate %ffnprune_rate%
))
if %dataset%==biwi30 (
for /L %%i in (1 1 %epoch%) do (
    echo %%i
    python test.py --batch_size %batchsize% --dataset BIWI --data_dir datasets/BIWI_test.npz --filename_list datasets/BIWI_test.npz --model_path output/snapshots/TokenHPE_%model%_batch_size%batchsize%/date_MM_DD_epoch_%%i.tar --ffnprune_rate %ffnprune_rate%
))
if %dataset%==BIWI (
for /L %%i in (1 1 %epoch%) do (
    echo %%i
    python test.py --batch_size %batchsize% --dataset BIWI --data_dir datasets/BIWI.npz --filename_list datasets/BIWI.npz --model_path output/snapshots/TokenHPE_%model%_batch_size%batchsize%/date_MM_DD_epoch_%%i.tar --ffnprune_rate %ffnprune_rate%
))