
# TranMambaV：Head Pose Estimation with VisionTransformer-Mamba Decoder, Distillation and Pruning


## Overview

<div align="center">
  <img src="figs/overview.jpg"/>
</div><br/>

We improve [TokenHPE](https://github.com/zc2023/TokenHPE) which based on Transformer architecture by replacing encoder layers with MambaVisionMixer layers.  We also applying distillation and pruning to get further improvements on this model.  

##  Preparation

### Environments  
  python == 3.10, torch == 2.4.1, CUDA == 12.4 

### Datasets  

Follow the [6DRepnet](https://github.com/thohemp/6DRepNet) to prepare the datasets:

* **300W-LP**, **AFLW2000** from [here](http://www.cbsr.ia.ac.cn/users/xiangyuzhu/projects/3DDFA/main.htm).

* **BIWI** (Biwi Kinect Head Pose Database) from [here](https://icu.ee.ethz.ch/research/datsets.html). 

Store them in the *datasets* directory.

For 300W-LP and AFLW2000 we need to create a *filenamelist*. 
```
python create_filename_list.py --root_dir datasets/300W_LP
```
The BIWI datasets needs be preprocessed by a face detector to cut out the faces from the images. You can use the script provided [here](https://github.com/shamangary/FSA-Net/blob/master/data/TYY_create_db_biwi.py). For 7:3 splitting of the BIWI dataset you can use the equivalent script [here](https://github.com/shamangary/FSA-Net/blob/master/data/TYY_create_db_biwi_70_30.py). The cropped image size is set to *256*.

### Download weights 
Download trained weights from [gdrive](https://drive.google.com/file/d/1bqfJs4mvQd4jQELsj3utEEeS6SDzW30_/view?usp=sharing)
You can choose to use the pretrained ViT-B/16 [weigthts](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_patch16_224_in21k-e5005f0a.pth) for the feature extractor. (optional) 

### Directory structure
* After preparation, you will be able to see the following directory structure: 
  ```
  TokenHPE
  ├── datasets
  │   ├── 300W_LP
  │     ├── files.txt
  │     ├── ...
  │   ├── AFLW2000 
  │     ├── files.txt
  │     ├── ... 
  │   ├── ...
  ├── weights
  │   ├── TokenHPEv1-ViTB-224_224-lyr3.tar
  ├── figs
  ├── create_filename_list.py
  ├── datasets.py
  ├── README.md
  ├── ...
  ```

### Confliction with Triton and Windows OS
You have to download and local install triton, causal_conv1d and mamba_ssm unofficially with pip because Triton does not have official support for Windows. 

[Triton](https://github.com/leomaxwell973/Triton-3.2.0-Windows-Nvidia-Prebuilt/releases/download/3.2.0_Build_2/Triton-3.2.0-cp310-cp310-win_amd64.whl)
[Mamba](https://github.com/sdbds/Zonos-for-windows/releases/tag/windows-wheel)

To run Triton on Windows you have to install MSVC(Microsoft Visual C++)v14.x and Windows SDK.

If you want to run in Conda, you have to create a file 

```sh
<conda_env>\etc\conda\activate.d\vsenv.bat 
```

with the following content:

```sh
call <Visual_Studio>\BuildTools\VC\Auxiliary\Build\vcvars64.bat
```

Must  install causal_conv1d before mamba_ssm.

## Training & Evaluation

Download trained weight from [gdrive](https://drive.google.com/file/d/1bqfJs4mvQd4jQELsj3utEEeS6SDzW30_/view?usp=sharing), then you can evaluate the model following:

```sh
python test.py  --batch_size 64 \
                --dataset ALFW2000 \
                --data_dir datasets/AFLW2000 \
                --filename_list datasets/AFLW2000/files.txt \
                --model_path ./weights/TokenHPEv1-ViTB-224_224-lyr3.tar \
                --show_viz False 
```
You can train the model following:

```sh
python train.py --batch_size 64 \
                --num_epochs 60 \
                --lr 0.00001 \
                --dataset Pose_300W_LP \
                --data_dir datasets/300W_LP \
                --filename_list datasets/300W_LP/files.txt
```
Instead of followings above, you can also use our shell scripts (.bat or .sh files) with more convenience.

All extra parameters in shell scripts follows foluma below：
Overall loees=(1-α)L_ori+α∙L_pred+λ(β∙L_MSE+(1-β)∙L_cosine)

## Inference & Visualization
You can get the visualizations following:
```sh
python inference.py  --model_path ./weights/TokenHPEv1-ViTB-224_224-lyr3.tar \
                     --image_path img_path_here
```
## Main results
We provide some results on AFLW2000 with models trained on 300W_LP. These models are trained on one GenForce RTX 3080 GPU. 

Due to conflicts between Triton and Windows OS, we cannot apply structured pruning. Therefore, we evaluate improvements using different metrics: accuracy on Windows, and Images Per Second (IPS) on Linux.

Windows
|          config          | MAE  | VMAE |   download |
|:------------------------:|:----:|:----:|:-------------:|
| TokenHPEv1-ViT/B-224*224-lyr3 | 4.81 | 6.09 | [gdrive](https://drive.google.com/file/d/1bqfJs4mvQd4jQELsj3utEEeS6SDzW30_/view?usp=sharing)     |
|Windows_best|4.22|5.54|[gdrive](https://drive.google.com/file/d/1JPceppjoNvFULSKwrHQZUT6xHi7PNm48/view?usp=drive_link)|

Linux 
|          config          | MAE  | VMAE | IPS |   download |
|:------------------------:|:----:|:----:|:--------:|:-------------:|
| TokenHPEv1-ViT/B-224*224-lyr3 | 5.23 | 6.38 | 215 |   [gdrive](https://drive.google.com/file/d/1bqfJs4mvQd4jQELsj3utEEeS6SDzW30_/view?usp=sharing)     |
| Linux_best | 5.53 | 6.52 | 254 |   [gdrive](https://drive.google.com/file/d/1JbekqN5Z9M63cy1-FQY-AN4npDWLq5mj/view?usp=drive_link)     |

## **Acknowledgement**
Many thanks to the authors of [6DRepnet](https://github.com/thohemp/6DRepNet). We reuse their code for data preprocessing and evaluation which greatly reduced redundant work.


