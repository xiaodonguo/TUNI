# TUNI: Real-time RGB-T Semantic Segmentation with Unified Multi-Modal Feature Extraction and Cross-Modal Feature Fusion
<p align="left">
  <a href='https://arxiv.org/abs/2509.10005v1'>
  <img src='https://img.shields.io/badge/Arxiv-2509.10005v1-A42C25?style=flat&logo=arXiv&logoColor=A42C25'></a> 
  
## Introduction
This repository has been superseded by the extended journal version: "TUNI: Unifying Pre-training and Fine-tuning with Modality-Aware Mutual Learning and Rectification for RGB-T Semantic Segmentation".  
The encoder used in the journal and conference versions are slightly different (model.py line 125). To reproduce the results reported in the conference paper, please download the model and pre-trained weights from this repository.  
Please refer to [TUNI-v2](https://github.com/xiaodonguo/TUNI-v2) for more training details.

## 🌟  NEWS
✨**2026-6-1**✨ : Extented version is accepted by IEEE T-CSVT.  
✨**2026-1-31**✨ : Conference paper is accpeted by ICRA 2026.

## Method
![picture1](./Fig/fig2.png)

Illustration of TUNI. The TUNI encoder consists of multiple stacked RGB-T encoder blocks, each of which includes an RGB-RGB local module,
an RGB-T local module, and an RGB-T global module. The encoder is first pre-trained on RGB and pseudo-thermal data, and then fine-tuned with a
lightweight segmentation head on downstream task datasets.

## Experiment
![picture2](./Fig/fig5.png)
![picture3](./Fig/fig4.png)

## Weights and results
The model weights and prediction images can be found [here](https://github.com/xiaodonguo/TUNI/releases/download/v1.0.0/TUNI.zip). 

## Acknowledgement
Our code is heavily based on [sRGB-TIR](https://github.com/RPM-Robotics-Lab/sRGB-TIR/tree/main) and [DFormer](https://github.com/VCIP-RGBD/DFormer/tree/main), thanks for their excellent work!


## Contact

Email: guoxd@bit.edu.cn  
Wechat: xiaodonglalaa
