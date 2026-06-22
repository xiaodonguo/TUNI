# TUNI: Real-time RGB-T Semantic Segmentation with Unified Multi-Modal Feature Extraction and Cross-Modal Feature Fusion
<p align="left">
  <a href='https://arxiv.org/abs/2509.10005v1'>
  <img src='https://img.shields.io/badge/Arxiv-2509.10005v1-A42C25?style=flat&logo=arXiv&logoColor=A42C25'></a> 
  
## Introduction
This repository has been superseded by the extended journal version: "TUNI: Unifying Pre-training and Fine-tuning with Modality-Aware Mutual Learning and Rectification for RGB-T Semantic Segmentation". Please refer to [TUNI-v2](https://github.com/xiaodonguo/TUNI-v2) for more training details.  

## 🌟  NEWS
✨**2026-6-1**✨ : Extented version is accepted by IEEE T-CSVT.  
✨**2026-1-31**✨ : Conference paper is accpeted by ICRA 2026.

## Weights and results

⚠️ Pay attention

The encoder models used in the journal and conference versions are slightly different; please refer to **Line 125 of model.py** for details. To reproduce the results reported in the conference paper, download the model code and pre-trained weights from this repository and replace the corresponding files accordingly.

The model weights and prediction images can be found [here](https://github.com/xiaodonguo/TUNI/releases/download/v1.0.0/TUNI.zip). 

## Citation

If you find this repository useful in your research, please consider giving a star ⭐ and a citation.
```
@ARTICLE{TUNIv2,
  author={Guo, Xiaodong and Guo, Xianda and Liu, Tong and Deng, Zhihong and Peng, Yanlun and Li, Xiang and Zhou, Wujie},
  journal={IEEE Transactions on Circuits and Systems for Video Technology}, 
  title={TUNI: Unifying Pre-training and Fine-tuning with Modality-Aware Mutual Learning and Rectification for RGB-T Semantic Segmentation}, 
  year={2026},
  doi={10.1109/TCSVT.2026.3701706}
}

@INPROCEEDINGS{TUNI,
  author={Guo, Xiaodong and Liu, Tong and Li, Yike and Lin, Zi'ang and Deng, Zhihong},
  booktitle={2026 IEEE International Conference on Robotics and Automation (ICRA)}, 
  title={TUNI: Real-time RGB-T Semantic Segmentation with Unified Multi-Modal Feature Extraction and Cross-Modal Feature Fusion}, 
  year={2026}
}

```

## Acknowledgement
Our code is heavily based on [sRGB-TIR](https://github.com/RPM-Robotics-Lab/sRGB-TIR/tree/main) and [DFormer](https://github.com/VCIP-RGBD/DFormer/tree/main), thanks for their excellent work!

## Contact

Email: guoxd@bit.edu.cn  Wechat: xiaodonglalaa


## License

Code in this repo is for non-commercial use only.
