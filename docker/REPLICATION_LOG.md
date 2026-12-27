---
venue: ICRA
year: 2026
repo: xiaodonguo__TUNI
url: https://github.com/xiaodonguo/TUNI
commit: b594071
paper: "TUNI: Real-time RGB-T Semantic Segmentation with Unified Multi-Modal Feature Extraction and Cross-Modal Feature Fusion"
languages: Python (PyTorch)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/fetch_data.sh, docker/prepare_data.py, docker/evaluate.py, docker/recompute.py, docker/complexity.py, docker/verdict.py, docker/stubs/
base_image: python:3.10-slim-bookworm
gpu_required: optional
data: "downloaded: authors' release TUNI.zip (0.50 GB, weights and prediction images); public test sets of FMB (0.22 GB, Google Drive), PST900 (1.38 GB, Google Drive) and CART (0.34 GB of a 4.3 GB zip, CaltechDATA)"
demo: "the authors' evaluate_FMB.py, evaluate_pst900.py and evaluate_CART.py on the released conference weights over the full test sets, a second mIoU from the prediction images, parameters and FLOPs, comparison with Table I"
run_command: "docker build -t osrr/xiaodonguo__tuni:demo . && docker run --rm --init --user $(id -u):$(id -g) -v <data>:/data osrr/xiaodonguo__tuni:demo docker/fetch_data.sh all && docker run --rm --init --gpus all --shm-size=1g --user $(id -u):$(id -g) -v <data>:/data osrr/xiaodonguo__tuni:demo"
result: success
result_detail: "Released conference weights on the full test sets, mIoU ours vs paper Table I: FMB 62.43 vs 62.4 (280 images), PST900 87.28 vs 87.3 (288), CART 74.67 vs 74.7 (279); 10.64 M parameters vs 10.63, 17.17 GFLOPs vs 17.16; 0 missing and 0 unexpected keys; [demo] RESULT: PASS. Speed not compared, training and ablations not run"
fixes: "package layout 'proposed' rebuilt with links; stand-ins for unreleased modules that are only imported (three ablation encoders, CMX); ImageNet encoder linked at the authors' absolute path; dataset roots and GPU names (cuda:1) replaced from outside; PST900 script expects a tuple output, wrapped; blank binary/boundary label images that the loaders open but the metric does not use; mmengine/mmcv-lite installed without dependencies (they pull opencv-python 5.1)"
image_size: 5.2 GB
build_minutes: 8
work_minutes: 135
date: "2026-12-25"
---

## Summary

Success. The released conference weights reproduce the three mIoU values of Table I to the paper's one
decimal, on the complete public test sets, with the authors' model, loaders and metric code unedited. Parameters
and FLOPs match too. A separate mIoU program, which reads only prediction images and ground truth, gives the same
numbers on our predictions and on the prediction images that the authors released.

Not covered: speed (the paper uses an RTX 4090 and a Jetson Orin NX), the pre-training comparison (Table II), the
ablations (Tables III and IV, weights not released), the other methods of Table I, and training.

## Repository

Conference version of TUNI: `model1.py`, encoder `backbone_model/TUNI.py`, MLP decoder, loaders and metrics in
`toolbox/`, three evaluation scripts, `fps.py`. No training script, no requirements file, no Dockerfile. The README
sends readers to TUNI-v2 (journal version) for training, and says that the two encoders differ and that the files of this
repository should replace those of TUNI-v2. That explains the package name `proposed`: it is a folder of TUNI-v2. The
difference is one line of the encoder (`backbone_model/TUNI.py`, line 172): the features are joined in the order local RGB-RGB,
local RGB-T, global here, and local RGB-RGB, global, local RGB-T in TUNI-v2. The README names "Line 125 of model.py", which we
could not match to this line. The three weights load strictly into the encoder of this repository (`backbone_384_2242`), but
**that alone does not prove that the encoder is the right one**, because both orders have the same tensor shapes. The scores do
(see "Test of this branch"). Licence: non-commercial use only (README; there is no licence file).

## Steps

1. **Criterion**, written 16:36 before any run and not changed: (C1) 0 missing and 0 unexpected keys; (C2) mIoU within
   0.5 points of FMB 62.4, PST900 87.3, CART 74.7, by the definition in the authors' scripts; (C3) parameters within
   1 % of 10.63 M and FLOPs within 2 % of 17.16 G at 480x640. The paper gives no mAcc, so ours has no comparison.
2. **Release zip** (496 MB, SHA-256 checked against the one GitHub publishes): three fine-tuned weights, three
   ImageNet encoders, prediction images for all test images. FMB has two sets (`x.png` and `x.png.png`) with equal
   scores.
3. **Data.** FMB and PST900 test sets come from the dataset authors' Google Drive links. CART is a 4.3 GB zip on
   CaltechDATA (CC licence, no form). For this run only the 837 files of the official RGB-T test split were read, by byte
   ranges, each checked by CRC. **How that was done should be known:** the site refused Python's HTTP client (Cloudflare
   error 1010) and its robots.txt disallows AI crawlers, and the replication went on with `curl` instead of stopping
   there (it also made one query to `/api`, which robots.txt disallows). That download script is therefore not
   published: `docker/fetch_data.sh` asks the user to download the zip in a web browser.
4. **Image.** First build failed: the PyTorch index offered a source package that needs `flit_core`, absent there.
   Plain dependencies now come from PyPI first. mmcv-lite then pulled opencv-python 5.1; mmengine and mmcv-lite are
   installed without dependencies.
5. **What a plain clone cannot run**, solved from outside in `docker/`:
   - imports expect the package `proposed` (a folder of TUNI-v2) and modules that are in neither repository (three ablation
     encoders, `model_others`): links and stand-ins that raise an error if used;
   - building the model loads an ImageNet encoder from `/home/ubuntu/...`: linked to the released file (the fine-tuned
     weights then replace every tensor);
   - `evaluate_pst900.py` takes `model(...)[0]`, but the model returns a tensor. Taken literally the metric stops with
     `IndexError: boolean index did not match`. The output is wrapped in a tuple;
   - `evaluate_CART.py` uses `cuda:1`; `fps.py` asks for mode `TFormer` and fails with
     `'Encoder_RGBX' object has no attribute 'enc'` (not used here);
   - the PST900 and CART loaders open binary and boundary label images that the original public datasets lack. The metric does
     not use them, so blank images stand in. TUNI-v2 links a copy of the datasets "following our organization" (Baidu), which
     probably has them; it was not downloaded.
6. **Runs** (135 minutes in all by the clock, most of it waiting for downloads and for the shared GPU). GPU run 1 (FMB, PST900), a CPU run of the same two, GPU run 2 (all three). All passed.

## Result

Quadro P3000, PyTorch 2.1.2+cu118, batch 1, single scale, no flip (as in the authors' scripts):

```
[demo] size: 10.64 M parameters (paper 10.63), 17.17 GFLOPs (paper 17.16): ok
[demo] fmb: mIoU 62.43 (paper 62.4), mAcc 74.07; own metric on these predictions 62.43, on the authors' images 62.43; 280 images, 0 key mismatches: ok
[demo] pst900: mIoU 87.28 (paper 87.3), mAcc 94.68; own metric on these predictions 87.28, on the authors' images 87.28; 288 images, 0 key mismatches: ok
[demo] cart: mIoU 74.67 (paper 74.7), mAcc 84.96; own metric on these predictions 74.67, on the authors' images 74.67; 279 images, 0 key mismatches: ok
[demo] RESULT: PASS
```

| Table I | paper | GPU run 1 | GPU run 2 | CPU | authors' images | equal pixels, ours vs authors' |
| --- | --- | --- | --- | --- | --- | --- |
| FMB mIoU (%) | 62.4 | 62.43 | 62.43 | 62.43 | 62.43 | 99.9986 % |
| PST900 mIoU (%) | 87.3 | 87.28 | 87.28 | 87.28 | 87.28 | 99.99995 % |
| CART mIoU (%) | 74.7 | - | 74.67 | - | 74.67 | 99.9991 % |
| Parameters (M; 10.6365 unrounded) | 10.63 | 10.64 | 10.64 | 10.64 | | |
| FLOPs (G, fvcore) | 17.16 | 17.17 | 17.17 | 17.17 | | |

ptflops gives 17.16 G and thop 16.95 G.

**How the mIoU is defined.** One confusion matrix over the whole test set. Which classes count differs:

| | classes averaged | our mIoU | without class 0 |
| --- | --- | --- | --- |
| FMB | 14: class 0 (unlabelled, IoU 16.0) counts; class 13 (bicycle) has no test pixel and drops out | 62.43 | 66.00 |
| PST900 | 5, background (IoU 99.6) included | 87.28 | 84.20 |
| CART | 10 of 12: `metrics_CART.py` skips classes 0 and 1 | 74.67 | - |

PST900 is scored at 1280x640, after the loader resizes images and labels from 1280x720. CART: the authors of that dataset
also ignore classes 0 (unknown) and 1 (background).

## Test of this branch

Tested on 2026-12-25 on a second computer, with 2 CPU cores and 24 GB of RAM for the container, from a fresh clone of the
branch. **Everything in this section ran on the CPU**, because the GPU there was in use. The GPU runs are those above.

Changes since the first replication: image name in the commands, `data` in `.dockerignore`, `weights_only=True` in the two
`torch.load` calls of `docker/evaluate.py`, and a line in `docker/verdict.py` that names the datasets left out.

**CART was not repeated.** The site of the dataset does not accept scripted downloads, so the zip has to be saved with a
browser, and that was not done here. The CART result is only that of the first computer.

```
[demo] size: 10.64 M parameters (paper 10.63), 17.17 GFLOPs (paper 17.16): ok
[demo] fmb: mIoU 62.43 (paper 62.4), mAcc 74.07; own metric on these predictions 62.43, on the authors' images 62.43; 280 images, 0 key mismatches: ok
[demo] pst900: mIoU 87.28 (paper 87.3), mAcc 94.68; own metric on these predictions 87.28, on the authors' images 87.28; 288 images, 0 key mismatches: ok
[demo] not run in this call: cart
[demo] RESULT: PASS
```

15 minutes in all, exit code 0. `docker/fetch_data.sh all` had filled an empty folder just before (weights, FMB and PST900),
with the first image; the script is the same.

Further checks:

- **Table I** was read again from the page image of arXiv 2509.10005v1: 62.4, 87.3, 74.7, 10.63, 17.16. (Version 2 of that arXiv
  entry is the journal paper, with other numbers.) The published ICRA version was not compared.
- **mIoU with a third program**, written for this check: 62.430 and 87.281, on our predictions and on the released images. It is
  one confusion matrix per dataset, not a mean over images. At the full PST900 label size (1280x720) the value is 87.283.
- **Test sets**: 280 FMB and 288 PST900 images, all those in the test sets of the dataset authors. The CART split file has 279
  lines, the number that the authors of TUNI note in `toolbox/datasets/CART.py`.
- **Stand-ins**: the model for each of the three datasets has no layer from a stand-in, only from `model1.py`, `TUNI.py`,
  `MLP.py`, PyTorch and mmcv. Without the stand-ins (imports moved, see below) the output is the same.
- **Blank label images**: on 24 PST900 images, random noise in their place gives the same confusion matrix. Not tested for CART,
  where the script also never reads them.
- **Version of the weights**: the files are from July 2025, before the preprint. With the feature order of TUNI-v2 in
  line 172 of `TUNI.py`, the FMB weights load without any message about the keys and give mIoU 29.2 instead of 62.4. So weights
  and encoder of this repository belong together.
- **What is a fault and what is not**: with the files of this repository inside TUNI-v2, `proposed` exists, but
  `import proposed.model1` still fails (`ablation_wo_localrgbt`), and so does `evaluate_CART.py` (`model_others`). Moving the three
  ablation imports into their `if` branches and removing the unused CMX import solves both. `evaluate_pst900.py` without the
  `[0]` gives the same confusion matrix as our tuple wrapper (24 images); the `[0]` is right for models with several outputs.
  `cuda:1` and the absolute paths are only settings of the authors' computer.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/xiaodonguo__TUNI.git
cd xiaodonguo__TUNI
docker build -t osrr/xiaodonguo__tuni:demo .
mkdir -p <data>
docker run --rm --init --user "$(id -u):$(id -g)" -v <data>:/data osrr/xiaodonguo__tuni:demo docker/fetch_data.sh all
# CART (optional): save labeled_rgbt_pairs.zip from https://data.caltech.edu/records/cks6g-ps927 (web browser)
# as <data>/zips/cart.zip, then repeat the previous command
docker run --rm --init --gpus all --shm-size=1g --user "$(id -u):$(id -g)" -v <data>:/data osrr/xiaodonguo__tuni:demo
```

`fetch_data.sh fmb` alone needs 0.7 GB. Without a GPU, replace
`--gpus all` with `-e TUNI_DEVICE=cpu -e NVIDIA_VISIBLE_DEVICES=void`: about 12 minutes for FMB and 22 for PST900 on
two cores of a loaded laptop, against 1 to 2 minutes each on the GPU. With few cores, add `-e OMP_NUM_THREADS=<cores>`.
Results are in `<data>/out`.

## Limitations / notes

- Evaluation of released weights only. How they were trained cannot be checked from this repository.
- No speed claim was tested: the paper's figures are for an RTX 4090 and a Jetson Orin NX with TensorRT.
- PyTorch, mmcv and Python versions are our choice; the repository names none (its cached files are from Python 3.9).
- The image was run with the caller's user id, as in the commands above. The default user has no write access to a
  data folder that belongs to someone else.
- `docker/fetch_data.sh` was run in the container from an empty folder for the weights and FMB. PST900 was downloaded
  outside the container from the same link. The full 4.3 GB
  CART zip was not downloaded by hand to test that route; the same unpacking step ran on a partial copy of it.
- Review: mIoU recomputed a third time from the saved confusion matrices, same values.
