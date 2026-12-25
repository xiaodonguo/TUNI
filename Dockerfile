# TUNI (ICRA 2026): RGB-T semantic segmentation, evaluation of the released weights.
#
# Build:  docker build -t tuni:demo .
# Data:   mkdir -p <data> && docker run --rm --init --user "$(id -u):$(id -g)" \
#             -v <data>:/data tuni:demo docker/fetch_data.sh fmb
#         (fmb | pst900 | cart | all; the weights are always fetched. About 0.7 GB for fmb, 2.1 GB with pst900;
#         cart needs a zip downloaded by hand, see docker/fetch_data.sh)
# Run:    docker run --rm --init --gpus all --shm-size=1g --user "$(id -u):$(id -g)" \
#             -v <data>:/data tuni:demo docker/run_demo.sh fmb
#         (one or more of fmb pst900 cart; default: every dataset found in <data>; --shm-size=1g is for the loaders)
# CPU:    leave out --gpus all and add -e TUNI_DEVICE=cpu -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=<cores>
#
# PyTorch cu118 supports GPUs from Maxwell/Pascal on; the code and weights are for non-commercial use only.
FROM python:3.10-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# PyTorch's own index refuses some of the plain dependencies today, so they come from PyPI first.
RUN pip install --no-cache-dir "numpy==1.26.4" "setuptools==69.5.1" "pillow==10.3.0" "typing-extensions==4.12.2" \
        "sympy==1.12" "networkx==3.2.1" "jinja2==3.1.4" "fsspec==2024.5.0" "filelock==3.14.0" "requests==2.32.3"
RUN pip install --no-cache-dir torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
# mmengine and mmcv ask for the newest opencv-python (needs libGL and NumPy 2): install them without dependencies.
RUN pip install --no-cache-dir "opencv-python-headless==4.9.0.80" "scikit-learn==1.4.2" "matplotlib==3.8.4" \
        "tqdm==4.66.4" "addict==2.4.0" "pyyaml==6.0.1" "yapf==0.40.2" "rich==13.7.1" "termcolor==2.4.0" \
        "packaging==24.0" "ptflops==0.7.3" "fvcore==0.1.5.post20221221" \
    && pip install --no-cache-dir --no-deps "mmengine==0.10.4" "mmcv-lite==2.1.0" "thop==0.1.1.post2209072238"

# The code imports itself as the package "proposed", next to "toolbox": rebuild that layout with links.
COPY . /opt/tuni/src
RUN cd /opt/tuni \
    && cp -r src/docker/stubs/proposed src/docker/stubs/model_others . \
    && ln -s /opt/tuni/src/model1.py proposed/model1.py \
    && ln -s /opt/tuni/src/decoder proposed/decoder \
    && ln -s /opt/tuni/src/backbone_model/TUNI.py proposed/backbone_model/TUNI.py \
    && for f in toolbox configs docker fps.py evaluate_FMB.py evaluate_pst900.py evaluate_CART.py; do \
           ln -s "/opt/tuni/src/$f" "$f"; done \
    && d=/home/ubuntu/code/pretrain_weight/model3_384_2242/TUNI/RGB_T \
    && mkdir -p "$d" \
    && ln -s "/data/release/TUNI/pretrained weights on ImageNet/Encoder_RGBT.pth.tar" "$d/model_best.pth.tar" \
    && chmod -R a+rX /opt/tuni /home/ubuntu \
    && useradd --create-home --uid 1000 tuni

ENV PYTHONPATH=/opt/tuni PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/mpl HOME=/tmp
WORKDIR /opt/tuni
USER tuni
CMD ["docker/run_demo.sh"]
