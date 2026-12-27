"""Run the authors' evaluate_<dataset>.py on released weights, without editing them.

What is changed from outside: dataset root, number of loader workers, device name, output folder.
PST900 only: evaluate_pst900.py takes model(...)[0], written for a model that returns a tuple, while
the released model returns one tensor; the output is wrapped in a tuple so that the script can run.
"""
import argparse
import importlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

DATA = Path(os.environ.get("TUNI_DATA", "/data"))
OUT = Path(os.environ.get("TUNI_OUT", DATA / "out"))
DEVICE = os.environ.get("TUNI_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
SETS = {
    "fmb": ("evaluate_FMB", "FMB.json", "FMB", "FMB.pth"),
    "pst900": ("evaluate_pst900", "PST900.json", "PST900", "PST900.pth"),
    "cart": ("evaluate_CART", "CART.json", "CART", "CART.pth"),
}


class TorchOnDevice:
    """The torch module as the evaluation script sees it, with the hard-coded GPU names replaced."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def device(_name):
        return torch.device(DEVICE)

    @staticmethod
    def load(path, map_location=None):
        del map_location
        return torch.load(path, map_location=DEVICE, weights_only=True)


class AsTuple(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def load_state_dict(self, state, strict=True, assign=False):
        return self.model.load_state_dict(state, strict=strict, assign=assign)

    def forward(self, rgb, thermal):
        return (self.model(rgb, thermal),)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=SETS)
    name = parser.parse_args().dataset
    module_name, cfg_name, root, weight_name = SETS[name]
    weight = DATA / "release/TUNI/Donwstream datasets" / weight_name
    if DEVICE == "cpu":  # Encoder_RGBX loads the ImageNet checkpoint without map_location
        load = torch.load
        torch.load = lambda f, map_location="cpu", **kw: load(f, map_location=map_location, **kw)

    cfg = json.loads(Path("configs", cfg_name).read_text())
    cfg["root"] = str(DATA / root)
    cfg["num_workers"] = 2

    module = importlib.import_module(module_name)
    scores = []

    class Recorder(module.runningScore):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            scores.append(self)

    build = module.get_model
    report = {"dataset": name, "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE != "cpu" else None}

    def checked_model(config):
        model = build(config)
        state = torch.load(weight, map_location="cpu", weights_only=True)
        keys = model.load_state_dict(state, strict=False)
        report["missing_keys"] = list(keys.missing_keys)
        report["unexpected_keys"] = list(keys.unexpected_keys)
        report["checkpoint_tensors"] = len(state)
        return AsTuple(model) if name == "pst900" else model

    module.runningScore = Recorder
    module.get_model = checked_model
    module.torch = TorchOnDevice()
    module.args = argparse.Namespace(model_weight=weight, model_pth=weight, load_pth=weight)

    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as logdir:
        Path(logdir, "cfg.json").write_text(json.dumps(cfg))
        os.chdir(out)
        module.evaluate(logdir, save_predict=True, options=["test"])

    overall, iou, acc = scores[-1].get_scores()
    report["authors_metric"] = {re.sub(r"[: ]+$", "", k): 100 * float(v) for k, v in overall.items()}
    report["iou"] = {int(k): 100 * float(v) for k, v in iou.items()}
    report["acc"] = {int(k): 100 * float(v) for k, v in acc.items()}
    np.save(out / "confusion.npy", scores[-1].confusion_matrix)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("missing keys", len(report["missing_keys"]), "unexpected keys", len(report["unexpected_keys"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
