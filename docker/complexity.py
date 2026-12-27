"""Parameters and FLOPs of the released model at 480x640, with the three tools the authors import."""
import json
import os
from pathlib import Path

import torch
from fvcore.nn import FlopCountAnalysis
from ptflops import get_model_complexity_info
from thop import profile

from proposed.model1 import Model

LOAD = torch.load


def main():
    torch.load = lambda f, map_location="cpu", **kw: LOAD(f, map_location=map_location, **kw)
    model = Model(mode="TUNI", input="RGBT", n_class=12).eval()
    params = sum(p.numel() for p in model.parameters())
    rgb, thermal = torch.rand(1, 3, 480, 640), torch.rand(1, 3, 480, 640)
    with torch.no_grad():
        fvcore = FlopCountAnalysis(model, (rgb, thermal)).unsupported_ops_warnings(False).total()
        ptflops, _ = get_model_complexity_info(model, (3, 480, 640), as_strings=False, print_per_layer_stat=False,
                                               verbose=False)
        thop, thop_params = profile(model, inputs=(rgb, thermal), verbose=False)
    result = {"params_M": params / 1e6, "thop_params_M": thop_params / 1e6,
              "GFLOPs": {"fvcore": fvcore / 1e9, "ptflops": ptflops / 1e9, "thop": thop / 1e9}}
    out = Path(os.environ.get("TUNI_OUT", os.path.join(os.environ.get("TUNI_DATA", "/data"), "out")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "complexity.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
