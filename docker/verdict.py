"""Compare the results in $TUNI_OUT with Table I of the paper and print the result line.

Tolerances were fixed before the first run: mIoU +-0.5 points, parameters +-1 %, FLOPs +-2 %.
"""
import json
import os
import sys
from pathlib import Path

OUT = Path(os.environ.get("TUNI_OUT", os.path.join(os.environ.get("TUNI_DATA", "/data"), "out")))
PAPER_MIOU = {"fmb": 62.4, "pst900": 87.3, "cart": 74.7}
PAPER_PARAMS, PAPER_FLOPS = 10.63, 17.16


def main():
    checks = []
    size = json.loads((OUT / "complexity.json").read_text())
    flops = size["GFLOPs"]["fvcore"]
    ok = abs(size["params_M"] / PAPER_PARAMS - 1) <= 0.01 and abs(flops / PAPER_FLOPS - 1) <= 0.02
    checks.append(ok)
    print(f"[demo] size: {size['params_M']:.2f} M parameters (paper {PAPER_PARAMS}), "
          f"{flops:.2f} GFLOPs (paper {PAPER_FLOPS}): {'ok' if ok else 'DIFFERS'}")
    for name in sys.argv[1:]:
        report = json.loads((OUT / name / "report.json").read_text())
        own = json.loads((OUT / name / "recomputed.json").read_text())
        authors = json.loads((OUT / name / "recomputed_authors_images.json").read_text())
        miou = report["authors_metric"]["mIou"]
        keys = len(report["missing_keys"]) + len(report["unexpected_keys"])
        ok = keys == 0 and abs(round(miou, 1) - PAPER_MIOU[name]) <= 0.5 + 1e-9
        ok = ok and abs(own["miou_authors_definition"] - miou) <= 0.05 and own["missing"] == 0
        checks.append(ok)
        print(f"[demo] {name}: mIoU {miou:.2f} (paper {PAPER_MIOU[name]}), mAcc {report['authors_metric']['class_acc']:.2f}; "
              f"own metric on these predictions {own['miou_authors_definition']:.2f}, on the authors' images "
              f"{authors['miou_authors_definition']:.2f}; {own['images']} images, {keys} key mismatches: "
              f"{'ok' if ok else 'DIFFERS'}")
    left_out = [name for name in PAPER_MIOU if name not in sys.argv[1:]]
    if left_out:
        print("[demo] not run in this call:", ", ".join(left_out))
    passed = all(checks) and len(checks) > 1
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
