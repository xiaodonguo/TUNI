"""Unpack the downloaded archives into the folder layout that the authors' loaders expect.

Only test-set files are written. The loaders also open binary and boundary label images which
the evaluation never uses and which are not in the public datasets: blank images stand in.
"""
import os
import sys
import zipfile
from pathlib import Path

from PIL import Image

DATA = Path(os.environ.get("TUNI_DATA", "/data"))
ZIPS = DATA / "zips"


def extract(archive, wanted):
    """wanted: function (member name) -> output path or None."""
    n = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir() or "__MACOSX" in info.filename:
                continue
            out = wanted(info.filename)
            if out is None:
                continue
            if ".." in Path(info.filename).parts:
                raise ValueError(f"unsafe path {info.filename}")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(info))
            n += 1
    return n


def blank(size, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size).save(path)


def fmb():
    root = DATA / "FMB"
    print("FMB files:", extract(ZIPS / "fmb_test.zip", lambda m: root / m))
    names = sorted(p.name for p in (root / "test/Label").glob("*.png"))
    (root / "test.txt").write_text("\n".join(names) + "\n")
    print("FMB test images:", len(names))


def pst900():
    root = DATA / "PST900"

    def wanted(member):
        parts = Path(member).parts
        if "test" in parts and parts[-2] in ("rgb", "thermal", "labels"):
            return root / "test" / parts[-2] / parts[-1]
        return None

    print("PST900 files:", extract(ZIPS / "pst900.zip", wanted))
    names = sorted(p.stem for p in (root / "test/labels").glob("*.png"))
    (root / "test.txt").write_text("\n".join(names) + "\n")
    for name in names:
        for kind in ("bound", "binary_labels"):
            blank((1280, 720), root / "test" / kind / f"{name}.png")
    print("PST900 test images:", len(names))


def cart():
    root = DATA / "CART"
    splits = root / "rgbt_splits"
    splits.mkdir(parents=True, exist_ok=True)
    need = set()
    labels = set()
    for name in ("rgb_test.txt", "thermal16_test.txt"):
        text = (ZIPS / name).read_text()
        (splits / name).write_text(text)
        for line in text.split("\n"):
            if line.strip():
                first, label = (s.strip() for s in line.split(","))
                need.update((first, label))
                labels.add(label)

    def wanted(member):
        rel = member.split("/", 1)[-1]
        return root / rel if rel in need else None

    print("CART files:", extract(ZIPS / "cart.zip", wanted), "of", len(need))
    for label in labels:
        for kind in ("binary", "boundary"):
            blank((960, 640), root / label.replace("annotations", kind))
    print("CART test images:", len(labels))


def main():
    release = DATA / "release"
    if not (release / "TUNI").exists():
        print("release files:", extract(ZIPS / "TUNI.zip", lambda m: release / m))
    for name in sys.argv[1:]:
        {"fmb": fmb, "pst900": pst900, "cart": cart}[name]()


if __name__ == "__main__":
    main()
