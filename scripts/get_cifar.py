"""Cache CIFAR-10 as a single .npz from the GitHub image mirror.

The canonical host (cs.toronto.edu) is unreachable from this environment, so
the images come from github.com/YoongiKim/CIFAR-10-images. Those are JPEGs,
i.e. lossily recompressed: fine for comparing methods that all see identical
data, but absolute accuracy will not match published CIFAR-10 numbers.

    python scripts/get_cifar.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

REPO = "https://github.com/YoongiKim/CIFAR-10-images.git"
DATA = Path(__file__).resolve().parent.parent / "data"
SRC = DATA / "cifar10-images"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog",
           "frog", "horse", "ship", "truck"]


def _load_split(split, seed=0):
    """Read one split, then shuffle it.

    The mirror stores images in per-class folders, so reading them in order
    gives an array sorted by label. Any code that takes a subset with a slice
    would then get only the first few classes -- a 2-class problem dressed up
    as CIFAR-10. The shuffle is seeded, so the cache is reproducible.
    """
    xs, ys = [], []
    for label, name in enumerate(CLASSES):
        for f in sorted((SRC / split / name).glob("*.jpg")):
            xs.append(np.asarray(Image.open(f), dtype=np.uint8))
            ys.append(label)
    x = np.stack(xs); y = np.asarray(ys, dtype=np.int64)
    perm = np.random.default_rng(seed).permutation(len(y))
    return x[perm], y[perm]


def load(cache=True):
    DATA.mkdir(exist_ok=True)
    npz = DATA / "cifar10.npz"
    if cache and npz.exists():
        with np.load(npz) as f:
            return {k: f[k] for k in f.files}

    if not SRC.exists():
        print(f"cloning {REPO} ...")
        subprocess.run(["git", "clone", "--depth", "1", "-q", REPO, str(SRC)], check=True)

    out = {}
    for split, keys in (("train", ("train_x", "train_y")), ("test", ("test_x", "test_y"))):
        print(f"reading {split} images ...")
        x, y = _load_split(split)
        out[keys[0]], out[keys[1]] = x, y
    np.savez_compressed(npz, **out)
    print(f"cached to {npz}")
    return out


if __name__ == "__main__":
    d = load()
    for k, v in d.items():
        print(f"{k:<8} {v.shape} {v.dtype}")
