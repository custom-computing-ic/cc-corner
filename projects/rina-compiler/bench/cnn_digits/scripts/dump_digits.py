"""
Dump the sklearn-bundled `load_digits` dataset to a .npz the alkaid venv can
read (the alkaid venv has NO sklearn, and NOTHING here downloads from the
network — load_digits ships inside sklearn as a data file).

RUN WITH THE ANACONDA BASE PYTHON (it has sklearn 1.2.2):
    /Users/Aru/anaconda3/bin/python3 bench/cnn_digits/scripts/dump_digits.py

Writes bench/cnn_digits/data/digits.npz with
    x         float32 (1797, 8, 8, 1)  pixels 0..16 scaled to [0, 1] (x / 16)
    y         int64   (1797,)          class labels 0..9
    idx_train int64   (1437,)          seeded 80% split (seed 42, stratified)
    idx_test  int64   (360,)           seeded 20% split
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "data" / "digits.npz"


def main() -> int:
    """Write data/digits.npz (pixels scaled to [0,1] + the seeded split indices)."""
    d = load_digits()
    # load_digits pixels are integers 0..16; scale to [0, 1] as float32 and
    # reshape to NHWC with a single grayscale channel.
    x = (d.data.astype(np.float32) / 16.0).reshape(-1, 8, 8, 1)
    y = d.target.astype(np.int64)
    idx = np.arange(len(y), dtype=np.int64)
    idx_train, idx_test = train_test_split(
        idx, test_size=0.2, random_state=SEED, stratify=y)
    idx_train = np.sort(idx_train)
    idx_test = np.sort(idx_test)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, x=x, y=y, idx_train=idx_train, idx_test=idx_test)
    print(f"wrote {OUT}")
    print(f"  x {x.shape} {x.dtype} range [{x.min():.4f}, {x.max():.4f}]")
    print(f"  y {y.shape} {y.dtype} classes {sorted(set(y.tolist()))}")
    print(f"  idx_train {idx_train.shape}  idx_test {idx_test.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
