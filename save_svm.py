"""Regenerate the selected SVM from the recorded split for quick demonstrations."""
from pathlib import Path
import csv
import numpy as np
from classify import LABELS, image_array, augment_small, train_svm
from argparse import ArgumentParser
p = ArgumentParser()
p.add_argument("--data", type=Path, required=True)
args = p.parse_args()
with open("results/split.csv") as f:
    rows = list(csv.DictReader(f))
def part(name):
    subset = [r for r in rows if r["split"] == name]
    return np.stack([image_array(args.data/r["file"]) for r in subset]), np.array([LABELS.index(r["class"]) for r in subset])
a, ya = part("train")
b, yb = part("validation")
c, yc = part("test")
a, ya = augment_small(a, ya)
pred, C, score = train_svm(a, ya, b, yb, c)
np.save("results/svm_recheck.npy", pred)
