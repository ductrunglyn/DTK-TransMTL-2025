"""R1.6 - split manifest: the article IDs of each split, in file order, plus SHA-256 checksums of the split files.

Output (repository root): splits/train_ids.txt, splits/val_ids.txt, splits/test_ids.txt, splits/SHA256SUMS
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
import hashlib

import pandas as pd

from transmtl import paths

RA = _os.path.join(paths.ROOT, "splits")
_os.makedirs(RA, exist_ok=True)
tong, tat_ca = [], []
for tap in ("train", "val", "test"):
    p = _os.path.join(paths.SPLIT_DIR, f"{tap}.csv")
    ids = pd.read_csv(p, usecols=["article_id"])["article_id"].astype(str).tolist()
    assert len(ids) == len(set(ids)), f"duplicate IDs in {tap}"
    tat_ca.append(set(ids))
    with open(_os.path.join(RA, f"{tap}_ids.txt"), "w") as f:
        f.write("\n".join(ids) + "\n")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    tong.append(f"{h}  {tap}.csv")
    print(f"{tap}: {len(ids)} IDs")
assert not (tat_ca[0] & tat_ca[1] or tat_ca[0] & tat_ca[2] or tat_ca[1] & tat_ca[2]), "an ID occurs in two splits"
with open(_os.path.join(RA, "SHA256SUMS"), "w") as f:
    f.write("\n".join(tong) + "\n")
print("no ID shared between splits; written to", RA)
