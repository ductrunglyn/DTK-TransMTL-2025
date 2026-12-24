"""R3.10 - synonym resource restricted to the training split.
Drops every entry (head or member) whose normalised form is a gold keyphrase of val or test but NOT of train.
Entries that are not gold keyphrases in any split are kept, because they carry no label information. Groups with
fewer than two entries are dropped. If a head is dropped, the first remaining member becomes the head (the
embedding step uses the set of entries only, so the head has no special role).
Output: vietnamese_synonyms_train_only.json in the data folder and Results_Score/phan_bien/DONG_NGHIA_CHI_TRAIN.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import json, sys
import pandas as pd
ST = paths.BASELINES_DIR; sys.path.insert(0, ST)
from danh_gia import normalize_phrase, parse_keywords_field
SPLIT = paths.SPLIT_DIR
GOC = paths.SYNONYM_ORIGINAL_PATH
RA = paths.SYNONYM_TRAIN_ONLY_PATH
gold = {s: {normalize_phrase(k) for x in pd.read_csv(f"{SPLIT}/{s}.csv").cleaned_keywords for k in parse_keywords_field(x)}
        for s in ["train", "val", "test"]}
ro = (gold["val"] | gold["test"]) - gold["train"]
chuan = lambda w: normalize_phrase(str(w).strip().rstrip("."))
syn = json.load(open(GOC, encoding="utf-8"))
moi, bo_muc, bo_dau, bo_nhom = {}, [], 0, 0
for dau, ds in syn.items():
    giu = [w for w in [dau] + list(ds) if chuan(w) not in ro]
    bo_muc += [w for w in [dau] + list(ds) if chuan(w) in ro]
    bo_dau += chuan(dau) in ro
    if len(giu) < 2:
        bo_nhom += 1; continue
    k = giu[0]; j = 1
    while k in moi:  # two groups with the same new head: keep both (trailing space in the key; the embedding step strips it)
        k = giu[0] + " " * j; j += 1
    moi[k] = giu[1:]
json.dump(moi, open(RA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
tv_moi = {chuan(w) for k, v in moi.items() for w in [k] + v}
tk = {"goc": {"so_nhom": len(syn), "so_muc": sum(len(v) + 1 for v in syn.values())},
      "chi_train": {"so_nhom": len(moi), "so_muc": sum(len(v) + 1 for v in moi.values())},
      "muc_bi_bo": len(bo_muc), "muc_dau_bi_bo": bo_dau, "nhom_bi_bo": bo_nhom, "nhom_trung_muc_dau_moi": sum(k != k.strip() for k in moi),
      "kiem_tra_con_muc_chi_o_val_test": len(tv_moi & ro), "vi_du_muc_bi_bo": bo_muc[:30]}
json.dump(tk, open("Results_Score/phan_bien/DONG_NGHIA_CHI_TRAIN.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(tk, ensure_ascii=False, indent=1))
