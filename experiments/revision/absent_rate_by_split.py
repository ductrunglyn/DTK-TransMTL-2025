"""Present / absent gold-keyphrase rate on each split (train / val / test) and on the whole corpus.

Uses the same presence rule as the scorer (transmtl.evaluation._cum_co_trong_bai): a gold phrase is present
if its syllable tokens (NFC, lower case, "_" -> space, punctuation removed; transmtl.evaluation.tach_tu_xet_co_mat)
occur contiguously in the article tokenised the same way (fixed 17/12/2026; before: whitespace split).
Shows that the absent rate (Table 2) is a property of the corpus, not of the test split.
Output: Results_Score/phan_bien/TY_LE_VANG_MAT_THEO_TAP.json
Run from the repo root: python experiments/revision/absent_rate_by_split.py
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import json
from transmtl import paths
_sys.path.insert(0, paths.BASELINES_DIR)
import pandas as pd
from danh_gia import parse_keywords_field, normalize_phrase
from transmtl.evaluation import _cum_co_trong_bai, tach_tu_xet_co_mat

out, tong_co, tong_vang = {}, 0, 0
for s in ["train", "val", "test"]:
    d = pd.read_csv(f"{paths.SPLIT_DIR}/{s}.csv")
    co = vang = 0
    for c, k in zip(d.content, d.cleaned_keywords):
        tu = tach_tu_xet_co_mat(c if isinstance(c, str) else "")  # 17/12
        gs = {normalize_phrase(x) for x in parse_keywords_field(k) if str(x).strip()}
        a = sum(not _cum_co_trong_bai(g, tu) for g in gs)
        co += len(gs) - a; vang += a
    out[s] = {"cum_vang": co + vang, "co_trong_bai": co, "vang_mat": vang,
              "ty_le_co_trong_bai": co / (co + vang), "ty_le_vang_mat": vang / (co + vang)}
    tong_co += co; tong_vang += vang
out["toan_kho"] = {"cum_vang": tong_co + tong_vang, "co_trong_bai": tong_co, "vang_mat": tong_vang,
                   "ty_le_co_trong_bai": tong_co / (tong_co + tong_vang), "ty_le_vang_mat": tong_vang / (tong_co + tong_vang)}
_os.makedirs("Results_Score/phan_bien", exist_ok=True)
json.dump(out, open("Results_Score/phan_bien/TY_LE_VANG_MAT_THEO_TAP.json", "w"), ensure_ascii=False, indent=2)
for k, v in out.items():
    print(f"{k:9s} {v['cum_vang']:6d} phrases | present {v['ty_le_co_trong_bai']:.4f} | absent {v['ty_le_vang_mat']:.4f}")
