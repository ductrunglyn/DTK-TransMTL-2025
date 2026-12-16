"""R3.11 - statistics of the BIOES labels that TransMTL actually builds for its auxiliary CRF head.

Labelling rule implemented in transmtl/data_utils.py (MultiTaskDataset._keywords_to_bioes_subword):
  * keyphrases are processed in the editor's order;
  * each keyphrase is located by case-insensitive substring search in the article (no word-boundary check);
  * only its FIRST occurrence inside the first 512 BPE tokens is labelled (B I* E, or S for one token);
  * a later keyphrase overwrites the labels of an earlier one where they overlap.
This script rebuilds the labels exactly as in training and counts what that rule does. No model is run.
Output: Results_Score/phan_bien/BIOES_TRANSMTL.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
import json

import pandas as pd

from transmtl import paths
from transmtl.config import LABELS, LEN_IN, LEN_OUT
from transmtl.data_utils import MultiTaskDataset
from transmtl.preprocessing import normalize_keyword_for_matching, normalize_text, parse_keywords_field

B, I, E, S, O = (LABELS[k] for k in "BIESO")
kq = {}
for tap in ("train", "test"):
    ds = MultiTaskDataset(_os.path.join(paths.SPLIT_DIR, f"{tap}.csv"), tokenizer_dir=paths.TOKENIZER_DIR,
                          max_len_in=LEN_IN, max_len_out=LEN_OUT, add_special_tokens=True, allow_overlapping=False,
                          vocab_size=40000, min_frequency=3, keywords_col="cleaned_keywords", ensure_tokenizer=False,
                          cum_goc=True)
    c = dict(bai=len(ds.labels), cum_vang=0, gan_nhan=0, con_nguyen=0, bi_ghi_de=0,
             bai_chuoi_khong_hop_le=0, vi_pham_chuyen_trang_thai=0)
    for lab, spans, txt in zip(ds.labels, ds.keyword_maps, ds.raw_texts):
        prev, bad = O, 0
        for y in lab:
            if y in (I, E) and prev not in (B, I):
                bad += 1
            if prev in (B, I) and y not in (I, E):
                bad += 1
            prev = y
        bad += prev in (B, I)
        c["vi_pham_chuyen_trang_thai"] += bad
        c["bai_chuoi_khong_hop_le"] += bad > 0
        rec, i = set(), 0
        while i < len(lab):
            if lab[i] == S:
                rec.add((i, i)); i += 1; continue
            if lab[i] == B:
                j = i + 1
                while j < len(lab) and lab[j] == I:
                    j += 1
                if j < len(lab) and lab[j] == E:
                    rec.add((i, j)); i = j + 1; continue
            i += 1
        for sp in spans:
            c["cum_vang"] += 1
            if not sp:
                continue
            c["gan_nhan"] += 1
            t = [int(x) - 1 for x in sp.split()]
            if (t[0], t[-1]) in rec:
                c["con_nguyen"] += 1
            else:
                c["bi_ghi_de"] += 1
    kq[tap] = c
    print(tap, c, flush=True)

# word-boundary and repeated-occurrence counts on the raw text (same matcher, character level)
for tap in ("train", "test"):
    df = pd.read_csv(_os.path.join(paths.SPLIT_DIR, f"{tap}.csv"))
    giua_tu = lap = tong = 0
    for kws, txt in zip(df["cleaned_keywords"], df["content"].astype(str).map(normalize_text)):
        low = txt.lower()
        for kw in parse_keywords_field(kws):
            k = normalize_keyword_for_matching(kw).lower()
            if not k:
                continue
            vt = [m for m in range(len(low)) if low.startswith(k, m)] if k in low else []
            if not vt:
                continue
            tong += 1
            s, e = vt[0], vt[0] + len(k)
            giua_tu += (s > 0 and low[s - 1].isalnum()) or (e < len(low) and low[e].isalnum())
            lap += len(vt) > 1
    kq[tap].update(co_trong_van_ban=tong, lan_dau_khop_giua_tu=giua_tu, cum_xuat_hien_nhieu_lan=lap)
    print(tap, "matched in text", tong, "| first match inside a word", giua_tu, "| phrases with >1 occurrence", lap, flush=True)
_os.makedirs("Results_Score/phan_bien", exist_ok=True)
json.dump(kq, open("Results_Score/phan_bien/BIOES_TRANSMTL.json", "w"), ensure_ascii=False, indent=1)
