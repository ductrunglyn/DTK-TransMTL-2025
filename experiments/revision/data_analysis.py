"""Data statistics (no GPU): split card (R1.6), synonym resource (R3.10), overlaps in the BIOES labels (R3.11) and
the trajectory of the task weights (R3.7).
Output: Results_Score/phan_bien/PHAN_TICH_DU_LIEU.json, QUY_DAO_TRONG_SO_v4.csv
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import json, re, sys, pickle, unicodedata
from collections import Counter
import numpy as np, pandas as pd
ST = paths.BASELINES_DIR; sys.path.insert(0, ST)
from danh_gia import normalize_phrase
from du_lieu import gan_nhan_bioes, NHAN
SPLIT = paths.SPLIT_DIR; OUT = "Results_Score/phan_bien"
kq = {}
# ---------- 1. split card ----------
d = {s: pd.read_csv(f"{SPLIT}/{s}.csv") for s in ["train", "val", "test"]}
def ngay(x):
    x = str(x)
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", x)
    if m: return "iso", pd.Timestamp(x)
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", x)
    if m: return "thu_ngay_gmt7", pd.Timestamp(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    return "khac", pd.NaT
the = {}
for s, v in d.items():
    p = v.publish_time.map(ngay); dang = p.map(lambda t: t[0]); t = pd.to_datetime(p.map(lambda t: t[1]))
    the[s] = {"so_bai": len(v), "dang_ngay": dang.value_counts().to_dict(),
              "ngay_min_max_theo_dang": {k: [str(t[dang == k].min().date()), str(t[dang == k].max().date())] for k in dang.unique() if k != "khac"},
              "chu_de_don_le": Counter(c for x in v.topic for c in re.findall(r"'([^']+)'", str(x))).most_common(),
              "bai_thieu_tom_tat": int(v.summary.isna().sum()), "bai_thieu_tu_khoa": int(v.cleaned_keywords.isna().sum()),
              "so_cum_removed_TB": float(v.removed_keywords.map(lambda x: len(eval(x)) if isinstance(x, str) and x.startswith("[") else 0).mean())}
kq["the_du_lieu"] = the
# ---------- 2. synonym resource ----------
syn = json.load(open(paths.SYNONYM_ORIGINAL_PATH, encoding="utf-8"))
from danh_gia import parse_keywords_field
gold = {s: set(normalize_phrase(k) for x in v.cleaned_keywords for k in parse_keywords_field(x)) for s, v in d.items()}
dau = {normalize_phrase(k) for k in syn}; tv = {normalize_phrase(w.rstrip(".")) for k, ds in syn.items() for w in [k] + ds}
kq["dong_nghia"] = {"so_nhom": len(syn), "kich_thuoc_nhom_TB": float(np.mean([len(v) + 1 for v in syn.values()])),
    "kich_thuoc_nhom_min_max": [min(len(v) + 1 for v in syn.values()), max(len(v) + 1 for v in syn.values())],
    "so_muc_khac_nhau": len(tv), "muc_nhieu_am_tiet": float(np.mean([len(w.split()) > 1 for w in tv])),
    "muc_dau_trong_tu_khoa_vang": {s: len(dau & g) for s, g in gold.items()},
    "muc_dau_CHI_co_trong_test": len(dau & gold["test"] - gold["train"] - gold["val"]),
    "moi_muc_trong_tu_khoa_vang": {s: len(tv & g) for s, g in gold.items()},
    "moi_muc_CHI_co_trong_test": len(tv & gold["test"] - gold["train"] - gold["val"]),
    "vi_du": dict(list(syn.items())[:3])}
log = open("logs/data_fkd/SinhTK_CQK_GSG2_FTMT.log", encoding="utf-8", errors="ignore").read()
m = re.findall(r"(?:đồng bộ vector cho|synchronised vectors of) (\d+) ", log); kq["dong_nghia"]["nhom_dong_bo_duoc_trong_v4"] = int(m[-1]) if m else None
m = re.findall(r"\[(?:NHUNG SUA|EMBEDDING)\] fastText[^\n]*", log); kq["fasttext_khop"] = m[-1] if m else None
# ---------- 3. BIOES: phrases present in the article, phrases lost by overlap ----------
bai = pickle.load(open(f"{ST}/cache/test.pkl", "rb"))
tong = co_trong_bai = duoc_gan = 0; bo_chong = 0
for b in bai:
    y = gan_nhan_bioes(b["content"], b["at"], b["gold"])
    noi = normalize_phrase(" ".join(s for s, _, _ in b["at"]))
    spans = set(); i = 0
    while i < len(y):
        if y[i] == NHAN["S"]: spans.add(normalize_phrase(b["content"][b["at"][i][1]:b["at"][i][2]])); i += 1; continue
        if y[i] == NHAN["B"]:
            j = i
            while j + 1 < len(y) and y[j + 1] in (NHAN["I"], NHAN["E"]):
                j += 1
                if y[j] == NHAN["E"]: break
            spans.add(normalize_phrase(b["content"][b["at"][i][1]:b["at"][j][2]])); i = j + 1; continue
        i += 1
    for g in {normalize_phrase(x) for x in b["gold"]}:
        tong += 1
        if g and re.search(r"(?<!\w)" + re.escape(g) + r"(?!\w)", normalize_phrase(b["content"])):
            co_trong_bai += 1
            if g in spans: duoc_gan += 1
            else: bo_chong += 1
kq["bioes_test"] = {"cum_vang": tong, "co_trong_bai": co_trong_bai, "duoc_gan_nhan": duoc_gan, "co_trong_bai_nhung_khong_gan_duoc": bo_chong,
                    "ty_le_khong_gan_duoc_trong_cum_co_trong_bai": bo_chong / max(co_trong_bai, 1)}
# ---------- 4. trajectory of the task weights ----------
rows = []; ep = None
for line in log.splitlines():
    if line.startswith("Epoch "):
        m = re.match(r"Epoch (\d+)/\d+ \| Train Loss ([\d.]+) \| Val SumLoss ([\d.]+) \| Val KeyLoss ([\d.]+)", line)
        if m: ep = {"epoch": int(m[1]), "train_loss_tron": float(m[2]), "val_L_tom_tat": float(m[3]), "val_L_tu_khoa": float(m[4])}; rows.append(ep)
    elif ep is not None and line.startswith("Auto-balancing"):
        m = re.search(r"Sum ~ ([\d.]+), Key ~ ([\d.]+)", line); ep["w_tom_tat"], ep["w_tu_khoa"] = float(m[1]), float(m[2])
    elif ep is not None and ("|grad tom tat| / |grad tu khoa|" in line or "|summary grad| / |keyphrase grad|" in line):
        ep["ty_le_chuan_grad_tt_tk"] = float(line.rsplit(":", 1)[1])
    elif ep is not None and line.startswith("Metrics:"):
        m = re.search(r"Key F1 ([\d.]+) \| Val Score ([\d.]+)", line); ep["val_F1"], ep["val_score"] = float(m[1]), float(m[2])
q = pd.DataFrame(rows); q.to_csv(f"{OUT}/QUY_DAO_TRONG_SO_v4.csv", index=False)
kq["quy_dao_trong_so_v4"] = {"so_epoch": len(q), "w_tom_tat_dau_cuoi_min_max": [q.w_tom_tat.iloc[0], q.w_tom_tat.iloc[-1], q.w_tom_tat.min(), q.w_tom_tat.max()],
                             "ty_le_grad_dau_cuoi": [q.ty_le_chuan_grad_tt_tk.iloc[0], q.ty_le_chuan_grad_tt_tk.iloc[-1]] if "ty_le_chuan_grad_tt_tk" in q else None}
json.dump(kq, open(f"{OUT}/PHAN_TICH_DU_LIEU.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in kq.items() if k != "the_du_lieu"}, ensure_ascii=False, indent=1, default=str)[:4000])
print({s: {k: v for k, v in t.items() if k != "chu_de_don_le"} for s, t in the.items()})
print(the["test"]["chu_de_don_le"])
