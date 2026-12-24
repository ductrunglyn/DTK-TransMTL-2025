"""R1.6 - leakage check between train/val/test: exact duplicates and near duplicates (TF-IDF cosine).
Output: Results_Score/phan_bien/RO_RI.json and the list of near-duplicate pairs (csv).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import json, re, unicodedata, os, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
SPLIT = paths.SPLIT_DIR
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "Results_Score", "phan_bien"); os.makedirs(OUT, exist_ok=True)
d = {s: pd.read_csv(f"{SPLIT}/{s}.csv") for s in ["train", "val", "test"]}
def chuan(x): x = unicodedata.normalize("NFC", str(x)).lower(); return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", x)).strip()
kq = {"so_bai": {s: len(v) for s, v in d.items()}}
# 1. Duplicate IDs
ids = {s: set(v.article_id) for s, v in d.items()}
kq["id_trung"] = {f"{a}-{b}": len(ids[a] & ids[b]) for a, b in [("train","val"),("train","test"),("val","test")]}
# 2. Exact duplicates after normalisation
for cot in ["content", "summary", "title"]:
    h = {s: v[cot].map(chuan) for s, v in d.items()}
    kq[f"trung_chinh_xac_{cot}"] = {f"{a}-{b}": int(h[b].isin(set(h[a])).sum()) for a, b in [("train","val"),("train","test"),("val","test")]}
    kq[f"trung_noi_bo_{cot}"] = {s: int(h[s].duplicated().sum()) for s in h}
# 3. Near duplicates: TF-IDF of word 1-2-grams of the content, highest cosine to train (and val -> test)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=500000, sublinear_tf=True, dtype=np.float32)
Xtr = vec.fit_transform(d["train"].content.map(chuan))
X = {"train": Xtr, "val": vec.transform(d["val"].content.map(chuan)), "test": vec.transform(d["test"].content.map(chuan))}
def max_cos(A, B, cung=False):
    best = np.zeros(A.shape[0], np.float32); arg = np.zeros(A.shape[0], np.int64)
    for i in range(0, A.shape[0], 1000):
        S = (A[i:i+1000] @ B.T).toarray()
        if cung: S[np.arange(S.shape[0]), np.arange(i, i+S.shape[0])] = 0
        arg[i:i+1000] = S.argmax(1); best[i:i+1000] = S.max(1)
    return best, arg
nguong = [0.5, 0.7, 0.8, 0.9, 0.95]
cap = []
for a, b in [("test","train"),("val","train"),("test","val")]:
    m, g = max_cos(X[a], X[b])
    kq[f"gan_trung_{a}_toi_{b}"] = {"phan_vi_99": float(np.quantile(m, .99)), "trung_vi": float(np.median(m)),
        **{f">={t}": int((m >= t).sum()) for t in nguong}}
    for i in np.where(m >= 0.7)[0]:
        cap.append({"tap": a, "id": d[a].article_id.iloc[i], "tap_kia": b, "id_kia": d[b].article_id.iloc[g[i]], "cos": float(m[i]),
                    "tieu_de": d[a].title.iloc[i], "tieu_de_kia": d[b].title.iloc[g[i]],
                    "ngay": d[a].publish_time.iloc[i], "ngay_kia": d[b].publish_time.iloc[g[i]]})
m, _ = max_cos(Xtr, Xtr, cung=True)
kq["gan_trung_noi_bo_train"] = {f">={t}": int((m >= t).sum()) for t in nguong}
# 4. Statistics for the dataset card
for s, v in d.items():
    t = pd.to_datetime(v.publish_time, errors="coerce", dayfirst=True)
    kq.setdefault("thoi_gian", {})[s] = [str(t.min()), str(t.max()), int(t.isna().sum())]
    kq.setdefault("chu_de", {})[s] = v.topic.value_counts().to_dict()
pd.DataFrame(cap).sort_values("cos", ascending=False).to_csv(f"{OUT}/RO_RI_cap_gan_trung.csv", index=False)
json.dump(kq, open(f"{OUT}/RO_RI.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in kq.items() if k != "chu_de"}, ensure_ascii=False, indent=1))
