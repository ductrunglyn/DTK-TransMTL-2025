"""R1.4 — chon TRUOC (chua xem ket qua) 300 bai test phan tang theo do dai (3 nhom) x chu de chinh, seed 42.
Dung chung cho LLM giam khao va danh gia bang nguoi. Ra Results_Score/phan_bien/MAU_DANH_GIA_300.csv"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import re, numpy as np, pandas as pd
d = pd.read_csv(paths.SPLIT_DIR + "/test.csv")
d["do_dai"] = d.content.str.split().str.len(); d["nhom_dai"] = pd.qcut(d.do_dai, 3, labels=["ngan", "vua", "dai"])
def chinh(x):
    t = [c for c in re.findall(r"'([^']+)'", str(x)) if c != "con_nguoi"]
    return t[0] if t else "con_nguoi"
d["chu_de"] = d.topic.map(chinh)
rng = np.random.RandomState(42); tang = d.groupby(["nhom_dai", "chu_de"], observed=True)
mau = []
for (_, _), g in tang:          # phan bo ty le theo kich thuoc tang, it nhat 1
    k = max(1, int(round(300 * len(g) / len(d)))); mau += g.sample(min(k, len(g)), random_state=rng).article_id.tolist()
mau = list(dict.fromkeys(mau))
if len(mau) > 300: mau = list(rng.choice(mau, 300, replace=False))
elif len(mau) < 300: mau += list(rng.choice(sorted(set(d.article_id) - set(mau)), 300 - len(mau), replace=False))
out = d.set_index("article_id").loc[mau, ["nhom_dai", "chu_de", "do_dai"]].reset_index()
out.to_csv("Results_Score/phan_bien/MAU_DANH_GIA_300.csv", index=False)
print(len(out), out.nhom_dai.value_counts().to_dict(), out.chu_de.value_counts().to_dict())
