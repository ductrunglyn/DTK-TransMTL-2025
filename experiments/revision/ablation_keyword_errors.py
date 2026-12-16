"""R3.2 - keyphrase errors of the 2 x 2 Synonym x MMoE ablation, seeds 42/41/43, from the saved test predictions.

For each variant and seed: micro P/R/F1, F1 on present and absent keyphrases, phrases per article, and an error
decomposition of the predictions that do not match a gold keyphrase exactly:
  * boundary error: the prediction contains, or is contained in, a gold keyphrase of the article (whole words);
  * other: no word-level overlap of that kind with any gold keyphrase.
Recall is also split by whether the gold keyphrase occurs in the synonym resource (head or member), to test the
hypothesis that synonym alignment blurs keyphrase boundaries. Interaction contrast for a metric m:
  (full - w/o Synonym) - (w/o MMoE - w/o both), with a paired bootstrap CI over articles (2 000 resamples) for F1.
No model is run. Output: Results_Score/phan_bien/LOI_TU_KHOA_2x2.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
import json
import pickle

import numpy as np
import pandas as pd

from transmtl import paths
from transmtl.evaluation import evaluate_keyphrase_full, normalize_phrase
from transmtl.preprocessing import normalize_text

R = paths.RUNS_DIR + "/du_doan/"
te = pd.read_csv(paths.SPLIT_DIR + "/test.csv").set_index("article_id")
syn = json.load(open(paths.SYNONYM_ORIGINAL_PATH, encoding="utf-8"))
SYN = {normalize_phrase(h) for h in syn} | {normalize_phrase(m) for v in syn.values() for m in v}
BIEN = {"full": "SinhTK_CQK_GSG2_FTMT", "no_syn": "V4_NoSyn", "no_mmoe": "V4_NoMMoE", "no_both": "V4_NoMMoE_NoSyn"}
SEEDS = {42: "", 41: "_S41", 43: "_S43"}


def chua(a, b):
    """True if phrase a contains phrase b as whole words (a != b)."""
    return a != b and f" {b} " in f" {a} "


def phan_tich(pred, gold):
    """per-article counts: matched, predicted, gold, boundary FP, other FP, gold-in-syn, matched gold-in-syn."""
    out = []
    for p, g in zip(pred, gold):
        ps = {normalize_phrase(x) for x in p if str(x).strip()}
        gs = {normalize_phrase(x) for x in g if str(x).strip()}
        m = ps & gs
        ranh = sum(1 for x in ps - gs if any(chua(x, y) or chua(y, x) for y in gs))
        gsy = {x for x in gs if x in SYN}
        out.append((len(m), len(ps), len(gs), ranh, len(ps - gs) - ranh, len(gsy), len(m & gsy)))
    return np.array(out)


def f1(c):
    m, p, g = c[:, 0].sum(), c[:, 1].sum(), c[:, 2].sum()
    P, Rr = m / max(p, 1), m / max(g, 1)
    return 2 * P * Rr / max(P + Rr, 1e-12)


kq, vi_du = {}, []
for seed, hau in SEEDS.items():
    dem, kq[seed] = {}, {}
    ids0 = None
    for k, run in BIEN.items():
        b = pickle.load(open(R + f"{run}{hau}_test_fkd_bau_cum.pkl", "rb"))
        ids = list(b["article_id"])
        ids0 = ids0 or ids
        assert ids == ids0
        src = [normalize_text(te.loc[i, "content"]) for i in ids]
        r = evaluate_keyphrase_full(b["pred_kws"], b["gold_kws"], src)
        c = phan_tich(b["pred_kws"], b["gold_kws"])
        dem[k] = (c, b)
        fp = c[:, 3].sum() + c[:, 4].sum()
        kq[seed][k] = {"P": r["micro"]["Precision"], "R": r["micro"]["Recall"], "F1": r["micro"]["F1-score"],
                       "F1_co_trong_bai": r["present"]["F1-score"], "F1_vang_mat": r["absent"]["F1-score"],
                       "R_co_trong_bai": r["present"]["Recall"], "R_vang_mat": r["absent"]["Recall"],
                       "cum_moi_bai": float(c[:, 1].mean()),
                       "ty_le_loi_ranh_gioi_trong_du_doan_sai": float(c[:, 3].sum() / max(fp, 1)),
                       "loi_ranh_gioi_tren_100_du_doan": float(100 * c[:, 3].sum() / max(c[:, 1].sum(), 1)),
                       "R_cum_vang_thuoc_bo_dong_nghia": float(c[:, 6].sum() / max(c[:, 5].sum(), 1)),
                       "R_cum_vang_khong_thuoc_bo_dong_nghia": float((c[:, 0].sum() - c[:, 6].sum()) / max(c[:, 2].sum() - c[:, 5].sum(), 1)),
                       "so_cum_vang_thuoc_bo_dong_nghia": int(c[:, 5].sum())}
    # interaction contrasts
    tt = {}
    for m in kq[seed]["full"]:
        if isinstance(kq[seed]["full"][m], float):
            v = {k: kq[seed][k][m] for k in BIEN}
            tt[m] = (v["full"] - v["no_syn"]) - (v["no_mmoe"] - v["no_both"])
    rng = np.random.RandomState(42)
    C = {k: dem[k][0] for k in BIEN}
    ds = []
    for _ in range(2000):
        ix = rng.randint(0, len(ids0), len(ids0))
        ds.append((f1(C["full"][ix]) - f1(C["no_syn"][ix])) - (f1(C["no_mmoe"][ix]) - f1(C["no_both"][ix])))
    tt["F1_KTC95"] = [float(x) for x in np.percentile(ds, [2.5, 97.5])]
    kq[seed]["tuong_tac"] = tt
    # examples (seed 42): gold phrase found exactly by one variant, boundary variant by another
    if seed == 42:
        bb = {k: dem[k][1] for k in BIEN}
        for i in range(len(ids0)):
            gs = [normalize_phrase(x) for x in bb["full"]["gold_kws"][i]]
            pr = {k: {normalize_phrase(x) for x in bb[k]["pred_kws"][i]} for k in BIEN}
            for g in gs:
                dung = [k for k in BIEN if g in pr[k]]
                ranh = {k: sorted(x for x in pr[k] if chua(x, g) or chua(g, x)) for k in BIEN if g not in pr[k]}
                ranh = {k: v for k, v in ranh.items() if v}
                if dung and ranh and len(vi_du) < 40:
                    vi_du.append({"article_id": ids0[i], "cum_vang": g, "dung_o": dung, "loi_ranh_gioi_o": ranh,
                                  "du_doan": {k: bb[k]["pred_kws"][i] for k in BIEN}, "vang": bb["full"]["gold_kws"][i]})
TB = {}
for k in BIEN:
    for m in kq[42][k]:
        v = [kq[s][k][m] for s in SEEDS]
        TB.setdefault(k, {})[m] = [float(np.mean(v)), float(np.std(v, ddof=1))]
TB["tuong_tac"] = {m: [float(np.mean([kq[s]["tuong_tac"][m] for s in SEEDS])), [kq[s]["tuong_tac"][m] for s in SEEDS]]
                   for m in kq[42]["tuong_tac"] if m != "F1_KTC95"}
kq["TB"] = TB
kq["vi_du_seed42"] = vi_du
_os.makedirs("Results_Score/phan_bien", exist_ok=True)
json.dump(kq, open("Results_Score/phan_bien/LOI_TU_KHOA_2x2.json", "w"), ensure_ascii=False, indent=1)
for m in ("P", "R", "F1", "F1_co_trong_bai", "F1_vang_mat", "cum_moi_bai", "loi_ranh_gioi_tren_100_du_doan",
          "ty_le_loi_ranh_gioi_trong_du_doan_sai", "R_cum_vang_thuoc_bo_dong_nghia", "R_cum_vang_khong_thuoc_bo_dong_nghia"):
    print(f"{m:42s} " + " | ".join(f"{k} {TB[k][m][0]:.4f}±{TB[k][m][1]:.4f}" for k in BIEN)
          + f" | interaction {TB['tuong_tac'][m][0]:+.4f} {[round(x, 4) for x in TB['tuong_tac'][m][1]]}")
print("F1 interaction CI by seed:", {s: (round(kq[s]["tuong_tac"]["F1"], 4), [round(x, 4) for x in kq[s]["tuong_tac"]["F1_KTC95"]]) for s in SEEDS})
print("gold phrases in synonym resource (test):", kq[42]["full"]["so_cum_vang_thuoc_bo_dong_nghia"], "| examples:", len(vi_du))
