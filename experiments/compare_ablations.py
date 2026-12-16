import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))  # repo root
# compare_ablations.py — BANG 11 (cat bo) cho mo hinh chot SinhTK_CQK + bo phieu cum (23/11/2026).
#   Doc du doan da luu (khong chay mo hinh) cua mo hinh chinh va cac ban cat bo:
#     tom tat  = <ten>_test_fkd_giai_ma_tt.pkl  (giai ma tom tat chon tren val, cung quy trinh)
#     tu khoa  = <ten>_test_fkd_bau_cum.pkl     (beam + bo phieu cum chon tren val, cung quy trinh)
#   Bootstrap GHEP CAP theo bai test (2 000 lan, seed 42, cung bo mau voi summarize_main_results.py):
#     hieu = ban cat bo - mo hinh chinh (am = thanh phan bi bo CO dong gop).
#   Ra: Results_Score/data_fkd/CAT_BO_BANG11.json + in bang Markdown. Ban nao chua xong thi bo qua.
from transmtl import paths
import json
import os
import pickle

import numpy as np
import pandas as pd

from transmtl.evaluation import evaluate_keyphrase_full, normalize_phrase, tao_rouge_scorer
from transmtl.preprocessing import normalize_text

import argparse
ap = argparse.ArgumentParser()   # THEM 24/11: dung chung cho so sanh nang cap (mac dinh = Bang 11 cu)
ap.add_argument("--main", "--chinh", dest="chinh", metavar="MAIN", default="SinhTK_CQK")
ap.add_argument("--variants", "--ban", dest="ban", metavar="VARIANTS", default="SinhTK_CQK_NoMMoE:w/o MMoE,SinhTK_CQK_NoSyn:w/o Synonym,SinhTK_CQK_NoMMoE_NoSyn:w/o MMoE + Synonym")
ap.add_argument("--out", "--ra", dest="ra", metavar="OUT", default="CAT_BO_BANG11.json")
_a = ap.parse_args()
R = "Results_Score/data_fkd/"
CHINH = _a.chinh
BAN = [tuple(x.split(":", 1)) for x in _a.ban.split(",") if x]
sc = tao_rouge_scorer(["rouge1", "rouge2", "rougeL"])
te = pd.read_csv(paths.SPLIT_DIR + "/test.csv").set_index("article_id")


def dem(p, g):
    ps = {normalize_phrase(x) for x in p if str(x).strip()}; gs = {normalize_phrase(x) for x in g if str(x).strip()}
    return len(ps & gs), len(ps), len(gs)


def F(kk, ix):
    m, p_, g = kk[ix].sum(0); P = m / max(p_, 1); Rr = m / max(g, 1)
    return 2 * P * Rr / max(P + Rr, 1e-12)


def nap(ten, ids=None):
    p_tt = R + f"du_doan/{ten}_test_fkd_giai_ma_tt.pkl"; p_tk = R + f"du_doan/{ten}_test_fkd_bau_cum.pkl"
    if not (os.path.exists(p_tt) and os.path.exists(p_tk)):
        return None
    tt = pickle.load(open(p_tt, "rb")); tk = pickle.load(open(p_tk, "rb"))
    assert tt["article_id"] == tk["article_id"]
    if ids is not None:
        assert tt["article_id"] == ids, f"{ten}: thu tu bai test khac mo hinh chinh"
    rr = [sc.score(r, p) for r, p in zip(tt["ref_sum"], tt["pred_sum"])]
    src = [normalize_text(te.loc[i, "content"]) for i in tt["article_id"]]
    k = evaluate_keyphrase_full(tk["pred_kws"], tk["gold_kws"], src)
    rl = np.array([x["rougeL"].fmeasure for x in rr])
    kk = np.array([dem(p, g) for p, g in zip(tk["pred_kws"], tk["gold_kws"])])
    so = {"ROUGE-1": float(np.mean([x["rouge1"].fmeasure for x in rr])),
          "ROUGE-2": float(np.mean([x["rouge2"].fmeasure for x in rr])), "ROUGE-L": float(rl.mean()),
          "P": k["micro"]["Precision"], "R": k["micro"]["Recall"], "F1": k["micro"]["F1-score"],
          "F1_co_trong_bai": k["present"]["F1-score"], "F1_vang_mat": k["absent"]["F1-score"],
          "cum_moi_bai": float(np.mean([len(p) for p in tk["pred_kws"]]))}
    so["Combined"] = (so["ROUGE-L"] + so["F1"]) / 2
    so["giai_ma_tom_tat"] = tt.get("giai_ma"); so["bo_phieu"] = {k_: tk["chon"][k_] for k_ in ("K", "cach", "T", "tau")}
    p_hl = R + f"{ten}_test_fkd_results.json"
    if os.path.exists(p_hl):
        d = json.load(open(p_hl, encoding="utf-8"))
        so.update({k_: d.get(k_) for k_ in ("training_time_s", "epoch_tot_nhat", "val_score_tot_nhat", "so_epoch_da_chay")})
    return tt["article_id"], rl, kk, so


ids, rl0, kk0, so0 = nap(CHINH)
rng = np.random.RandomState(42)
mau = [rng.randint(0, len(ids), len(ids)) for _ in range(2000)]
full = np.arange(len(ids))


def ktc(f):
    d0 = f(full); dd = np.array([f(ix) for ix in mau]); lo, hi = np.percentile(dd, [2.5, 97.5])
    return {"chenh": float(d0), "KTC95": [float(lo), float(hi)], "p_mot_phia": float(min(np.mean(dd <= 0), np.mean(dd >= 0)))}


kq = {"mo_hinh_chinh": {"ten": CHINH, **so0}, "cat_bo": {}}
dong = [f"| TransMTL (đầy đủ) | {so0['ROUGE-L']:.4f} | {so0['F1']:.4f} | {so0['Combined']:.4f} | – | – | – | {so0.get('epoch_tot_nhat')} |"]
for ten, nhan in BAN:
    r = nap(ten, ids)
    if r is None:
        print(f"[chua xong] {ten}"); continue
    _, rl, kk, so = r
    h = {"Combined": ktc(lambda ix: (rl[ix].mean() + F(kk, ix)) / 2 - (rl0[ix].mean() + F(kk0, ix)) / 2),
         "ROUGE-L": ktc(lambda ix: rl[ix].mean() - rl0[ix].mean()),
         "F1": ktc(lambda ix: F(kk, ix) - F(kk0, ix))}
    kq["cat_bo"][ten] = {"nhan": nhan, **so, "hieu_so_voi_chinh": h}
    f = lambda x: f"{x['chenh']:+.4f} [{x['KTC95'][0]:+.3f}; {x['KTC95'][1]:+.3f}]"
    dong.append(f"| {nhan} | {so['ROUGE-L']:.4f} | {so['F1']:.4f} | {so['Combined']:.4f} | {f(h['ROUGE-L'])} | "
                f"{f(h['F1'])} | {f(h['Combined'])} | {so.get('epoch_tot_nhat')} |")
json.dump(kq, open(R + _a.ra, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("| Cấu hình | R-L | F1 | Combined | ΔR-L [KTC 95 %] | ΔF1 [KTC 95 %] | ΔCombined [KTC 95 %] | Epoch tốt nhất |")
print("|---|---|---|---|---|---|---|---|")
print("\n".join(dong))
