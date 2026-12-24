"""R1.6 - re-score TransMTL and the baselines after removing test articles similar to train (cosine >= threshold)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import ast, json, pickle, sys
import numpy as np, pandas as pd
from transmtl.evaluation import normalize_phrase, tao_rouge_scorer
R = "Results_Score/data_fkd/"; B = paths.BASELINES_DIR + "/ket_qua/"
cap = pd.read_csv("Results_Score/phan_bien/RO_RI_cap_gan_trung.csv")
# Cosine of every test article to train, recomputed because the list of pairs only keeps values >= 0.7
tt = pickle.load(open(R + "du_doan/SinhTK_CQK_GSG2_FTMT_test_fkd_giai_ma_tt.pkl", "rb"))
tk = pickle.load(open(R + "du_doan/SinhTK_CQK_GSG2_FTMT_test_fkd_bau_cum.pkl", "rb"))
ids = tt["article_id"]; gold = tk["gold_kws"]
sc = tao_rouge_scorer(["rougeL"])
RL = {"TransMTL v4": np.array([sc.score(r, p)["rougeL"].fmeasure for r, p in zip(tt["ref_sum"], tt["pred_sum"])])}
def dem(p, g):
    ps = {normalize_phrase(x) for x in p if str(x).strip()}; gs = {normalize_phrase(x) for x in g if str(x).strip()}
    return len(ps & gs), len(ps), len(gs)
KK = {"TransMTL v4": np.array([dem(p, g) for p, g in zip(tk["pred_kws"], gold)])}
mm = {x["id"]: float(x["rl"]) for x in pickle.load(open(B + "tom_tat_T5-small/du_doan.pkl", "rb"))}; RL["T5-small"] = np.array([mm[i] for i in ids])
for t in ("PhoBERT", "BiLSTM"):
    mm = {x["id"]: (x["pred"] if isinstance(x["pred"], list) else ast.literal_eval(x["pred"])) for x in pickle.load(open(B + f"tu_khoa_{t}/du_doan.pkl", "rb"))}
    KK[t] = np.array([dem(mm[i], g) for i, g in zip(ids, gold)])
def F(k, m): a, p, g = k[m].sum(0); P, Rr = a / p, a / g; return 2 * P * Rr / (P + Rr)
out = {}
for ng in (None, 0.9, 0.8, 0.7):
    bo = set() if ng is None else set(cap[(cap.tap == "test") & (cap.tap_kia == "train") & (cap.cos >= ng)].id)
    m = np.array([i not in bo for i in ids])
    r = {"so_bai": int(m.sum()), **{f"R-L {k}": float(v[m].mean()) for k, v in RL.items()}, **{f"F1 {k}": float(F(v, m)) for k, v in KK.items()}}
    r["Combined v4"] = (r["R-L TransMTL v4"] + r["F1 TransMTL v4"]) / 2; r["Combined T5+PhoBERT"] = (r["R-L T5-small"] + r["F1 PhoBERT"]) / 2
    out["toan_bo" if ng is None else f"bo_cos>={ng}"] = r
json.dump(out, open("Results_Score/phan_bien/RO_RI_cham_lai.json", "w"), ensure_ascii=False, indent=1)
print(pd.DataFrame(out).round(4).to_string())
