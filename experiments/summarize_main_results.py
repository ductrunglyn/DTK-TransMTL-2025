import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))  # repo root
# summarize_main_results.py — tong hop KET QUA cho bai bao: mo hinh chinh SinhTK_CQK + bo phieu cum (22/11/2026).
#   Doc du doan da luu (khong chay mo hinh): tom tat = SinhTK_CQK_test_fkd_giai_ma_tt.pkl (beam4, chan 3-gram,
#   min 24 BPE, chon tren val), tu khoa = SinhTK_CQK_test_fkd_bau_cum.pkl (beam 8 + bo phieu, chon tren val).
#   Ra: Results_Score/data_fkd/KET_QUA_BAI_BAO.json (so lieu + bootstrap ghep cap 2 000 lan voi 9 pipeline
#   va tung tac vu).
from transmtl import paths
import ast
import json
import pickle

import numpy as np

from transmtl.evaluation import evaluate_keyphrase_full, normalize_phrase, novel_ngram_ratio, tao_rouge_scorer
import pandas as pd
from transmtl.preprocessing import normalize_text

import argparse
_ap = argparse.ArgumentParser()   # THEM 25/11: chon mo hinh (mac dinh = mo hinh chinh v4)
_ap.add_argument("--name", "--ten", dest="ten", metavar="NAME", default="SinhTK_CQK_GSG2_FTMT")
_ap.add_argument("--out", "--ra", dest="ra", metavar="OUT", default="KET_QUA_BAI_BAO_v4.json")
_a = _ap.parse_args()
R = "Results_Score/data_fkd/"
B = paths.BASELINES_DIR + "/ket_qua/"
tt = pickle.load(open(R + f"du_doan/{_a.ten}_test_fkd_giai_ma_tt.pkl", "rb"))
tk = pickle.load(open(R + f"du_doan/{_a.ten}_test_fkd_bau_cum.pkl", "rb"))
ids = tt["article_id"]; assert tk["article_id"] == ids
te = pd.read_csv(paths.SPLIT_DIR + "/test.csv").set_index("article_id")
src = [normalize_text(te.loc[i, "content"]) for i in ids]
sc = tao_rouge_scorer(["rouge1", "rouge2", "rougeL"])
rr = [sc.score(r, p) for r, p in zip(tt["ref_sum"], tt["pred_sum"])]
rl = np.array([x["rougeL"].fmeasure for x in rr])
gold = tk["gold_kws"]; pred = tk["pred_kws"]
k = evaluate_keyphrase_full(pred, gold, src)
tom_tat = {"ROUGE-1": float(np.mean([x["rouge1"].fmeasure for x in rr])),
           "ROUGE-2": float(np.mean([x["rouge2"].fmeasure for x in rr])), "ROUGE-L": float(rl.mean()),
           **{f"novel-{n}gram": float(np.mean([novel_ngram_ratio(p, s, n) for p, s in zip(tt["pred_sum"], src)])) for n in (1, 2, 3)},
           "do_dai_am_tiet": float(np.mean([len(p.split()) for p in tt["pred_sum"]])),
           "do_dai_vang_am_tiet": float(np.mean([len(r.split()) for r in tt["ref_sum"]]))}
f1 = k["micro"]["F1-score"]
chinh = {"tom_tat": tom_tat, "tu_khoa": k, "cum_moi_bai": float(np.mean([len(p) for p in pred])),
         "cum_vang_moi_bai": float(np.mean([len(g) for g in gold])), "Combined": (tom_tat["ROUGE-L"] + f1) / 2}


def dem(p, g):
    ps = {normalize_phrase(x) for x in p if str(x).strip()}; gs = {normalize_phrase(x) for x in g if str(x).strip()}
    return len(ps & gs), len(ps), len(gs)


def F(kk, ix):
    m, p_, g = kk[ix].sum(0); P = m / max(p_, 1); Rr = m / max(g, 1)
    return 2 * P * Rr / max(P + Rr, 1e-12)


k_ta = np.array([dem(p, g) for p, g in zip(pred, gold)])
RL = {"TransMTL": rl}; KK = {"TransMTL": k_ta}
for t in ("T5-small", "TextRank", "LexRank"):
    mm = {x["id"]: float(x["rl"]) for x in pickle.load(open(B + f"tom_tat_{t}/du_doan.pkl", "rb"))}
    RL[t] = np.array([mm[i] for i in ids])
for t in ("PhoBERT", "BiLSTM", "TextRank"):
    mm = {x["id"]: (x["pred"] if isinstance(x["pred"], list) else ast.literal_eval(x["pred"]))
          for x in pickle.load(open(B + f"tu_khoa_{t}/du_doan.pkl", "rb"))}
    KK[t] = np.array([dem(mm[i], g) for i, g in zip(ids, gold)])
rng = np.random.RandomState(42)
mau = [rng.randint(0, len(ids), len(ids)) for _ in range(2000)]
full = np.arange(len(ids))


def ktc(f):
    d0 = f(full); dd = np.array([f(ix) for ix in mau]); lo, hi = np.percentile(dd, [2.5, 97.5])
    return {"chenh": float(d0), "KTC95": [float(lo), float(hi)], "p_mot_phia": float(min(np.mean(dd <= 0), np.mean(dd >= 0)))}


cb = lambda a, b, ix: (RL[a][ix].mean() + F(KK[b], ix)) / 2
pipeline = {}
for a in ("TextRank", "LexRank", "T5-small"):
    for b in ("TextRank", "BiLSTM", "PhoBERT"):
        pipeline[f"{a}+{b}"] = {"ROUGE-L": float(RL[a].mean()), "F1": float(F(KK[b], full)), "Combined": float(cb(a, b, full)),
                                "TransMTL_tru_pipeline": ktc(lambda ix, a=a, b=b: cb("TransMTL", "TransMTL", ix) - cb(a, b, ix))}
tung_tac_vu = {f"R-L TransMTL - {a}": ktc(lambda ix, a=a: RL["TransMTL"][ix].mean() - RL[a][ix].mean())
               for a in ("TextRank", "LexRank", "T5-small")}
tung_tac_vu.update({f"F1 TransMTL - {b}": ktc(lambda ix, b=b: F(KK["TransMTL"], ix) - F(KK[b], ix))
                    for b in ("TextRank", "BiLSTM", "PhoBERT")})
kq = {"mo_hinh_chinh": f"{_a.ten} + bo phieu cum", "chinh": chinh, "pipeline": pipeline,
      "tung_tac_vu": tung_tac_vu}
json.dump(kq, open(R + _a.ra, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps({"tom_tat": tom_tat, "P": k["micro"]["Precision"], "R": k["micro"]["Recall"], "F1": f1,
                  "macro": k.get("macro_F1"), "present": k["present"], "absent": k["absent"],
                  "cum": chinh["cum_moi_bai"], "Combined": chinh["Combined"]}, ensure_ascii=False, indent=1))
for n, v in pipeline.items():
    print(f"{n:20s} RL {v['ROUGE-L']:.4f} F1 {v['F1']:.4f} C {v['Combined']:.4f} | TransMTL- {v['TransMTL_tru_pipeline']['chenh']:+.4f} {np.round(v['TransMTL_tru_pipeline']['KTC95'],4)}")
for n, v in tung_tac_vu.items():
    print(f"{n:24s} {v['chenh']:+.4f} {np.round(v['KTC95'],4)}")
