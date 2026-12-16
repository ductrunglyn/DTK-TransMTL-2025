"""R3.11 - keyphrase branch of TransMTL: BIOES/CRF extraction vs generation, on the saved test predictions.

For each seed of the main model (42, 41, 43) the same checkpoint provides three keyphrase outputs:
  * crf        Viterbi decoding of the auxiliary BIOES/CRF head (extraction, the formulation of the original manuscript)
  * sinh_beam  first hypothesis of the keyphrase decoder (generation, beam 4)
  * final      keyphrase voting over beam hypotheses (generation, the reported output)
No model is run: the script reads du_doan/<run>_test_fkd.pkl and du_doan/<run>_test_fkd_bau_cum.pkl.
Paired bootstrap over articles (2 000 resamples, seed 42) for final - crf and sinh_beam - crf.
Output: Results_Score/phan_bien/NHANH_TU_KHOA_CRF_VS_SINH.json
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


def dem(p, g):
    ps = {normalize_phrase(x) for x in p if str(x).strip()}
    gs = {normalize_phrase(x) for x in g if str(x).strip()}
    return len(ps & gs), len(ps), len(gs)


def f1(c):
    m, p, g = c.sum(0)
    P, Rr = m / max(p, 1), m / max(g, 1)
    return 2 * P * Rr / max(P + Rr, 1e-12)


def tom(pred, gold, src):
    k = evaluate_keyphrase_full(pred, gold, src)
    return {"P": k["micro"]["Precision"], "R": k["micro"]["Recall"], "F1": k["micro"]["F1-score"],
            "F1_co_trong_bai": k["present"]["F1-score"], "F1_vang_mat": k["absent"]["F1-score"],
            "R_vang_mat": k["absent"]["Recall"], "cum_moi_bai": float(np.mean([len(x) for x in pred]))}


kq = {}
for seed, run in ((42, "SinhTK_CQK_GSG2_FTMT"), (41, "SinhTK_CQK_GSG2_FTMT_S41"), (43, "SinhTK_CQK_GSG2_FTMT_S43")):
    a = pickle.load(open(R + f"{run}_test_fkd.pkl", "rb"))["records"]
    b = pickle.load(open(R + f"{run}_test_fkd_bau_cum.pkl", "rb"))
    ids = [r["article_id"] for r in a]
    assert ids == list(b["article_id"])
    gold = [r["gold_kws"] for r in a]
    src = [normalize_text(te.loc[i, "content"]) for i in ids]
    out = {"crf": [r["pred_kws_crf"] for r in a], "sinh_beam": [r["pred_kws_sinh_beam"] for r in a],
           "final": list(b["pred_kws"])}
    kq[seed] = {k: tom(v, gold, src) for k, v in out.items()}
    c = {k: np.array([dem(p, g) for p, g in zip(v, gold)]) for k, v in out.items()}
    rng = np.random.RandomState(42)
    mau = [rng.randint(0, len(ids), len(ids)) for _ in range(2000)]
    for k in ("final", "sinh_beam"):
        d0 = f1(c[k]) - f1(c["crf"])
        ds = np.array([f1(c[k][ix]) - f1(c["crf"][ix]) for ix in mau])
        kq[seed][f"{k}_tru_crf"] = {"chenh": float(d0), "KTC95": [float(x) for x in np.percentile(ds, [2.5, 97.5])]}
    print(f"seed {seed}: CRF F1 {kq[seed]['crf']['F1']:.4f} (absent {kq[seed]['crf']['F1_vang_mat']:.4f}) | "
          f"generation first {kq[seed]['sinh_beam']['F1']:.4f} | final {kq[seed]['final']['F1']:.4f} | "
          f"final-CRF {kq[seed]['final_tru_crf']['chenh']:+.4f} {kq[seed]['final_tru_crf']['KTC95']}")
for k in ("crf", "sinh_beam", "final"):
    for m in ("P", "R", "F1", "F1_co_trong_bai", "F1_vang_mat"):
        v = [kq[s][k][m] for s in (42, 41, 43)]
        kq.setdefault("TB", {}).setdefault(k, {})[m] = [float(np.mean(v)), float(np.std(v, ddof=1))]
_os.makedirs("Results_Score/phan_bien", exist_ok=True)
json.dump(kq, open("Results_Score/phan_bien/NHANH_TU_KHOA_CRF_VS_SINH.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(kq["TB"], indent=1))
