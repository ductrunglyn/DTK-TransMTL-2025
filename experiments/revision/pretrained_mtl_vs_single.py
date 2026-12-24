"""R1.11 / R3.4 / R3.5 - paired bootstrap (2,000 resamples, seed 42) between TransMTL and the pretrained and LLM
baselines, and between multi-task and single-task mT5. The labels "đa nhiệm" (multi-task), "chỉ tóm tắt" (summary
only) and "chỉ từ khoá" (keyphrases only) are keys of the result files.
Output: Results_Score/phan_bien/SO_SANH_PTR_S42.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import ast, json, pickle, sys, numpy as np
from transmtl.evaluation import normalize_phrase, tao_rouge_scorer
R = "Results_Score/data_fkd/du_doan/"; K = paths.BASELINES_DIR + "/ket_qua/"
tt = pickle.load(open(R + "SinhTK_CQK_GSG2_FTMT_test_fkd_giai_ma_tt.pkl", "rb")); tk = pickle.load(open(R + "SinhTK_CQK_GSG2_FTMT_test_fkd_bau_cum.pkl", "rb"))
ids = tt["article_id"]; gold = dict(zip(ids, tk["gold_kws"])); sc = tao_rouge_scorer(["rougeL"])
def dem(p, g):
    ps = {normalize_phrase(x) for x in p if str(x).strip()}; gs = {normalize_phrase(x) for x in g if str(x).strip()}; return len(ps & gs), len(ps), len(gs)
RL = {"TransMTL v4": np.array([sc.score(r, p)["rougeL"].fmeasure for r, p in zip(tt["ref_sum"], tt["pred_sum"])])}
KK = {"TransMTL v4": np.array([dem(p, gold[i]) for i, p in zip(ids, tk["pred_kws"])])}
def nap(ten, nhan):
    d = {x["id"]: x for x in pickle.load(open(K + ten + "/du_doan.pkl", "rb"))}
    x0 = d[ids[0]]
    if "pred_sum" in x0: RL[nhan] = np.array([d[i]["rl"] for i in ids])
    if "pred_kws" in x0: KK[nhan] = np.array([dem(d[i]["pred_kws"], gold[i]) for i in ids])
for t, n in [("ptr_vit5-base_sum_S42", "ViT5-base"), ("ptr_bartpho-syllable_sum_S42", "BARTpho-syllable"), ("ptr_mt5-base_joint_S42", "mT5 đa nhiệm + CRF"),
             ("ptr_mt5-base_sum_S42", "mT5 chỉ tóm tắt"), ("ptr_mt5-base_key_S42", "mT5 chỉ từ khoá (CRF)"), ("llm_Qwen3-8B_test", "Qwen3-8B zero-shot")]: nap(t, n)
d = {x["id"]: (x["pred"] if isinstance(x["pred"], list) else ast.literal_eval(x["pred"])) for x in pickle.load(open(K + "tu_khoa_PhoBERT/du_doan.pkl", "rb"))}
KK["PhoBERT"] = np.array([dem(d[i], gold[i]) for i in ids])
d = {x["id"]: float(x["rl"]) for x in pickle.load(open(K + "tom_tat_T5-small/du_doan.pkl", "rb"))}; RL["T5-small"] = np.array([d[i] for i in ids])
def F(k, ix): a, p, g = k[ix].sum(0); P, Rr = a / max(p, 1), a / max(g, 1); return 2 * P * Rr / max(P + Rr, 1e-12)
rng = np.random.RandomState(42); mau = [rng.randint(0, len(ids), len(ids)) for _ in range(2000)]; full = np.arange(len(ids))
def ktc(f):
    bs = np.array([f(ix) for ix in mau]); return {"chenh": float(f(full)), "KTC95": np.percentile(bs, [2.5, 97.5]).round(4).tolist()}
cb = lambda a, b, ix: (RL[a][ix].mean() + F(KK[b], ix)) / 2
kq = {"diem": {n: {"R-L": float(v.mean())} for n, v in RL.items()}}
for n, v in KK.items(): kq["diem"].setdefault(n, {})["F1"] = float(F(v, full))
kq["v4_tru"] = {}
for n in RL:
    if n != "TransMTL v4": kq["v4_tru"][f"R-L v4 - {n}"] = ktc(lambda ix, n=n: RL["TransMTL v4"][ix].mean() - RL[n][ix].mean())
for n in KK:
    if n != "TransMTL v4": kq["v4_tru"][f"F1 v4 - {n}"] = ktc(lambda ix, n=n: F(KK["TransMTL v4"], ix) - F(KK[n], ix))
kq["v4_tru"]["Combined v4 - mT5 đa nhiệm + CRF"] = ktc(lambda ix: cb("TransMTL v4", "TransMTL v4", ix) - cb("mT5 đa nhiệm + CRF", "mT5 đa nhiệm + CRF", ix))
kq["v4_tru"]["Combined v4 - Qwen3-8B"] = ktc(lambda ix: cb("TransMTL v4", "TransMTL v4", ix) - cb("Qwen3-8B zero-shot", "Qwen3-8B zero-shot", ix))
for a in ("BARTpho-syllable", "ViT5-base", "mT5 chỉ tóm tắt"):
    for b in ("PhoBERT", "mT5 chỉ từ khoá (CRF)"):
        kq["v4_tru"][f"Combined v4 - pipeline {a} + {b}"] = {"pipeline": float(cb(a, b, full)), **ktc(lambda ix, a=a, b=b: cb("TransMTL v4", "TransMTL v4", ix) - cb(a, b, ix))}
kq["mt5_da_nhiem_tru_don_nhiem"] = {"R-L đa nhiệm - chỉ tóm tắt": ktc(lambda ix: RL["mT5 đa nhiệm + CRF"][ix].mean() - RL["mT5 chỉ tóm tắt"][ix].mean()),
                                    "F1 đa nhiệm - chỉ từ khoá": ktc(lambda ix: F(KK["mT5 đa nhiệm + CRF"], ix) - F(KK["mT5 chỉ từ khoá (CRF)"], ix))}
json.dump(kq, open("Results_Score/phan_bien/SO_SANH_PTR_S42.json", "w"), ensure_ascii=False, indent=1)
for k, v in kq["v4_tru"].items(): print(f"{k:55s} {v}")
for k, v in kq["mt5_da_nhiem_tru_don_nhiem"].items(): print(f"{k:55s} {v}")
