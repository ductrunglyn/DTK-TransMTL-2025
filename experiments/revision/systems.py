"""Load the summary and keyphrase predictions of every system on the test set by article_id (used by the BERTScore,
LLM-judge and human-evaluation scripts). In the system names, "đa nhiệm" = multi-task and "chỉ tóm tắt" = summary only.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import os, pickle, ast
R = paths.RUNS_DIR + "/du_doan/"
K = paths.BASELINES_DIR + "/ket_qua/"
def _tm(ten):
    p = R + f"{ten}_test_fkd_giai_ma_tt.pkl"
    if not os.path.exists(p): return None
    d = pickle.load(open(p, "rb")); return dict(zip(d["article_id"], d["pred_sum"])), dict(zip(d["article_id"], d["ref_sum"]))
def tom_tat(seed=42):
    s = "" if seed == 42 else f"_S{seed}"; he = {}
    for ten, nhan in [(f"SinhTK_CQK_GSG2_FTMT{s}", "TransMTL v4"), ("V4_ChiTomTat" + s, "TransMTL chỉ tóm tắt")]:
        x = _tm(ten)
        if x: he[nhan] = x[0]; ref = x[1]
    for t in ("T5-small", "TextRank", "LexRank"):  # TextRank and LexRank are deterministic: one output for all seeds
        p = K + f"tom_tat_{t}{s if t == 'T5-small' else ''}/du_doan.pkl"
        if os.path.exists(p): he[t] = {x["id"]: x["pred"] for x in pickle.load(open(p, "rb"))}
    for m, nhan in [("vit5-base_sum", "ViT5-base"), ("bartpho-syllable_sum", "BARTpho-syllable"), ("mt5-base_joint", "mT5-base đa nhiệm + CRF"), ("mt5-base_sum", "mT5-base chỉ tóm tắt")]:
        p = K + f"ptr_{m}_S{seed}/du_doan.pkl"
        if os.path.exists(p): he[nhan] = {x["id"]: x["pred_sum"] for x in pickle.load(open(p, "rb"))}
    p = K + "llm_Qwen3-8B_test/du_doan.pkl"
    if os.path.exists(p): he["Qwen3-8B zero-shot"] = {x["id"]: x["pred_sum"] for x in pickle.load(open(p, "rb"))}
    return he, ref
