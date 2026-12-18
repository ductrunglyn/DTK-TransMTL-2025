"""Muc 5 (11/12/2026): cham lai DU DOAN DA LUU cua moi he tren 3 seed (41, 42, 43) va tinh
  - R-1/R-2/R-L (tach am tiet), P/R/F1 micro, F1 cum co trong bai / vang mat, so cum/bai: TB +- SD qua seed;
  - hieu so TransMTL(seed s) - he(seed s) cho R-L, F1, Combined: bootstrap ghep cap theo bai (2 000 lan, RandomState(42),
    giong pretrained_mtl_vs_single.py / compare_ablations.py) o TUNG seed -> TB +- SD cua hieu qua seed + so seed co y nghia (KTC khong chua 0).
He tat dinh (TextRank, LexRank, Qwen3-8B tham lam) dung mot dau ra cho ca 3 seed.
Khong chay mo hinh, chi doc *.pkl. Ra Results_Score/phan_bien/BANG_3SEED_MUC5.json"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import ast, json, os, pickle, sys, unicodedata
import numpy as np, pandas as pd
from transmtl.evaluation import normalize_phrase, tao_rouge_scorer, _cum_co_trong_bai, tach_tu_xet_co_mat
R = "Results_Score/data_fkd/du_doan/"; K = paths.BASELINES_DIR + "/ket_qua/"
SEEDS = [42, 41, 43]; sfx = lambda s: "" if s == 42 else f"_S{s}"
v0 = pickle.load(open(R + "SinhTK_CQK_GSG2_FTMT_test_fkd_bau_cum.pkl", "rb")); ids = v0["article_id"]; N = len(ids)
GOLD = dict(zip(ids, v0["gold_kws"]))
te = pd.read_csv(paths.SPLIT_DIR + "/test.csv").set_index("article_id")
SRC = {i: tach_tu_xet_co_mat(str(te.loc[i, "content"])) for i in ids}  # 17/12: bo dau cau (truoc: tach theo khoang trang)
GS = {i: {normalize_phrase(x) for x in GOLD[i] if str(x).strip()} for i in ids}
GS_CO = {i: {g for g in GS[i] if _cum_co_trong_bai(g, SRC[i])} for i in ids}
sc = tao_rouge_scorer()
lst = lambda x: x if isinstance(x, list) else ast.literal_eval(x) if str(x).strip().startswith("[") else []

def rouge(d):            # d: id -> tom tat -> mang (N, 3) R1 R2 RL
    ref = REF
    return np.array([[sc.score(ref[i], d.get(i, "") or "")[k].fmeasure for k in ("rouge1", "rouge2", "rougeL")] for i in ids])
def dem(d):              # d: id -> list cum -> mang (N, 7): khop, du_doan, vang | khop_co, dd_co, vang_co | khop_vang/dd_vang/vang_vang
    out = []
    for i in ids:
        ps = {normalize_phrase(x) for x in d.get(i, []) if str(x).strip()}; gs = GS[i]; gco = GS_CO[i]
        pco = {p for p in ps if _cum_co_trong_bai(p, SRC[i])}; pva = ps - pco; gva = gs - gco
        out.append([len(ps & gs), len(ps), len(gs), len(pco & gco), len(pco), len(gco), len(pva & gva), len(pva), len(gva)])
    return np.array(out)
def prf(a, p, g):
    P = a / max(p, 1); Rr = a / max(g, 1); return P, Rr, (2 * P * Rr / (P + Rr) if P + Rr else 0.0)

# ---------------- nap du doan ----------------
tt42 = pickle.load(open(R + "SinhTK_CQK_GSG2_FTMT_test_fkd_giai_ma_tt.pkl", "rb")); REF = dict(zip(tt42["article_id"], tt42["ref_sum"]))
def tm_tt(ten):
    p = R + ten + "_test_fkd_giai_ma_tt.pkl"
    if not os.path.exists(p): return None
    d = pickle.load(open(p, "rb")); return dict(zip(d["article_id"], d["pred_sum"]))
def tm_tk(ten):
    p = R + ten + "_test_fkd_bau_cum.pkl"
    if not os.path.exists(p): return None
    d = pickle.load(open(p, "rb")); return dict(zip(d["article_id"], d["pred_kws"]))
def bl(thu_muc, truong):
    p = K + thu_muc + "/du_doan.pkl"
    if not os.path.exists(p): return None
    x = pickle.load(open(p, "rb")); return {e["id"]: (lst(e[truong]) if truong in ("pred_kws", "pred") and "tu_khoa" in thu_muc or truong == "pred_kws" else e[truong]) for e in x}

TT = {}; TK = {}      # TT[he][seed] = dict, TK[he][seed] = dict
for s in SEEDS:
    TT.setdefault("TransMTL", {})[s] = tm_tt("SinhTK_CQK_GSG2_FTMT" + sfx(s)); TK.setdefault("TransMTL", {})[s] = tm_tk("SinhTK_CQK_GSG2_FTMT" + sfx(s))
    TT.setdefault("TransMTL-Sum", {})[s] = tm_tt("V4_ChiTomTat" + sfx(s)); TK.setdefault("TransMTL-Key", {})[s] = tm_tk("V4_ChiTuKhoa" + sfx(s))
    TT.setdefault("TextRank", {})[s] = bl("tom_tat_TextRank", "pred"); TT.setdefault("LexRank", {})[s] = bl("tom_tat_LexRank", "pred")
    TT.setdefault("T5-small", {})[s] = bl("tom_tat_T5-small" + sfx(s), "pred")
    for m, n in [("vit5-base_sum", "ViT5-base"), ("bartpho-syllable_sum", "BARTpho-syllable"), ("mt5-base_sum", "mT5-base"), ("mt5-base_joint", "mT5-base + CRF (đa nhiệm)")]:
        TT.setdefault(n, {})[s] = bl(f"ptr_{m}_S{s}", "pred_sum")
    TT.setdefault("Qwen3-8B", {})[s] = bl("llm_Qwen3-8B_test", "pred_sum")
    TK.setdefault("TextRank", {})[s] = bl("tu_khoa_TextRank", "pred")
    TK.setdefault("BiLSTM", {})[s] = bl("tu_khoa_BiLSTM" + sfx(s), "pred"); TK.setdefault("PhoBERT", {})[s] = bl("tu_khoa_PhoBERT" + sfx(s), "pred")
    TK.setdefault("mT5-base encoder + CRF", {})[s] = bl(f"ptr_mt5-base_key_S{s}", "pred_kws")
    TK.setdefault("mT5-base + CRF (đa nhiệm)", {})[s] = bl(f"ptr_mt5-base_joint_S{s}", "pred_kws")
    TK.setdefault("Qwen3-8B", {})[s] = bl("llm_Qwen3-8B_test", "pred_kws")

# ---------------- cham ----------------
RG = {}; CT = {}; cache = {}
def rg(he, s):
    d = TT[he][s]
    if d is None: return None
    k = id(d) if he in ("TextRank", "LexRank", "Qwen3-8B") else (he, s)
    if k not in cache: cache[k] = rouge(d)
    return cache[k]
def ct(he, s):
    d = TK[he][s]
    if d is None: return None
    k = ("k", id(d)) if he in ("TextRank", "Qwen3-8B") else ("k", he, s)
    if k not in cache: cache[k] = dem(d)
    return cache[k]
rng = np.random.RandomState(42); MAU = [rng.randint(0, N, N) for _ in range(2000)]; FULL = np.arange(N)
def F1(c, ix): return prf(*c[ix, :3].sum(0))[2]
def boot(f):
    bs = np.array([f(ix) for ix in MAU]); lo, hi = np.percentile(bs, [2.5, 97.5]); return float(f(FULL)), float(lo), float(hi)

kq = {"tom_tat": {}, "tu_khoa": {}, "hai_tac_vu": {}, "_ghi_chu": "TB +- SD mau qua seed; hieu = TransMTL - he, cung seed; y_nghia = so seed co KTC95 khong chua 0"}
def gop(vals):
    v = [x for x in vals if x is not None]
    return {"tung_seed": v, "TB": float(np.mean(v)) if v else None, "SD": float(np.std(v, ddof=1)) if len(v) > 1 else None, "n": len(v)}
def gop_hieu(lst3):
    v = [x for x in lst3 if x is not None]
    if not v: return None
    d = [x[0] for x in v]
    return {"tung_seed": [list(map(lambda z: round(z, 5), x)) for x in v], "TB": float(np.mean(d)), "SD": float(np.std(d, ddof=1)) if len(d) > 1 else None,
            "so_seed_y_nghia": int(sum((x[1] > 0) or (x[2] < 0) for x in v)), "n": len(v)}

for he in TT:
    M = {s: rg(he, s) for s in SEEDS}; M = {s: m for s, m in M.items() if m is not None}
    if not M: continue
    r = {"R-1": gop([m[:, 0].mean() for m in M.values()]), "R-2": gop([m[:, 1].mean() for m in M.values()]), "R-L": gop([m[:, 2].mean() for m in M.values()]), "seed": list(M)}
    if he != "TransMTL":
        r["hieu_R-L"] = gop_hieu([boot(lambda ix, s=s: rg("TransMTL", s)[ix, 2].mean() - M[s][ix, 2].mean()) for s in M])
    kq["tom_tat"][he] = r; print("[tom tat]", he, round(r["R-L"]["TB"], 4), flush=True)
for he in TK:
    C = {s: ct(he, s) for s in SEEDS}; C = {s: c for s, c in C.items() if c is not None}
    if not C: continue
    def m(f): return gop([f(c) for c in C.values()])
    r = {"P": m(lambda c: prf(*c[:, :3].sum(0))[0]), "R": m(lambda c: prf(*c[:, :3].sum(0))[1]), "F1": m(lambda c: prf(*c[:, :3].sum(0))[2]),
         "F1_co": m(lambda c: prf(*c[:, 3:6].sum(0))[2]), "F1_vang": m(lambda c: prf(*c[:, 6:9].sum(0))[2]), "cum_moi_bai": m(lambda c: c[:, 1].mean()), "seed": list(C)}
    if he != "TransMTL":
        r["hieu_F1"] = gop_hieu([boot(lambda ix, s=s: F1(ct("TransMTL", s), ix) - F1(C[s], ix)) for s in C])
    kq["tu_khoa"][he] = r; print("[tu khoa]", he, round(r["F1"]["TB"], 4), flush=True)
# he hai tac vu / pipeline: Combined = (R-L tom tat + F1 tu khoa)/2
CAP = [("TransMTL", "TransMTL", "TransMTL")] + [(f"{a} + {b}", a, b) for a in ("TextRank", "LexRank", "T5-small") for b in ("TextRank", "BiLSTM", "PhoBERT")] + \
      [(f"{a} + PhoBERT", a, "PhoBERT") for a in ("ViT5-base", "mT5-base", "BARTpho-syllable")] + \
      [("mT5-base + CRF (đa nhiệm)", "mT5-base + CRF (đa nhiệm)", "mT5-base + CRF (đa nhiệm)"), ("Qwen3-8B", "Qwen3-8B", "Qwen3-8B")]
def cb(a, b, s, ix): return (rg(a, s)[ix, 2].mean() + F1(ct(b, s), ix)) / 2
for ten, a, b in CAP:
    ss = [s for s in SEEDS if TT[a][s] is not None and TK[b][s] is not None]
    r = {"R-L": gop([rg(a, s)[:, 2].mean() for s in ss]), "F1": gop([F1(ct(b, s), FULL) for s in ss]), "Combined": gop([cb(a, b, s, FULL) for s in ss]), "seed": ss}
    if ten != "TransMTL":
        r["hieu_Combined"] = gop_hieu([boot(lambda ix, s=s: cb("TransMTL", "TransMTL", s, ix) - cb(a, b, s, ix)) for s in ss])
    kq["hai_tac_vu"][ten] = r; print("[hai tac vu]", ten, round(r["Combined"]["TB"], 4), flush=True)
json.dump(kq, open("Results_Score/phan_bien/BANG_3SEED_MUC5.json", "w"), ensure_ascii=False, indent=1)
print("da ghi Results_Score/phan_bien/BANG_3SEED_MUC5.json")
