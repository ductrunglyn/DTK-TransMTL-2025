"""Three-seed summary (42, 41, 43) of TransMTL, its single-task variants and the trained baselines, from the existing
result files. Systems with fewer seeds are reported with the seeds available. Mean +- sample SD (ddof = 1).
In the system names: "chỉ tóm tắt" = summary only, "chỉ từ khoá" = keyphrases only, "đa nhiệm" = multi-task.
Output: Results_Score/phan_bien/BA_SEED.json and a Markdown table.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import json, os, numpy as np
R = "Results_Score/data_fkd/"; K = paths.BASELINES_DIR + "/ket_qua/"
SEED = [42, 41, 43]

def tm(ten, s):  # TransMTL: (R-L, F1) with the decoding chosen on validation and phrase voting
    n = ten + ("" if s == 42 else f"_S{s}")
    try:
        rl = json.load(open(R + n + "_test_fkd_giai_ma_tt_results.json"))["tom_tat"]["ROUGE-L"]
        f1 = json.load(open(R + n + "_test_fkd_bau_cum_results.json"))["tu_khoa"]["micro"]["F1-score"]
        return rl, f1
    except FileNotFoundError:
        return None

def bl(thu_muc, s, cu=False):  # single-task baseline; cu=True: the seed-42 folder has no suffix
    n = thu_muc + ("" if (cu and s == 42) else f"_S{s}")
    p = K + n + "/test_results.json"
    if not os.path.exists(p): return None
    d = json.load(open(p))
    rl = d.get("ROUGE-L", (d.get("tom_tat") or {}).get("ROUGE-L"))
    f1 = d.get("F1-score", (d.get("tu_khoa") or {}).get("F1-score"))
    return rl, f1

HE = [("TransMTL v4", lambda s: tm("SinhTK_CQK_GSG2_FTMT", s)),
      ("TransMTL chỉ tóm tắt", lambda s: (lambda x: x and (x[0], None))(tm("V4_ChiTomTat", s))),
      ("TransMTL chỉ từ khoá", lambda s: (lambda x: x and (None, x[1]))(tm("V4_ChiTuKhoa", s))),
      ("T5-small (tóm tắt)", lambda s: bl("tom_tat_T5-small", s, True)),
      ("BiLSTM (từ khoá)", lambda s: bl("tu_khoa_BiLSTM", s, True)),
      ("PhoBERT (từ khoá)", lambda s: bl("tu_khoa_PhoBERT", s, True)),
      ("ViT5-base (tóm tắt)", lambda s: bl("ptr_vit5-base_sum", s)),
      ("BARTpho-syllable (tóm tắt)", lambda s: bl("ptr_bartpho-syllable_sum", s)),
      ("mT5-base chỉ tóm tắt", lambda s: bl("ptr_mt5-base_sum", s)),
      ("mT5-base chỉ từ khoá", lambda s: bl("ptr_mt5-base_key", s)),
      ("mT5-base đa nhiệm + CRF", lambda s: bl("ptr_mt5-base_joint", s))]

def tk(v):
    v = [x for x in v if x is not None]
    if not v: return None
    return {"tung_seed": v, "TB": float(np.mean(v)), "SD": float(np.std(v, ddof=1)) if len(v) > 1 else None}

kq = {}
for ten, f in HE:
    x = {s: f(s) for s in SEED}; co = [s for s in SEED if x[s]]
    rl = tk([x[s][0] for s in co]); f1 = tk([x[s][1] for s in co])
    cb = tk([(x[s][0] + x[s][1]) / 2 for s in co]) if rl and f1 else None
    kq[ten] = {"seed_da_co": co, "R-L": rl, "F1": f1, "Combined": cb}
# Nine pipelines = {T5-small, TextRank, LexRank} summaries x {TextRank, BiLSTM, PhoBERT} keyphrases, paired by
# seed (TextRank and LexRank are not trained: one result for all seeds)
TT = {"T5-small": lambda s: bl("tom_tat_T5-small", s, True), "TextRank": lambda s: bl("tom_tat_TextRank", 42, True),
      "LexRank": lambda s: bl("tom_tat_LexRank", 42, True)}
TK = {"TextRank": lambda s: bl("tu_khoa_TextRank", 42, True), "BiLSTM": lambda s: bl("tu_khoa_BiLSTM", s, True),
      "PhoBERT": lambda s: bl("tu_khoa_PhoBERT", s, True)}
for a_, ft in TT.items():
    for b_, fk in TK.items():
        co = [s for s in SEED if ft(s) and fk(s)]
        rl = tk([ft(s)[0] for s in co]); f1 = tk([fk(s)[1] for s in co])
        kq[f"Pipeline {a_} + {b_}"] = {"seed_da_co": co, "R-L": rl, "F1": f1, "Combined": tk([(ft(s)[0] + fk(s)[1]) / 2 for s in co])}
os.makedirs("Results_Score/phan_bien", exist_ok=True)
json.dump(kq, open("Results_Score/phan_bien/BA_SEED.json", "w"), ensure_ascii=False, indent=1)
fm = lambda m: "–" if not m else (f"{m['TB']:.4f} ± {m['SD']:.4f}" if m["SD"] is not None else f"{m['TB']:.4f}")
print("| System | Seeds | R-L | F1 | Combined |\n|---|---|---|---|---|")
for ten, v in kq.items():
    print(f"| {ten} | {', '.join(map(str, v['seed_da_co'])) or '–'} | {fm(v['R-L'])} | {fm(v['F1'])} | {fm(v['Combined'])} |")
