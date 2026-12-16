"""Tổng hợp 3 SEED (42, 41, 43) cho: TransMTL v4, TransMTL chỉ tóm tắt / chỉ từ khoá, baseline có huấn luyện (09–10/12/2026).
Hệ nào chưa đủ 3 seed thì ghi số seed đã có. TB ± độ lệch chuẩn mẫu (ddof = 1) giữa các seed.
Ra Results_Score/phan_bien/BA_SEED.json + in bảng markdown. Chạy lại được bất cứ lúc nào (đọc file kết quả hiện có)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import json, os, numpy as np
R = "Results_Score/data_fkd/"; K = paths.BASELINES_DIR + "/ket_qua/"
SEED = [42, 41, 43]

def tm(ten, s):        # TransMTL: (R-L, F1) theo đúng quy trình chấm (giải mã chọn trên val + bỏ phiếu cụm)
    n = ten + ("" if s == 42 else f"_S{s}")
    try:
        rl = json.load(open(R + n + "_test_fkd_giai_ma_tt_results.json"))["tom_tat"]["ROUGE-L"]
        f1 = json.load(open(R + n + "_test_fkd_bau_cum_results.json"))["tu_khoa"]["micro"]["F1-score"]
        return rl, f1
    except FileNotFoundError:
        return None

def bl(thu_muc, s, cu=False):   # baseline single_task: cu=True -> seed 42 không có hậu tố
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
# 9 pipeline = {T5-small, TextRank, LexRank} tóm tắt × {TextRank, BiLSTM, PhoBERT} từ khoá, ghép CÙNG seed
# (TextRank/LexRank không huấn luyện -> dùng một kết quả cho mọi seed)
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
print("| Hệ | Seed đã có | R-L | F1 | Combined |\n|---|---|---|---|---|")
for ten, v in kq.items():
    print(f"| {ten} | {', '.join(map(str, v['seed_da_co'])) or '–'} | {fm(v['R-L'])} | {fm(v['F1'])} | {fm(v['Combined'])} |")
