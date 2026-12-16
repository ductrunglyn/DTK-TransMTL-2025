# keyword_voting.py — giai ma TU KHOA bang BO PHIEU CUM tren cac gia thuyet beam (21/11/2026).
#   Van la sinh/trich xuat tu khoa tu chinh mo hinh (khong kNN, khong du bao the).
#   Ly do: sinh_beam chi lay gia thuyet tot nhat (~3,7 cum/bai, vang 4,2; P > R), con sinh_beam_hop
#   lay hop moi gia thuyet (~6 cum/bai, P tut). Bo phieu = muc giua: diem cua cum c =
#       sum_h w_h * [c thuoc gia thuyet h]   (w_h: deu | softmax(diem chuan hoa / T) | softmax(tong log-prob / T))
#   giu cum co diem >= tau (tuy chon: luon giu cum cua gia thuyet dau).
#   Chon (K, cach trong so, T, tau, giu_dau) theo Key-F1 micro tren TOAN BO val; TEST chay mot lan.
#   Gia thuyet beam duoc luu (du_doan/<ten>_beamtk_K<K>_<val|test>.pkl) de khong phai giai ma lai.
#   Tom tat: giu ban da chon tren val (…_giai_ma_tt neu co, khong thi ban cham_sinh) -> Combined + bootstrap.
from . import paths
import argparse
import ast
import json
import os
import pickle
import time
import unicodedata

import numpy as np
import torch

from . import scoring as cham_sinh
from . import config as cfg
from . import keyword_targets as ST
from .evaluation import evaluate_keyphrase_full, normalize_phrase, tao_rouge_scorer

ap = argparse.ArgumentParser()
ap.add_argument("--name", "--ten", dest="ten", metavar="NAME", default="SinhTK_CQK")
ap.add_argument("--out-dir", default=paths.RUNS_DIR)
ap.add_argument("--suffix", "--hau-to", dest="hau_to", metavar="SUFFIX", default="test_fkd")
ap.add_argument("--split-dir", default=paths.SPLIT_DIR)
ap.add_argument("--beams", default="4,8")
ap.add_argument("--batch", type=int, default=32)
a = ap.parse_args()

chung = dict(num_layers=cfg.NUM_LAYER, d_model=cfg.D_MODEL, num_heads=cfg.NUM_HEADS, dff=cfg.DFF,
             len_in=cfg.LEN_IN, len_out=cfg.LEN_OUT, dropout=cfg.DROPOUT, mmoe_num_experts=cfg.MMOE_NUM_EXPERTS,
             mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN, mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN,
             mmoe_dropout=cfg.MMOE_DROPOUT, mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
             mmoe_gate_temperature=cfg.MMOE_GATE_TEMPERATURE, mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE,
             num_workers=cfg.NUM_WORKERS, use_mmoe=True, device=os.environ.get("V3_DEVICE", cfg.DEVICE),
             size_vocab=cfg.SIZE_VOCAB)
ck = os.path.join(a.out_dir, f"{a.ten}.pt")
dd_dir = os.path.join(a.out_dir, "du_doan")
t0 = time.time()
model, tok, pad, val_loader, test_loader, ds, ds_va, ds_te = cham_sinh.nap(ck, chung, a.split_dir, 64, True, a.batch)
dev = chung["device"]
sep_tk, eos, sos = model.tk_sep_idx, model.sep_idx, model.cls_idx
gold = {"val": [list(g) for g in ds_va.keywords_text], "test": [list(g) for g in ds_te.keywords_text]}
loaders = {"val": val_loader, "test": test_loader}


@torch.no_grad()
def gia_thuyet(tap, K):
    p = os.path.join(dd_dir, f"{a.ten}_beamtk_K{K}_{tap}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    hs, src = [], []
    t1 = time.time()
    for batch in loaders[tap]:
        s = batch[0].to(dev)
        src.extend(batch[4])
        for ung in model.sinh_beam(s, "key", beam=K, lp=1.0, ngram_block=0, tat_ca=True, tra_diem=True):
            hs.append([(d, t, ST.tach_cum(ids, tok, sep_tk, eos, pad, sos)) for d, t, ids in ung])
    kq = {"hs": hs, "src": src}
    pickle.dump(kq, open(p, "wb"))
    print(f"[GIAI MA] {tap} K={K}: {len(hs)} bai, {time.time() - t1:.0f} s -> {p}", flush=True)
    return kq


def bau(hs, cach, T, tau, giu_dau):
    if not hs:
        return []
    if cach == "deu":
        w = np.full(len(hs), 1.0 / len(hs))
    else:
        x = np.array([h[0] if cach == "diem" else h[1] for h in hs], dtype=float) / T
        w = np.exp(x - x.max()); w /= w.sum()
    sc, mau, thu_tu = {}, {}, []
    for wi, (_, _, cums) in zip(w, hs):
        thay = set()
        for c in cums:
            k = c.lower().strip()
            if not k or k in thay:
                continue
            thay.add(k)
            if k not in sc:
                sc[k] = 0.0; mau[k] = c; thu_tu.append(k)
            sc[k] += wi
    dau = {c.lower().strip() for c in hs[0][2]}
    return [mau[k] for k in thu_tu if sc[k] >= tau - 1e-12 or (giu_dau and k in dau)]


def dem(p, g):
    ps = {normalize_phrase(x) for x in p if str(x).strip()}; gs = {normalize_phrase(x) for x in g if str(x).strip()}
    return len(ps & gs), len(ps), len(gs)


def f1_nhanh(preds, golds):
    m, p_, g = np.array([dem(p, q) for p, q in zip(preds, golds)]).sum(0)
    P = m / max(p_, 1); R = m / max(g, 1)
    return 2 * P * R / max(P + R, 1e-12)


LUOI_T = {"deu": [1.0], "diem": [0.05, 0.1, 0.2, 0.5], "tong": [0.5, 1.0, 2.0, 4.0]}
LUOI_TAU = [round(x, 2) for x in np.arange(0.05, 1.0, 0.05)]
beams = [int(x) for x in a.beams.split(",")]
bang = []
for K in beams:
    gv = gia_thuyet("val", K)
    f_dau = f1_nhanh([h[0][2] if h else [] for h in gv["hs"]], gold["val"])
    bang.append({"K": K, "cach": "dau", "T": None, "tau": None, "giu_dau": True, "F1": f_dau,
                 "cum_moi_bai": float(np.mean([len(h[0][2]) if h else 0 for h in gv["hs"]]))})
    print(f"[VAL] K={K} chi gia thuyet dau: F1 {f_dau:.4f}", flush=True)
    for cach, Ts in LUOI_T.items():
        for T in Ts:
            for giu in (False, True):
                for tau in LUOI_TAU:
                    pr = [bau(h, cach, T, tau, giu) for h in gv["hs"]]
                    bang.append({"K": K, "cach": cach, "T": T, "tau": tau, "giu_dau": giu,
                                 "F1": f1_nhanh(pr, gold["val"]), "cum_moi_bai": float(np.mean([len(x) for x in pr]))})
            tot = max((b for b in bang if b["K"] == K and b["cach"] == cach and b["T"] == T), key=lambda b: b["F1"])
            print(f"[VAL] K={K} {cach:4s} T={T}: tot nhat tau={tot['tau']} giu_dau={tot['giu_dau']} "
                  f"F1 {tot['F1']:.4f} | {tot['cum_moi_bai']:.2f} cum/bai", flush=True)
chon = max(bang, key=lambda b: b["F1"])
print(f"[VAL] CHON: {chon}", flush=True)

# ---- TEST: mot lan ----
gt = gia_thuyet("test", chon["K"])
if chon["cach"] == "dau":
    pred = [h[0][2] if h else [] for h in gt["hs"]]
else:
    pred = [bau(h, chon["cach"], chon["T"], chon["tau"], chon["giu_dau"]) for h in gt["hs"]]
r = evaluate_keyphrase_full(pred, gold["test"], gt["src"])
nfc = lambda L: [[unicodedata.normalize("NFC", x) for x in l] for l in L]
r["F1_cham_NFC"] = evaluate_keyphrase_full(nfc(pred), nfc(gold["test"]), gt["src"])["micro"]["F1-score"]
r["cum_moi_bai"] = float(np.mean([len(x) for x in pred]))
f1 = r["micro"]["F1-score"]
assert abs(f1 - f1_nhanh(pred, gold["test"])) < 1e-9
pred_dau = [h[0][2] if h else [] for h in gt["hs"]]
f1_dau = f1_nhanh(pred_dau, gold["test"])

# ---- tom tat da chon tren val + Combined ----
ids = list(ds_te.article_ids)
p_tt = os.path.join(dd_dir, f"{a.ten}_{a.hau_to}_giai_ma_tt.pkl")
if os.path.exists(p_tt):
    d = pickle.load(open(p_tt, "rb")); assert d["article_id"] == ids
    pred_sum, ref_sum, nguon_tt = d["pred_sum"], d["ref_sum"], f"giai_ma_tt ({d['giai_ma']})"
else:
    d = pickle.load(open(os.path.join(dd_dir, f"{a.ten}_{a.hau_to}.pkl"), "rb"))
    assert [x["article_id"] for x in d["records"]] == ids
    pred_sum = [x["pred_sum"] for x in d["records"]]; ref_sum = [x["ref_sum"] for x in d["records"]]
    nguon_tt = "cham_sinh"
sc = tao_rouge_scorer(["rougeL"])
rl_bai = np.array([sc.score(rf, p)["rougeL"].fmeasure for rf, p in zip(ref_sum, pred_sum)])
comb = (rl_bai.mean() + f1) / 2
print(f"[TEST] tu khoa bo phieu: F1 {f1:.4f} P {r['micro']['Precision']:.4f} R {r['micro']['Recall']:.4f} "
      f"(present {r['present']['F1-score']:.4f} absent {r['absent']['F1-score']:.4f}) | NFC {r['F1_cham_NFC']:.4f} | "
      f"{r['cum_moi_bai']:.2f} cum/bai | gia thuyet dau K={chon['K']}: F1 {f1_dau:.4f}", flush=True)
print(f"[TEST] R-L ({nguon_tt}) {rl_bai.mean():.4f} | Combined {comb:.4f}", flush=True)

# ---- bootstrap ghep cap theo bai so voi pipeline single-task ----
B = paths.BASELINES_DIR + "/ket_qua/"
k_ta = np.array([dem(p, g) for p, g in zip(pred, gold["test"])])


def comb_idx(rl, k, ix):
    m, p_, g = k[ix].sum(0); P = m / max(p_, 1); R = m / max(g, 1); F = 2 * P * R / max(P + R, 1e-12)
    return (rl[ix].mean() + F) / 2


so_sanh = {}
if os.path.isdir(B):   # optional: paired bootstrap against the single-task baselines (TRANSMTL_BASELINES_DIR)
    tt = {t: (lambda m: np.array([m[i] for i in ids]))({x["id"]: float(x["rl"]) for x in
                                                         pickle.load(open(B + f"tom_tat_{t}/du_doan.pkl", "rb"))})
          for t in ("T5-small", "TextRank", "LexRank")}
    tk = {}
    for t in ("PhoBERT", "BiLSTM"):
        mm = {x["id"]: (x["pred"] if isinstance(x["pred"], list) else ast.literal_eval(x["pred"]))
              for x in pickle.load(open(B + f"tu_khoa_{t}/du_doan.pkl", "rb"))}
        tk[t] = np.array([dem(mm[i], g) for i, g in zip(ids, gold["test"])])
    rng = np.random.RandomState(42)
    mau = [rng.randint(0, len(ids), len(ids)) for _ in range(2000)]
    full = np.arange(len(ids))
    so_sanh = {}
    for t_tt, t_tk in (("T5-small", "PhoBERT"), ("TextRank", "PhoBERT"), ("LexRank", "PhoBERT"), ("T5-small", "BiLSTM")):
        d0 = comb_idx(rl_bai, k_ta, full) - comb_idx(tt[t_tt], tk[t_tk], full)
        ds_ = np.array([comb_idx(rl_bai, k_ta, ix) - comb_idx(tt[t_tt], tk[t_tk], ix) for ix in mau])
        lo, hi = np.percentile(ds_, [2.5, 97.5])
        so_sanh[f"{t_tt}+{t_tk}"] = {"Combined_pipeline": float(comb_idx(tt[t_tt], tk[t_tk], full)), "chenh": float(d0),
                                     "KTC95": [float(lo), float(hi)]}
        print(f"[BOOTSTRAP] {a.ten} - {t_tt}+{t_tk}: {d0:+.4f} KTC95% [{lo:+.4f}, {hi:+.4f}]", flush=True)

else:
    print(f"[BOOTSTRAP] baselines not found at {B}; comparison skipped", flush=True)

kq = {"tu_khoa": r, "tu_khoa_F1_gia_thuyet_dau": f1_dau, "chon_val": chon,
      "bang_val_top20": sorted(bang, key=lambda b: -b["F1"])[:20],
      "bang_val_chi_gia_thuyet_dau": [b for b in bang if b["cach"] == "dau"],
      "tom_tat_ROUGE-L": float(rl_bai.mean()), "nguon_tom_tat": nguon_tt, "Combined": float(comb),
      "bootstrap": so_sanh, "thoi_gian_s": time.time() - t0}
p = ck.replace(".pt", f"_{a.hau_to}_bau_cum_results.json")
json.dump(kq, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
pickle.dump({"article_id": ids, "pred_kws": pred, "gold_kws": gold["test"], "chon": chon},
            open(os.path.join(dd_dir, f"{a.ten}_{a.hau_to}_bau_cum.pkl"), "wb"))
print(f"XONG -> {p}", flush=True)
