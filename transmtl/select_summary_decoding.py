# select_summary_decoding.py — chon cach giai ma TOM TAT tren VAL cho mo hinh sinh da train (21/11/2026),
# roi cham TEST mot lan; tu khoa giu nguyen du doan da cham (cach giai ma tu khoa chon tren val truoc do).
#   Luoi: greedy | beam K x chan n-gram x do dai toi thieu (BPE). Chon theo R-L tren n_val bai val
#   (cung tap con co dinh voi scoring.py). Ket qua: <ten>_<hau_to>_giai_ma_tt_results.json + pkl.
from . import paths
import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from . import config as cfg
from . import scoring as cham_sinh
from .data_utils import CollateCPU
from .evaluation import normalize_phrase, novel_ngram_ratio, tao_rouge_scorer
from .trainer import _decode_ids_to_text
from .utils import ensure_decoder_sos

ap = argparse.ArgumentParser()
ap.add_argument("--name", "--ten", dest="ten", metavar="NAME", default="SinhTK_CQK")
ap.add_argument("--out-dir", default=paths.RUNS_DIR)
ap.add_argument("--suffix", "--hau-to", dest="hau_to", metavar="SUFFIX", default="test_fkd")
ap.add_argument("--split-dir", default=paths.SPLIT_DIR)
ap.add_argument("--n-val", type=int, default=1000)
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
t0 = time.time()
model, tok, pad, val_loader, test_loader, ds, ds_va, ds_te = cham_sinh.nap(ck, chung, a.split_dir, 64, True, a.batch)
dev = chung["device"]
sc = tao_rouge_scorer(["rouge1", "rouge2", "rougeL"])

LUOI = [("greedy", 1, 0, 0)] + [(f"beam{k}_chan{b}_min{m}", k, b, m)
                                for k in (2, 4, 6) for b in (0, 3) for m in (0, 24, 30)]


@torch.no_grad()
def giai_ma(loader, cau_hinh):
    ref, out = [], {c[0]: [] for c in cau_hinh}
    for batch in loader:
        src = batch[0].to(dev)
        tgt = ensure_decoder_sos(batch[1].to(dev), model, dev).cpu().numpy()
        ref.extend(_decode_ids_to_text(t.tolist(), tok, model.idx2word, pad, model.cls_idx, model.sep_idx) for t in tgt)
        for ten, k, b, m in cau_hinh:
            ids = (model.sinh_tham_lam(src, "sum") if ten == "greedy"
                   else model.sinh_beam(src, "sum", beam=k, lp=1.0, ngram_block=b, min_len=m))
            out[ten].extend(_decode_ids_to_text(x, tok, model.idx2word, pad, model.cls_idx, model.sep_idx) for x in ids)
    return ref, out


idx = np.random.RandomState(0).choice(len(ds_va), min(a.n_val, len(ds_va)), replace=False).tolist()
sub = DataLoader(Subset(ds_va, idx), batch_size=a.batch, shuffle=False,
                 collate_fn=CollateCPU(pad_idx=pad, vocab_size=ds.vocab_size))
ref_v, out_v = giai_ma(sub, LUOI)
bang = {}
for ten, *_ in LUOI:
    rl = float(np.mean([sc.score(r, p)["rougeL"].fmeasure for r, p in zip(ref_v, out_v[ten])]))
    dd = float(np.mean([len(p.split()) for p in out_v[ten]]))
    bang[ten] = {"R-L": rl, "do_dai_am_tiet": dd}
    print(f"[VAL {len(idx)} bai] {ten:22s} R-L {rl:.4f} | {dd:.1f} am tiet", flush=True)
print(f"[VAL] do dai vang TB {np.mean([len(r.split()) for r in ref_v]):.1f} am tiet", flush=True)
chon = max(bang, key=lambda t: bang[t]["R-L"])
cfg_chon = [c for c in LUOI if c[0] == chon]
print(f"[VAL] chon: {chon}", flush=True)

ref_t, out_t = giai_ma(test_loader, cfg_chon)
pred = out_t[chon]
src_te = list(ds_te.raw_texts)
rr = [sc.score(r, p) for r, p in zip(ref_t, pred)]
rl_bai = np.array([x["rougeL"].fmeasure for x in rr])
tom_tat = {"ROUGE-1": float(np.mean([x["rouge1"].fmeasure for x in rr])),
           "ROUGE-2": float(np.mean([x["rouge2"].fmeasure for x in rr])),
           "ROUGE-L": float(rl_bai.mean()), "n": len(rr),
           **{f"novel-{n}gram": float(np.mean([novel_ngram_ratio(p, s_, n) for p, s_ in zip(pred, src_te)])) for n in (1, 2, 3)},
           "do_dai_am_tiet_TB": float(np.mean([len(p.split()) for p in pred]))}

# tu khoa: du doan da cham (chon tren val) trong pkl cua lan cham truoc
cu = pickle.load(open(os.path.join(a.out_dir, "du_doan", f"{a.ten}_{a.hau_to}.pkl"), "rb"))
kq_cu = json.load(open(ck.replace(".pt", f"_{a.hau_to}_results.json"), encoding="utf-8"))
tk_chon = cu["tu_khoa_chon"]
assert [r["article_id"] for r in cu["records"]] == list(ds_te.article_ids)
f1 = kq_cu["tu_khoa"]["micro"]["F1-score"]
comb = (tom_tat["ROUGE-L"] + f1) / 2
print(f"[TEST] {chon}: R-1 {tom_tat['ROUGE-1']:.4f} R-2 {tom_tat['ROUGE-2']:.4f} R-L {tom_tat['ROUGE-L']:.4f} | "
      f"Key-F1 ({tk_chon}) {f1:.4f} | Combined {comb:.4f} (truoc: R-L {kq_cu['tom_tat']['ROUGE-L']:.4f}, "
      f"Combined {kq_cu['Combined']:.4f})", flush=True)


# bootstrap ghep cap theo bai so voi pipeline single-task
def dem(p, g):
    ps = {normalize_phrase(x) for x in p if str(x).strip()}; gs = {normalize_phrase(x) for x in g if str(x).strip()}
    return len(ps & gs), len(ps), len(gs)


def comb_idx(rl, k, ix):
    m, p_, g = k[ix].sum(0); P = m / max(p_, 1); R = m / max(g, 1); F = 2 * P * R / max(P + R, 1e-12)
    return (rl[ix].mean() + F) / 2


import ast
B = paths.BASELINES_DIR + "/ket_qua/"
ids = list(ds_te.article_ids)
gold = {r["article_id"]: r["gold_kws"] for r in cu["records"]}
k_ta = np.array([dem(r[f"pred_kws_{tk_chon}"], r["gold_kws"]) for r in cu["records"]])
so_sanh = {}
if os.path.isdir(B):   # optional: paired bootstrap against the single-task baselines (TRANSMTL_BASELINES_DIR)
    t5 = {d["id"]: float(d["rl"]) for d in pickle.load(open(B + "tom_tat_T5-small/du_doan.pkl", "rb"))}
    t5_rl = np.array([t5[i] for i in ids])
    rng = np.random.RandomState(42)
    so_sanh = {}
    for ten in ("BiLSTM", "PhoBERT"):
        mm = {d["id"]: (d["pred"] if isinstance(d["pred"], list) else ast.literal_eval(d["pred"]))
              for d in pickle.load(open(B + f"tu_khoa_{ten}/du_doan.pkl", "rb"))}
        kb = np.array([dem(mm[i], gold[i]) for i in ids])
        full = np.arange(len(ids))
        d0 = comb_idx(rl_bai, k_ta, full) - comb_idx(t5_rl, kb, full)
        ds_ = np.array([comb_idx(rl_bai, k_ta, ix) - comb_idx(t5_rl, kb, ix)
                        for ix in (rng.randint(0, len(ids), len(ids)) for _ in range(2000))])
        lo, hi = np.percentile(ds_, [2.5, 97.5])
        so_sanh[f"T5+{ten}"] = {"chenh": float(d0), "KTC95": [float(lo), float(hi)], "P_chenh_le_0": float(np.mean(ds_ <= 0))}
        print(f"[BOOTSTRAP] {a.ten} - T5+{ten}: {d0:+.4f} KTC95% [{lo:+.4f}, {hi:+.4f}]", flush=True)

else:
    print(f"[BOOTSTRAP] baselines not found at {B}; comparison skipped", flush=True)

kq = {"tom_tat": tom_tat, "giai_ma_tom_tat_chon": chon, "bang_val": bang, "tu_khoa_chon": tk_chon,
      "tu_khoa_F1": f1, "Combined": comb, "bootstrap": so_sanh, "thoi_gian_s": time.time() - t0}
p = ck.replace(".pt", f"_{a.hau_to}_giai_ma_tt_results.json")
json.dump(kq, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
pickle.dump({"giai_ma": chon, "pred_sum": pred, "ref_sum": ref_t, "article_id": ids},
            open(os.path.join(a.out_dir, "du_doan", f"{a.ten}_{a.hau_to}_giai_ma_tt.pkl"), "wb"))
print(f"XONG -> {p}", flush=True)
