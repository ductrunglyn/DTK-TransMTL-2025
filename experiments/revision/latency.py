"""R1.10 - latency of TransMTL: 10 warm-up runs (not timed), torch.cuda.synchronize around every measurement,
autoregressive generation until <eos> (summaries: beam 4, trigram blocking, at least 24 tokens; keyphrases:
beam 8 + phrase voting), detokenisation included.
(a) batch 1 on 500 random test articles (seed 0): median / p95 / mean per article; (b) batch 32 on the whole test
set: seconds per article. Also records the peak VRAM (max_memory_allocated) of each mode and, separately, the BPE
tokenisation time on the CPU. Run it on an idle GPU.
Output: Results_Score/phan_bien/DO_TRE_<NAME>.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import json, os, pickle, sys, time, numpy as np, torch
from torch.utils.data import DataLoader, Subset
from transmtl import scoring as cham_sinh; from transmtl import config as cfg; from transmtl import keyword_targets as ST
from transmtl.trainer import _decode_ids_to_text
TEN = sys.argv[1] if len(sys.argv) > 1 else "SinhTK_CQK_GSG2_FTMT"; R = paths.RUNS_DIR + "/"
chung = dict(num_layers=cfg.NUM_LAYER, d_model=cfg.D_MODEL, num_heads=cfg.NUM_HEADS, dff=cfg.DFF, len_in=cfg.LEN_IN, len_out=cfg.LEN_OUT,
             dropout=cfg.DROPOUT, mmoe_num_experts=cfg.MMOE_NUM_EXPERTS, mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN,
             mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN, mmoe_dropout=cfg.MMOE_DROPOUT, mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
             mmoe_gate_temperature=cfg.MMOE_GATE_TEMPERATURE, mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE,
             num_workers=cfg.NUM_WORKERS, use_mmoe=True, device="cuda", size_vocab=cfg.SIZE_VOCAB)
model, tok, pad, _, test_loader, ds, _, ds_te = cham_sinh.nap(R + f"{TEN}.pt", chung, paths.SPLIT_DIR, 64, True, 32)
SOS, EOS, SEP = model.cls_idx, model.sep_idx, model.tk_sep_idx
chon = pickle.load(open(R + f"du_doan/{TEN}_test_fkd_bau_cum.pkl", "rb"))["chon"]
def bau(hs):
    x = np.array([h[0] if chon["cach"] == "diem" else h[1] for h in hs], float) / chon["T"]; w = np.exp(x - x.max()); w /= w.sum(); s_, mau, thu = {}, {}, []
    for wi, (_, _, ids) in zip(w, hs):
        thay = set()
        for c in ST.tach_cum(ids, tok, SEP, EOS, pad, SOS):
            k = c.lower().strip()
            if k and k not in thay:
                thay.add(k)
                if k not in s_: s_[k] = 0.0; mau[k] = c; thu.append(k)
                s_[k] += wi
    return [mau[k] for k in thu if s_[k] >= chon["tau"] - 1e-12]
@torch.no_grad()
def mot_lo(s):
    tt = [_decode_ids_to_text(x, tok, model.idx2word, pad, SOS, EOS) for x in model.sinh_beam(s, "sum", beam=4, lp=1.0, ngram_block=3, min_len=24)]
    tk = [bau(h) for h in model.sinh_beam(s, "key", beam=chon["K"], lp=1.0, ngram_block=0, tat_ca=True, tra_diem=True)]
    return tt, tk
kq = {"mo_hinh": TEN, "gpu": torch.cuda.get_device_name(0), "khac_tren_gpu": os.popen("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader").read().strip()}
# (a) batch 1
idx = np.random.RandomState(0).choice(len(ds_te), 500, replace=False).tolist()
dl1 = DataLoader(Subset(test_loader.dataset, idx), batch_size=1, shuffle=False, collate_fn=test_loader.collate_fn)
it = iter(dl1); [mot_lo(next(it)[0].cuda()) for _ in range(10)]  # warm-up
torch.cuda.reset_peak_memory_stats(); ts = []
for b in dl1:
    s = b[0].cuda(); torch.cuda.synchronize(); t = time.perf_counter(); mot_lo(s); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
ts = np.array(ts); kq["batch1"] = {"so_bai": len(ts), "trung_vi_s": float(np.median(ts)), "p95_s": float(np.percentile(ts, 95)), "TB_s": float(ts.mean()),
                                   "dinh_VRAM_GiB": torch.cuda.max_memory_allocated() / 2**30}
# (b) batch 32, whole test set
torch.cuda.reset_peak_memory_stats(); tl = []; n = 0
for b in test_loader:
    s = b[0].cuda(); torch.cuda.synchronize(); t = time.perf_counter(); mot_lo(s); torch.cuda.synchronize(); tl.append(time.perf_counter() - t); n += s.size(0)
kq["batch32"] = {"so_bai": n, "s_moi_bai": float(sum(tl) / n), "trung_vi_lo_s": float(np.median(tl)), "p95_lo_s": float(np.percentile(tl, 95)),
                 "dinh_VRAM_GiB": torch.cuda.max_memory_allocated() / 2**30}
# BPE tokenisation on the CPU (not included in the two figures above)
import pandas as pd
txt = pd.read_csv(paths.SPLIT_DIR + "/test.csv").content.astype(str).tolist()[:500]
t = time.perf_counter(); [tok.encode(x) for x in txt]; kq["tach_BPE_CPU_s_moi_bai"] = (time.perf_counter() - t) / 500
kq["khac_tren_gpu_cuoi"] = os.popen("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader").read().strip()  # recorded again at the end, to detect other GPU jobs
kq["do_dai_dau_vao_toi_da"] = cfg.LEN_IN; kq["tham_so"] = sum(p.numel() for p in model.parameters())
os.makedirs("Results_Score/phan_bien", exist_ok=True)
json.dump(kq, open(f"Results_Score/phan_bien/DO_TRE_{TEN}.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(kq, ensure_ascii=False, indent=1))
