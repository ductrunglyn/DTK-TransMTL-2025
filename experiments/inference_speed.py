import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))  # repo root
# inference_speed.py — do THOI GIAN SUY LUAN cua mo hinh chinh tren TOAN BO tap test (22/11/2026).
#   Cung cach do voi baseline single-task (2025-ICTA-Single_Task/single_task): sinh theo lo tren ca tap test,
#   torch.cuda.synchronize truoc/sau, tinh ca ghep lo + giai ma ra van ban; bao s/bai = tong / so bai.
#   Cau hinh giai ma = cau hinh chinh (chon tren val): tom tat beam 4, chan 3-gram, do dai toi thieu 24 BPE;
#   tu khoa beam 8 + bo phieu cum (softmax diem chuan hoa / 0,2; nguong 0,4).
#   Kiem tra them: du doan phai TRUNG voi du doan da cham (pkl giai_ma_tt + bau_cum).
#   CHI CHAY KHI GPU KHONG CO TIEN TRINH KHAC.
#   THEM 22/11 (lan 2): luot 1 bi lan voi luot train SinhTK_CQK_GSG2 -> them GIAM SAT tien trinh GPU la
#   (moi 5 s; bo qua chinh minh + celery cua root); ghi vao json.
from transmtl import paths
import json
import os
import pickle
import subprocess
import threading
import time

import numpy as np
import torch

from transmtl import scoring as cham_sinh
from transmtl import config as cfg
from transmtl import keyword_targets as ST
from transmtl.trainer import _decode_ids_to_text

def _gpu_pids():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
        return {int(x) for x in out.split() if x.strip().isdigit()}
    except Exception:
        return set()


def _lenh(p):
    try:
        return open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
    except Exception:
        return "?"


class GiamSat(threading.Thread):
    def __init__(self, chu_ky=5.0):
        super().__init__(daemon=True)
        self.chu_ky, self.la, self.dung = chu_ky, {}, threading.Event()

    def run(self):
        toi = os.getpid()
        while not self.dung.is_set():
            for p in _gpu_pids():
                if p != toi and p not in self.la:
                    c = _lenh(p)
                    if "celery -A config.celery worker" not in c:
                        self.la[p] = c[:200]
            self.dung.wait(self.chu_ky)


gs = GiamSat()
gs.start()
import sys
TEN, R = (sys.argv[1] if len(sys.argv) > 1 else "SinhTK_CQK_GSG2_FTMT"), paths.RUNS_DIR + "/"   # THEM 30/11: ten mo hinh
chung = dict(num_layers=cfg.NUM_LAYER, d_model=cfg.D_MODEL, num_heads=cfg.NUM_HEADS, dff=cfg.DFF,
             len_in=cfg.LEN_IN, len_out=cfg.LEN_OUT, dropout=cfg.DROPOUT, mmoe_num_experts=cfg.MMOE_NUM_EXPERTS,
             mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN, mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN,
             mmoe_dropout=cfg.MMOE_DROPOUT, mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
             mmoe_gate_temperature=cfg.MMOE_GATE_TEMPERATURE, mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE,
             num_workers=cfg.NUM_WORKERS, use_mmoe=True, device=os.environ.get("V3_DEVICE", cfg.DEVICE),
             size_vocab=cfg.SIZE_VOCAB)
dev = chung["device"]
model, tok, pad, _, test_loader, ds, _, ds_te = cham_sinh.nap(R + f"{TEN}.pt", chung,
                                                               paths.SPLIT_DIR,
                                                               64, True, 32)
SOS, EOS, SEP = model.cls_idx, model.sep_idx, model.tk_sep_idx
tt_luu = pickle.load(open(R + f"du_doan/{TEN}_test_fkd_giai_ma_tt.pkl", "rb"))
tk_luu = pickle.load(open(R + f"du_doan/{TEN}_test_fkd_bau_cum.pkl", "rb"))
chon = tk_luu["chon"]
assert chon["cach"] in ("diem", "tong") and chon["K"] == 8   # THEM 30/11: v4 chon "tong"


def bau(hs, T, tau):
    if not hs:
        return []
    x = np.array([h[0] if chon["cach"] == "diem" else h[1] for h in hs], dtype=float) / T
    w = np.exp(x - x.max()); w /= w.sum()
    s_, mau, thu = {}, {}, []
    for wi, (_, _, ids) in zip(w, hs):
        thay = set()
        for c in ST.tach_cum(ids, tok, SEP, EOS, pad, SOS):
            k = c.lower().strip()
            if not k or k in thay:
                continue
            thay.add(k)
            if k not in s_:
                s_[k] = 0.0; mau[k] = c; thu.append(k)
            s_[k] += wi
    return [mau[k] for k in thu if s_[k] >= tau - 1e-12]


@torch.no_grad()
def chay(lam_tt=True, lam_tk=True):
    tt, tk = [], []
    for batch in test_loader:
        s = batch[0].to(dev)
        if lam_tt:
            tt.extend(_decode_ids_to_text(x, tok, model.idx2word, pad, SOS, EOS)
                      for x in model.sinh_beam(s, "sum", beam=4, lp=1.0, ngram_block=3, min_len=24))
        if lam_tk:
            tk.extend(bau(h, chon["T"], chon["tau"])
                      for h in model.sinh_beam(s, "key", beam=8, lp=1.0, ngram_block=0, tat_ca=True, tra_diem=True))
    return tt, tk


def do(**kw):
    torch.cuda.synchronize(); t = time.time()
    out = chay(**kw)
    torch.cuda.synchronize()
    return time.time() - t, out


# lam nong (khong tinh): 2 lo dau
it = iter(test_loader)
with torch.no_grad():
    for _ in range(2):
        s = next(it)[0].to(dev)
        model.sinh_beam(s, "sum", beam=4, ngram_block=3, min_len=24); model.sinh_beam(s, "key", beam=8, tat_ca=True, tra_diem=True)
n = len(ds_te)
t_ca, (tt, tk) = do(lam_tt=True, lam_tk=True)
t_tt, _ = do(lam_tt=True, lam_tk=False)
t_tk, _ = do(lam_tt=False, lam_tk=True)
gs.dung.set(); gs.join()
trung_tt = float(np.mean([a == b for a, b in zip(tt, tt_luu["pred_sum"])]))
trung_tk = float(np.mean([a == b for a, b in zip(tk, tk_luu["pred_kws"])]))
kq = {"mo_hinh": f"{TEN} + bo phieu cum", "so_bai": n, "batch": 32, "bo_phieu": chon, "gpu": torch.cuda.get_device_name(0),
      "tong_s": t_ca, "s_moi_bai": t_ca / n, "tom_tat_s_moi_bai": t_tt / n, "tu_khoa_s_moi_bai": t_tk / n,
      "ty_le_trung_du_doan_da_cham": {"tom_tat": trung_tt, "tu_khoa": trung_tk},
      "so_tham_so": sum(p.numel() for p in model.parameters()),
      "tien_trinh_GPU_la": {str(k): v for k, v in gs.la.items()}, "do_sach": not gs.la,
      "ket_thuc": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(kq, open(R + f"{TEN}_thoi_gian_suy_luan.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(kq, ensure_ascii=False, indent=1), flush=True)
