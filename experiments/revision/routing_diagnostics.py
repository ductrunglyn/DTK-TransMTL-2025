"""R1.8 / R3.2 / R3.3 - routing diagnostics of the token-level MMoE gates on the whole test set (encoder and gates
only, no generation). Output: Results_Score/phan_bien/DINH_TUYEN_<NAME>.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import json, os, sys, math
import numpy as np, torch, torch.nn.functional as F
from transmtl import scoring as cham_sinh; from transmtl import config as cfg
TEN = sys.argv[1] if len(sys.argv) > 1 else "SinhTK_CQK_GSG2_FTMT"; R = paths.RUNS_DIR + "/"
chung = dict(num_layers=cfg.NUM_LAYER, d_model=cfg.D_MODEL, num_heads=cfg.NUM_HEADS, dff=cfg.DFF, len_in=cfg.LEN_IN, len_out=cfg.LEN_OUT,
             dropout=cfg.DROPOUT, mmoe_num_experts=cfg.MMOE_NUM_EXPERTS, mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN,
             mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN, mmoe_dropout=cfg.MMOE_DROPOUT, mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
             mmoe_gate_temperature=cfg.MMOE_GATE_TEMPERATURE, mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE,
             num_workers=cfg.NUM_WORKERS, use_mmoe=True, device="cuda", size_vocab=cfg.SIZE_VOCAB)
model, tok, pad, _, test_loader, ds, _, ds_te = cham_sinh.nap(R + f"{TEN}.pt", chung, paths.SPLIT_DIR, 64, True, 32)
mm = model.mmoe; E = len(mm.experts); T = mm.gate_temperature
gold = [list(g) for g in ds_te.keywords_text]
def ids_cum(ph):
    s = set()
    for v in (ph, " " + ph, ph.lower(), " " + ph.lower()):
        s.update(tok.encode(v).ids if hasattr(tok.encode(v), "ids") else tok.encode(v))
    return s
tai = np.zeros((2, E)); ent_tok = [0.0, 0.0]; max_p = [0.0, 0.0]; n = 0; dong_y = 0; js = 0.0
nhom = {"trong_cum_vang": [np.zeros((2, E)), 0], "ngoai": [np.zeros((2, E)), 0]}
cos_cg = np.zeros((E, E)); k = 0
with torch.no_grad():
    for batch in test_loader:
        src = batch[0].to("cuda"); m = src != pad
        x = model.pos_encoding(model._nhung(src, False, 0.0) * math.sqrt(model.d_model))
        h = model.encoder(x, training=False, mask=(src == pad).unsqueeze(1).unsqueeze(2))
        g = torch.stack([F.softmax(mm.gates[t](h) / T, -1) for t in range(2)])   # (2,B,L,E)
        gm = g[:, m]                                                               # (2,N,E)
        tai += gm.sum(1).cpu().numpy(); N = gm.shape[1]; n += N
        for t in range(2):
            ent_tok[t] += float((-(gm[t] * gm[t].clamp_min(1e-12).log()).sum(-1)).sum()); max_p[t] += float(gm[t].max(-1).values.sum())
        dong_y += int((gm[0].argmax(-1) == gm[1].argmax(-1)).sum())
        M = 0.5 * (gm[0] + gm[1]); js += float((0.5 * (gm[0] * (gm[0].clamp_min(1e-12) / M.clamp_min(1e-12)).log()).sum(-1)
                                                 + 0.5 * (gm[1] * (gm[1].clamp_min(1e-12) / M.clamp_min(1e-12)).log()).sum(-1)).sum())
        # Token groups: inside a gold keyphrase (approximated by its BPE ids) / outside
        b0 = k
        for i in range(src.size(0)):
            ids = set().union(*[ids_cum(p) for p in gold[b0 + i]]) if gold[b0 + i] else set()
            mi = m[i]; trong = torch.tensor([int(v) in ids for v in src[i].tolist()], device="cuda") & mi
            for ten_n, mk in (("trong_cum_vang", trong), ("ngoai", mi & ~trong)):
                nhom[ten_n][0] += g[:, i][:, mk].sum(1).cpu().numpy(); nhom[ten_n][1] += int(mk.sum())
        k += src.size(0)
        # Similarity of the expert outputs (sample of 2,000 tokens per batch)
        hh = h[m][:2000]; o = torch.stack([F.normalize(e(hh), dim=-1) for e in mm.experts])   # (E,n,d)
        cos_cg += torch.einsum("and,bnd->ab", o, o).cpu().numpy() / o.shape[1]
nb = k / 32
kq = {"mo_hinh": TEN, "so_chuyen_gia": E, "nhiet_do_cong": T, "so_token": n,
      "tai_chuyen_gia": {t: (tai[i] / n).round(4).tolist() for i, t in enumerate(["tom_tat", "tu_khoa"])},
      "entropy_chuan_hoa_cua_tai_TB": {t: float(-(tai[i] / n * np.log(tai[i] / n)).sum() / np.log(E)) for i, t in enumerate(["tom_tat", "tu_khoa"])},
      "entropy_chuan_hoa_TB_theo_token": {t: ent_tok[i] / n / np.log(E) for i, t in enumerate(["tom_tat", "tu_khoa"])},
      "ty_trong_chuyen_gia_lon_nhat_TB": {t: max_p[i] / n for i, t in enumerate(["tom_tat", "tu_khoa"])},
      "hai_tac_vu_cung_chuyen_gia_argmax": dong_y / n, "JS_giua_hai_cong_TB_theo_token": js / n,
      "tai_theo_nhom_token": {ten_n: {"so_token": c, "tom_tat": (s[0] / max(c, 1)).round(4).tolist(), "tu_khoa": (s[1] / max(c, 1)).round(4).tolist()} for ten_n, (s, c) in nhom.items()},
      "cosine_dau_ra_chuyen_gia_TB": (cos_cg / nb).round(3).tolist()}
os.makedirs("Results_Score/phan_bien", exist_ok=True)
json.dump(kq, open(f"Results_Score/phan_bien/DINH_TUYEN_{TEN}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(kq, ensure_ascii=False, indent=1))
