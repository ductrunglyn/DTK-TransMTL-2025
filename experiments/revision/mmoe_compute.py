"""R3.9 - compute accounting of the dense, soft-gated MMoE layer and of the parameter-matched shared FFN (R3.3).

Counts parameters in the saved checkpoints and multiply-accumulate operations (MACs) per input token of the linear
layers, analytically from the configuration (d = 300, 4 experts 300-1024-300, per-task gate MLP 300-75-4, shared FFN
300-4172-300). Dense MMoE: every expert runs on every token once; the two task gates only mix the shared expert
outputs, so experts are not recomputed per task. The encoder is shown for scale. No model is run.
Output: Results_Score/phan_bien/CHI_PHI_MMOE.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
import json

import torch

from transmtl import config as cfg
from transmtl import paths

d, E, H, T = cfg.D_MODEL, cfg.MMOE_NUM_EXPERTS, cfg.MMOE_EXPERT_HIDDEN, 2
G = max(d // 4, 32)          # gate hidden size (model.MMoE default)
H_FFN = 4172                 # shared FFN hidden size (model.FFNChiaSe default)

mac = {
    "mmoe_chuyen_gia": E * (d * H + H * d),
    "mmoe_cong": T * (d * G + G * E),
    "mmoe_tron": T * E * d,
    "ffn_chia_se": d * H_FFN + H_FFN * d,
    "encoder_1_lop_tuyen_tinh": 4 * d * d + 2 * d * cfg.DFF,   # Q, K, V, O projections + FFN
}
mac["mmoe_tong"] = mac["mmoe_chuyen_gia"] + mac["mmoe_cong"] + mac["mmoe_tron"]
mac["encoder_tuyen_tinh"] = cfg.NUM_LAYER * mac["encoder_1_lop_tuyen_tinh"]


def dem_tham_so(run, tien_to):
    sd = torch.load(_os.path.join(paths.RUNS_DIR, f"{run}.pt"), map_location="cpu")
    sd = sd.get("model_state_dict", sd) if isinstance(sd, dict) else sd
    def dem(items):   # tied weights (embedding = output projections) share storage: count them once
        thay, n = set(), 0
        for k, v in items:
            if torch.is_tensor(v) and v.data_ptr() not in thay:
                thay.add(v.data_ptr()); n += v.numel()
        return n
    tong = dem(sd.items())
    phan = dem((k, v) for k, v in sd.items() if k.startswith(tien_to))
    return phan, tong


kq = {"MACs_moi_token": mac, "cau_hinh": {"d": d, "so_chuyen_gia": E, "an_chuyen_gia": H, "an_cong": G, "an_ffn": H_FFN}}
kq["tham_so"] = {}
for run, ten in (("SinhTK_CQK_GSG2_FTMT", "TransMTL (MMoE)"), ("V4PB_FFNChiaSe_S42", "FFN chia se")):
    phan, tong = dem_tham_so(run, "mmoe.")
    kq["tham_so"][ten] = {"tang_mmoe_hoac_ffn": phan, "toan_state_dict_gom_buffer_ma_hoa_vi_tri": tong}
_os.makedirs("Results_Score/phan_bien", exist_ok=True)
json.dump(kq, open("Results_Score/phan_bien/CHI_PHI_MMOE.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(kq, indent=1))
print(f"MMoE {mac['mmoe_tong']/1e6:.3f} M MACs/token vs shared FFN {mac['ffn_chia_se']/1e6:.3f} M; "
      f"encoder linear layers {mac['encoder_tuyen_tinh']/1e6:.3f} M MACs/token")
