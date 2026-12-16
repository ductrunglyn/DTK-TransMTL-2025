# scoring.py — cham TransMTL_v3 co nhanh SINH tu khoa (20/11/2026), cung thuoc do voi FKD/baseline.
#
# Moi lua chon giai ma lam tren VAL; TEST chay mot lan voi lua chon da chot:
#   * Tom tat: beam search DA SUA (beam 4, chan 3-gram), phat do dai lp chon tren n_val_tt bai val.
#   * Tu khoa: chon cach giai ma theo Key-F1 micro tren toan bo val:
#       sinh_greedy | sinh_beam (gia thuyet tot nhat) | sinh_beam_hop (hop cum cua cac gia thuyet)
#       | crf (trich xuat am tiet, o_bias chon tren val) | sinh_hop_crf (cach sinh tot nhat hop crf).
# Ket qua: <checkpoint>_<hau_to>_results.json (+ pickle du doan tung bai).
from . import paths
import json
import os
import time
import unicodedata

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from . import training_extras as NC
from . import keyword_targets as ST
from .data_utils import CollateCPU, get_loaders_presplit
from .evaluation import evaluate_keyphrase_full, novel_ngram_ratio, tao_rouge_scorer
from .trainer import _decode_ids_to_text
from .model import TransformerMTL
from .utils import ensure_decoder_sos, load_checkpoint_state


def _hop(*ds):
    out, thay = [], set()
    for d in ds:
        for c in d:
            k = c.lower().strip()
            if k and k not in thay:
                thay.add(k); out.append(c)
    return out


def _nfc(L):
    return [[unicodedata.normalize("NFC", x) for x in l] for l in L]


def _f1(pred, gold, src):
    return evaluate_keyphrase_full(pred, gold, src)["micro"]["F1-score"]


@torch.no_grad()
def _chay(model, loader, device, tokenizer, pad_idx, lam_tom_tat=None, lam_tu_khoa=True, beam=4):
    """Tra ve dict: ref, src, tom_tat{lp: [text]}, sinh_greedy, sinh_beam, sinh_beam_hop."""
    kq = {"ref": [], "src": [], "tom_tat": {lp: [] for lp in (lam_tom_tat or [])},
          "sinh_greedy": [], "sinh_beam": [], "sinh_beam_hop": []}
    sep_tk, eos, sos = model.tk_sep_idx, model.sep_idx, model.cls_idx
    for batch in loader:
        src = batch[0].to(device)
        tgt = ensure_decoder_sos(batch[1].to(device), model, device).cpu().numpy()
        kq["src"].extend(batch[4])
        kq["ref"].extend(_decode_ids_to_text(t.tolist(), tokenizer, model.idx2word, pad_idx, sos, eos) for t in tgt)
        for lp in (lam_tom_tat or []):
            ids = model.sinh_beam(src, "sum", beam=beam, lp=lp, ngram_block=3)
            kq["tom_tat"][lp].extend(_decode_ids_to_text(x, tokenizer, model.idx2word, pad_idx, sos, eos) for x in ids)
        if lam_tu_khoa:
            g = model.sinh_tham_lam(src, "key")
            kq["sinh_greedy"].extend(ST.tach_cum(x, tokenizer, sep_tk, eos, pad_idx, sos) for x in g)
            bh = model.sinh_beam(src, "key", beam=beam, lp=1.0, ngram_block=0, tat_ca=True)
            for hs in bh:
                cums = [ST.tach_cum(h, tokenizer, sep_tk, eos, pad_idx, sos) for h in hs]
                kq["sinh_beam"].append(cums[0] if cums else [])
                kq["sinh_beam_hop"].append(_hop(*cums))
    return kq


def nap(ck, chung, split_dir, len_key=64, buoc_trong_so=True, batch_size=32):
    """Nap mo hinh sinh tu khoa tu checkpoint + loader val/test (THEM 21/11, tach tu cham())."""
    device = chung["device"]
    _, val_loader, test_loader, _, pad_idx, w2i, i2w, _, ds, ds_va, ds_te = get_loaders_presplit(
        split_dir, chung["len_in"], chung["len_out"], chung["num_workers"], batch_size,
        tokenizer_dir=paths.TOKENIZER_DIR, vocab_size=chung["size_vocab"], min_frequency=3,
        chi_test=True, kem_val=True, muc_tieu_tk=True, len_key=len_key)
    tok = ds.tokenizer
    st = load_checkpoint_state(ck, device)
    st = {k: v for k, v in st.items() if k != "weight_logits"}
    # THEM 22/11 (cat bo): tu nhan biet checkpoint KHONG MMoE (khong co khoa mmoe.*) -> dung dung kien truc
    use_mmoe = chung["use_mmoe"] if any(k.startswith("mmoe.") for k in st) else None
    # THEM 24/11: cong MMoE theo token khong nhan ra tu khoa tensor (cung hinh dang) -> doc tep cau hinh canh checkpoint
    _ch = ck.replace(".pt", "_cau_hinh.json")
    cong_token = bool(json.load(open(_ch, encoding="utf-8")).get("mmoe_cong_token")) if os.path.exists(_ch) else False
    # THEM 30/11 (do ben): kien truc ghi canh checkpoint (so lop, dau, DFF, so chuyen gia...) ghi de chung
    if os.path.exists(_ch):
        chung = {**chung, **json.load(open(_ch, encoding="utf-8")).get("kien_truc", {})}
    model = TransformerMTL(
        num_layers=chung["num_layers"], d_model=chung["d_model"], num_heads=chung["num_heads"], dff=chung["dff"],
        max_len_in=chung["len_in"], max_len_out=chung["len_out"], dropout=chung["dropout"],
        word2idx=w2i, idx2word=i2w, num_key_labels=5, pad_idx=pad_idx,
        mmoe_num_experts=chung["mmoe_num_experts"], mmoe_expert_hidden=chung["mmoe_expert_hidden"],
        mmoe_gate_hidden=chung["mmoe_gate_hidden"], mmoe_dropout=chung["mmoe_dropout"],
        mmoe_use_residual=chung["mmoe_use_residual"], mmoe_gate_temperature=chung["mmoe_gate_temperature"],
        mmoe_residual_scale=chung["mmoe_residual_scale"], use_mmoe=use_mmoe, use_copy=True,
        sinh_tu_khoa=True, buoc_trong_so=buoc_trong_so, max_len_key=len_key,
        **({"mmoe_cong_token": True} if cong_token else {})).to(device)   # chi truyen khi bat -> tuong thich lop cu
    model.load_state_dict(st, strict=True)
    model.eval()
    return model, tok, pad_idx, val_loader, test_loader, ds, ds_va, ds_te


def cham(ck, chung, split_dir, hau_to="test_fkd", dump_path=None, len_key=64, buoc_trong_so=True,
         kem_crf=True, beam=4, n_val_tt=1000, luoi_lp=(0.6, 1.0, 1.4), batch_size=32, log=print):
    device = chung["device"]
    t0 = time.time()
    model, tok, pad_idx, val_loader, test_loader, ds, ds_va, ds_te = nap(ck, chung, split_dir, len_key,
                                                                          buoc_trong_so, batch_size)
    gold_va = [list(g) for g in ds_va.keywords_text]
    gold_te = [list(g) for g in ds_te.keywords_text]

    # ---- VAL 1: phat do dai tom tat tren n_val_tt bai (chon ngau nhien co dinh) ----
    idx = np.random.RandomState(0).choice(len(ds_va), min(n_val_tt, len(ds_va)), replace=False).tolist()
    sub = DataLoader(Subset(ds_va, idx), batch_size=batch_size, shuffle=False,
                     collate_fn=CollateCPU(pad_idx=pad_idx, vocab_size=ds.vocab_size))
    v1 = _chay(model, sub, device, tok, pad_idx, lam_tom_tat=list(luoi_lp), lam_tu_khoa=False, beam=beam)
    sc = tao_rouge_scorer(["rouge1", "rouge2", "rougeL"])
    bang_lp = {lp: float(np.mean([sc.score(r, p)["rougeL"].fmeasure for r, p in zip(v1["ref"], v1["tom_tat"][lp])]))
               for lp in luoi_lp}
    lp_chon = max(luoi_lp, key=lambda x: bang_lp[x])
    for lp in luoi_lp:
        log(f"[VAL tom tat] beam {beam} lp {lp}: R-L {bang_lp[lp]:.4f} ({len(idx)} bai)")
    log(f"[VAL] chon lp = {lp_chon}")

    # ---- VAL 2: cach giai ma tu khoa (toan bo val) ----
    v2 = _chay(model, val_loader, device, tok, pad_idx, lam_tom_tat=None, lam_tu_khoa=True, beam=beam)
    src_va = v2["src"]
    ung_vien = {k: v2[k] for k in ("sinh_greedy", "sinh_beam", "sinh_beam_hop")}
    o_bias, bang_ob = 0.0, None
    if kem_crf:
        o_bias, bang_ob, crf_va = NC.chon_o_bias(model, val_loader, gold_va, tok, pad_idx, device, tra_du_doan=True)
        ung_vien["crf"] = crf_va
    bang_tk = {k: _f1(v, gold_va, src_va) for k, v in ung_vien.items()}
    sinh_tot = max(("sinh_greedy", "sinh_beam", "sinh_beam_hop"), key=lambda k: bang_tk[k])
    if kem_crf:
        ung_vien["sinh_hop_crf"] = [_hop(a, b) for a, b in zip(ung_vien[sinh_tot], ung_vien["crf"])]
        bang_tk["sinh_hop_crf"] = _f1(ung_vien["sinh_hop_crf"], gold_va, src_va)
    tk_chon = max(bang_tk, key=lambda k: bang_tk[k])
    for k, v in bang_tk.items():
        log(f"[VAL tu khoa] {k:14s} F1 {v:.4f} | {np.mean([len(x) for x in ung_vien[k]]):.2f} cum/bai")
    log(f"[VAL] chon tu khoa = {tk_chon} (o_bias crf {o_bias}; sinh tot nhat {sinh_tot})")

    # ---- TEST: mot lan ----
    vt = _chay(model, test_loader, device, tok, pad_idx, lam_tom_tat=[lp_chon], lam_tu_khoa=True, beam=beam)
    src_te = vt["src"]
    assert len(src_te) == len(gold_te)
    tk_te = {k: vt[k] for k in ("sinh_greedy", "sinh_beam", "sinh_beam_hop")}
    if kem_crf:
        tk_te["crf"] = []
        for batch in test_loader:
            s = batch[0].to(device)
            em = model(inp=s, task="key", training=False)["key_emissions"]
            dec = NC.giai_ma_crf(model, em, s, pad_idx, o_bias)
            for i in range(s.size(0)):
                n = min(len(batch[5][i]), int((s[i] != pad_idx).sum().item()))
                tk_te["crf"].append(NC.giai_ma_cum_am_tiet(dec[i][:n], NC.offsets_cua(tok, batch[4][i], n), batch[4][i]))
        tk_te["sinh_hop_crf"] = [_hop(a, b) for a, b in zip(tk_te[sinh_tot], tk_te["crf"])]
    pred_tt = vt["tom_tat"][lp_chon]
    rr = [sc.score(r, p) for r, p in zip(vt["ref"], pred_tt)]
    tom_tat = {"ROUGE-1": float(np.mean([x["rouge1"].fmeasure for x in rr])),
               "ROUGE-2": float(np.mean([x["rouge2"].fmeasure for x in rr])),
               "ROUGE-L": float(np.mean([x["rougeL"].fmeasure for x in rr])), "n": len(rr),
               **{f"novel-{n}gram": float(np.mean([novel_ngram_ratio(p, s_, n) for p, s_ in zip(pred_tt, src_te)]))
                  for n in (1, 2, 3)},
               "do_dai_am_tiet_TB": float(np.mean([len(p.split()) for p in pred_tt]))}
    tu_khoa = {}
    for k, v in tk_te.items():
        r = evaluate_keyphrase_full(v, gold_te, src_te)
        r["F1_cham_NFC"] = _f1(_nfc(v), _nfc(gold_te), src_te)
        r["cum_moi_bai"] = float(np.mean([len(x) for x in v]))
        r["ty_le_bai_khong_co_cum"] = float(np.mean([len(x) == 0 for x in v]))
        tu_khoa[k] = r
    f1 = tu_khoa[tk_chon]["micro"]["F1-score"]
    kq = {"tom_tat": tom_tat, "tu_khoa_chon": tk_chon, "tu_khoa": tu_khoa[tk_chon], "tu_khoa_moi_cach": tu_khoa,
          "Combined": (tom_tat["ROUGE-L"] + f1) / 2,
          "Combined_cham_NFC": (tom_tat["ROUGE-L"] + tu_khoa[tk_chon]["F1_cham_NFC"]) / 2,
          "val": {"lp_tom_tat": bang_lp, "lp_chon": lp_chon, "tu_khoa_F1": bang_tk, "o_bias_crf": o_bias,
                  "bang_o_bias": {str(a): b for a, b in (bang_ob or {}).items()}},
          "beam": beam, "checkpoint": ck, "thoi_gian_cham_s": time.time() - t0}
    p = ck.replace(".pt", f"_{hau_to}_results.json")
    json.dump(kq, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log(f"[TEST] R-1 {tom_tat['ROUGE-1']:.4f} R-2 {tom_tat['ROUGE-2']:.4f} R-L {tom_tat['ROUGE-L']:.4f} | "
        f"Key-F1 ({tk_chon}) {f1:.4f} P {tu_khoa[tk_chon]['micro']['Precision']:.4f} "
        f"R {tu_khoa[tk_chon]['micro']['Recall']:.4f} | Combined {kq['Combined']:.4f}")
    for k, v in tu_khoa.items():
        log(f"[TEST tu khoa] {k:14s} F1 {v['micro']['F1-score']:.4f} (present {v['present']['F1-score']:.4f} "
            f"absent {v['absent']['F1-score']:.4f}) | NFC {v['F1_cham_NFC']:.4f} | {v['cum_moi_bai']:.2f} cum/bai")
    if dump_path:
        import pickle
        rec = [{"article_id": a, "pred_sum": ps, "ref_sum": rf, "gold_kws": g,
                **{f"pred_kws_{k}": tk_te[k][i] for k in tk_te}}
               for i, (a, ps, rf, g) in enumerate(zip(ds_te.article_ids, pred_tt, vt["ref"], gold_te))]
        pickle.dump({"model": ck, "tu_khoa_chon": tk_chon, "records": rec}, open(dump_path, "wb"))
    return kq
