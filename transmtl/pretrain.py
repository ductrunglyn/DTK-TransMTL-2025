# pretrain.py — TU tien huan luyen TransMTL_v3 tren CHINH cac bai TRAIN (21/11/2026).
#   Van la "train tu dau": khong dung mo hinh/kho ngu lieu ngoai, khong dung nhan (tom tat, tu khoa).
#   Nhiem vu: sinh cau bi che (gap-sentence generation, kieu PEGASUS) qua encoder + MMoE + decoder
#   tom tat (co che chep):
#     * Cham moi cau bang ROUGE-1 F voi phan con lai cua bai (cau "chu chot").
#     * Moi lan lay mau: chon 1–3 cau trong 5 cau diem cao nhat (ngau nhien), cau nam trong 480
#       token BPE dau; thay moi cau bang 1 token che (<sep>) trong dau vao encoder (cat 512 token).
#     * Dich = cac cau bi che noi lai theo thu tu trong bai (<sos> ... <eos>, <= 128 token), giong
#       dang tom tat. Moi epoch chon lai cau che -> nhieu cap (dau vao, dich) tu cung mot bai.
#   Val: cung nhiem vu tren 1 000 bai val (chi van ban, khong nhan) — chon checkpoint theo loss val.
#   Ket qua: trong so dung de khoi tao huan luyen da nhiem (train.py --khoi-tao-tu).
#   THEM 22/11: --ty-le-giu p: voi xac suat p, cau duoc chon GIU NGUYEN trong dau vao (khong che) -> dich nam
#   san trong bai, day mo hinh CHEP cau chu chot (GSG thuan che het lam tom tat 'tu che' nhieu: novel 3-gram 0,86
#   so voi vang 0,73). p = 0 (mac dinh) = nhu cu.
from . import paths
import argparse
import collections
import math
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from tokenizers import ByteLevelBPETokenizer
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from . import regularization as CQK
from . import config as cfg
from .preprocessing import load_fasttext_bin_embeddings, normalize_text, seed_everything
from .model import TransformerMTL

CAU = re.compile(r"(?<=[.!?…])\s+|\n+")
TU = re.compile(r"\w+", re.UNICODE)


class GapSentence(Dataset):
    def __init__(self, csv, tok, len_in=512, len_out=128, n=None, co_dinh=False, top=5, giu=0.0):
        df = pd.read_csv(csv)
        if n:
            df = df.head(n)
        self.tok, self.len_in, self.len_out, self.top, self.co_dinh = tok, len_in, len_out, top, co_dinh
        self.giu = giu
        self.sos, self.eos, self.che = (tok.token_to_id(t) for t in ("<sos>", "<eos>", "<sep>"))
        self.bai = []
        for c in df.content:
            cau = [s.strip() for s in CAU.split(normalize_text(c)) if s.strip()]
            if len(cau) < 3:
                continue
            ids = [tok.encode(("" if i == 0 else " ") + s).ids for i, s in enumerate(cau)]
            vt, dau = [], 0
            for x in ids:
                vt.append(dau); dau += len(x)
            dem = [collections.Counter(TU.findall(s.lower())) for s in cau]
            tong = sum(dem, collections.Counter())
            diem = []
            for d in dem:
                con = tong - d
                kh = sum((d & con).values())
                p = kh / max(sum(d.values()), 1); r = kh / max(sum(con.values()), 1)
                diem.append(2 * p * r / max(p + r, 1e-9))
            hop_le = [i for i in range(len(cau)) if vt[i] < len_in - 32 and 4 <= len(ids[i]) <= 80]
            if not hop_le:
                continue
            hop_le.sort(key=lambda i: -diem[i])
            self.bai.append((cau, ids, hop_le))

    def __len__(self):
        return len(self.bai)

    def __getitem__(self, i):
        cau, ids, hop_le = self.bai[i]
        rng = random.Random(i) if self.co_dinh else random
        ung = hop_le[:self.top]
        rng.shuffle(ung) if not self.co_dinh else None
        chon, dai = [], 0
        for j in ung:
            if dai + len(ids[j]) > self.len_out - 4:
                continue
            chon.append(j); dai += len(ids[j])
            if dai >= 25 or len(chon) >= 3:
                break
        chon = sorted(chon)
        giu = self.giu > 0 and rng.random() < self.giu
        src = []
        for k, x in enumerate(ids):
            src.extend([self.che] if (k in chon and not giu) else x)
            if len(src) >= self.len_in:
                break
        src = src[:self.len_in]
        tgt = [self.sos] + self.tok.encode(" ".join(cau[j] for j in chon)).ids[:self.len_out - 2] + [self.eos]
        return torch.tensor(src), torch.tensor(tgt)


def gop(batch):
    s, t = zip(*batch)
    return pad_sequence(s, batch_first=True, padding_value=0), pad_sequence(t, batch_first=True, padding_value=0)


# THEM 10/12/2026 (nguoi dung): BF16 tu dong + TF32 khi V3_BF16=1; mac dinh TAT.
BF16 = os.environ.get("V3_BF16", "0") == "1"
if BF16:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def main():
    print(f"[tien_huan_luyen] V3_BF16 (BF16 tu dong + TF32) = {BF16}", flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default=paths.SPLIT_DIR)
    ap.add_argument("--out", "--ra", dest="ra", metavar="OUT", default=os.path.join(paths.RUNS_DIR, "TienHL_GSG.pt"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--peak-lr", "--lr-dinh", dest="lr_dinh", metavar="PEAK_LR", type=float, default=5e-4)
    ap.add_argument("--warmup-steps", "--warmup-buoc", dest="warmup_buoc", metavar="WARMUP_STEPS", type=int, default=4000)
    ap.add_argument("--n-train", type=int, default=None, help="chi de chay thu")
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--keep-ratio", "--ty-le-giu", dest="ty_le_giu", metavar="KEEP_RATIO", type=float, default=0.0, help="xac suat giu nguyen cau duoc chon trong dau vao")
    ap.add_argument("--fixed-fasttext", "--sua-fasttext", dest="sua_fasttext", action="store_true", help="THEM 24/11: khoi tao nhung bang nhung_sua (token -> chu that)")
    ap.add_argument("--token-gates", "--mmoe-token", dest="mmoe_token", action="store_true", help="THEM 24/11: cong MMoE theo tung token")
    ap.add_argument("--no-mmoe", "--khong-mmoe", dest="khong_mmoe", action="store_true", help="THEM 25/11 (cat bo): khong MMoE")
    ap.add_argument("--no-synonym", "--khong-syn", dest="khong_syn", action="store_true", help="THEM 25/11 (cat bo): khong dong bo vector dong nghia")
    a = ap.parse_args()
    seed_everything(int(os.environ.get("V3_SEED", 42)))   # THEM 30/11: seed theo bien moi truong
    dev = os.environ.get("V3_DEVICE", cfg.DEVICE)
    tok = ByteLevelBPETokenizer(os.path.join(paths.TOKENIZER_DIR, "vocab.json"), os.path.join(paths.TOKENIZER_DIR, "merges.txt"))
    w2i = tok.get_vocab(); i2w = [None] * (max(w2i.values()) + 1)
    for t, i in w2i.items():
        i2w[i] = t
    t0 = time.time()
    ds_tr = GapSentence(os.path.join(a.split_dir, "train.csv"), tok, cfg.LEN_IN, cfg.LEN_OUT, n=a.n_train, giu=a.ty_le_giu)
    ds_va = GapSentence(os.path.join(a.split_dir, "val.csv"), tok, cfg.LEN_IN, cfg.LEN_OUT, n=a.n_val, co_dinh=True, giu=a.ty_le_giu)
    print(f"[GSG] bai train {len(ds_tr)} | val {len(ds_va)} | ty le giu cau {a.ty_le_giu} | dung du lieu {time.time() - t0:.0f} s", flush=True)
    s0, t0_ = ds_va[0]
    print("[GSG] vi du dich:", tok.decode(t0_.tolist()[1:-1])[:200], flush=True)
    dl_tr = DataLoader(ds_tr, batch_size=a.batch, shuffle=True, num_workers=4, collate_fn=gop, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=a.batch, shuffle=False, num_workers=2, collate_fn=gop)

    _ft = paths.FASTTEXT_PATH
    _dn = paths.SYNONYM_PATH   # THEM 12/12 (phan bien R3.10)
    if a.sua_fasttext:
        from . import embeddings as nhung_sua
        emb = nhung_sua.tao_ma_tran(w2i, _ft, cfg.D_MODEL, 0, not a.khong_syn, _dn)
    else:
        emb = load_fasttext_bin_embeddings(w2i, _ft, cfg.D_MODEL, 0, not a.khong_syn, _dn)
    print(f"[NANG CAP 24/11] sua_fasttext={a.sua_fasttext} mmoe_token={a.mmoe_token} khong_mmoe={a.khong_mmoe} khong_syn={a.khong_syn}", flush=True)
    model = TransformerMTL(num_layers=cfg.NUM_LAYER, d_model=cfg.D_MODEL, num_heads=cfg.NUM_HEADS, dff=cfg.DFF,
                           max_len_in=cfg.LEN_IN, max_len_out=cfg.LEN_OUT, dropout=cfg.DROPOUT, emb_matrix=emb,
                           word2idx=w2i, idx2word=i2w, num_key_labels=5, pad_idx=0,
                           mmoe_num_experts=cfg.MMOE_NUM_EXPERTS, mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN,
                           mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN, mmoe_dropout=cfg.MMOE_DROPOUT,
                           mmoe_use_residual=cfg.MMOE_USE_RESIDUAL, mmoe_gate_temperature=cfg.MMOE_GATE_TEMPERATURE,
                           mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE, use_mmoe=(None if a.khong_mmoe else True), use_copy=True,
                           sinh_tu_khoa=True, buoc_trong_so=True, max_len_key=64,
                           attn_dropout=0.1, bo_tu_enc=0.1, bo_tu_dec=0.1, mmoe_cong_token=a.mmoe_token).to(dev)
    ts = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ts, lr=a.lr_dinh, weight_decay=0.01)
    W = float(a.warmup_buoc)
    lich = torch.optim.lr_scheduler.LambdaLR(opt, lambda b: min((b + 1) / W, math.sqrt(W / (b + 1))))
    tot = float("inf")
    for ep in range(1, a.epochs + 1):
        t1 = time.time(); model.train(); tl, nb = 0.0, 0
        for src, tgt in dl_tr:
            src, tgt = src.to(dev), tgt.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16):   # THEM 10/12 (V3_BF16)
              out = model(inp=src, tar=tgt, task="sum", training=True)
              loss = CQK.nll_lam_muot(out["summary_log_probs"][:, :-1, :], tgt[:, 1:], 0, -100, 0.1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(ts, 1.0); opt.step(); lich.step()
            tl += float(loss); nb += 1
        model.eval(); vl, nv = 0.0, 0
        with torch.no_grad():
            for src, tgt in dl_va:
                src, tgt = src.to(dev), tgt.to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16):   # THEM 10/12 (V3_BF16)
                  out = model(inp=src, tar=tgt, task="sum", training=False)
                vl += float(CQK.nll_lam_muot(out["summary_log_probs"][:, :-1, :], tgt[:, 1:], 0, -100, 0.0)) * src.size(0)
                nv += src.size(0)
        vl /= max(nv, 1)
        luu = vl < tot
        if luu:
            tot = vl
            torch.save(model.state_dict(), a.ra)
        print(f"[GSG] epoch {ep}/{a.epochs} | train {tl / max(nb, 1):.4f} | val NLL {vl:.4f}"
              f"{' (luu)' if luu else ''} | lr {opt.param_groups[0]['lr']:.2e} | {time.time() - t1:.0f} s", flush=True)
    print(f"[GSG] XONG: val NLL tot nhat {tot:.4f} -> {a.ra}", flush=True)


if __name__ == "__main__":
    main()
