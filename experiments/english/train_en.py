"""R1.2 - stage 2 of TransMTL on English: CNN/DM (summary) + KPTimes (keyphrases).

Same recipe and hyper-parameters as the Vietnamese main model (transmtl/run_pipeline.py: --mmoe 1
--mtl-extras --patience 10 --generate-keywords --tie-weights --peak-lr 2e-4 --warmup-steps 2000 --regularize
--fixed-fasttext --token-gates), with two documented differences:
  * no synonym resource (--syn 0): no English synonym list is used, i.e. the "w/o Synonym" configuration;
  * the two tasks come from two corpora. Every step takes one CNN/DM batch (summary loss) and one KPTimes
    batch (keyphrase loss: generation NLL + auxiliary BIOES/CRF + class-weighted CE). The step itself
    (gradient balancing + PCGrad + learned task weights, EMA, LR schedule) is transmtl.trainer unchanged.
An epoch draws 19 513 random articles per corpus (the size of the Vietnamese training split), so an epoch has
the same number of steps as in Vietnamese. Checkpoint selection: S_val = 2 * ROUGE-1 + keyphrase F1 on fixed
5 000-article validation subsets of each corpus (greedy decoding, as in Vietnamese).

  python experiments/english/train_en.py --name EN_TransMTL --init-from Results_Score/english/TienHL_EN.pt
  python experiments/english/train_en.py --name EN_TransMTL_Sum --task sum --init-from ...
  python experiments/english/train_en.py --name EN_TransMTL_Key --task key --init-from ...
"""
import argparse
import json
import os
import time

import common as C  # noqa: E402  (sets environment variables before transmtl is imported)
import numpy as np
import torch
from tokenizers import ByteLevelBPETokenizer

from transmtl import config as cfg
from transmtl import keyword_targets as ST
from transmtl import paths
from transmtl import regularization as CQK
from transmtl import trainer as T
from transmtl import training_extras as NC
from transmtl.utils import (compute_entropy_regularizer, compute_key_loss_from_raw,
                            compute_summary_loss_from_logprobs, ensure_decoder_sos)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--name", required=True)
ap.add_argument("--task", choices=["both", "sum", "key"], default="both")
ap.add_argument("--init-from", default=None, help="self-pretraining checkpoint (transmtl.pretrain on data/english/gsg)")
ap.add_argument("--epochs", type=int, default=cfg.NUM_EPOCHS)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--docs-per-epoch", type=int, default=C.DOCS_PER_EPOCH)
ap.add_argument("--n-val", type=int, default=C.N_VAL_SELECT, help="validation articles per corpus for checkpoint selection")
ap.add_argument("--workers", type=int, default=2)
a = ap.parse_args()

dev = os.environ.get("V3_DEVICE", cfg.DEVICE)
out_dir = paths.RUNS_DIR
os.makedirs(out_dir, exist_ok=True)
ck = os.path.join(out_dir, f"{a.name}.pt")
chi_tac_vu = None if a.task == "both" else a.task
t0 = time.time()

tok = ByteLevelBPETokenizer(os.path.join(paths.TOKENIZER_DIR, "vocab.json"), os.path.join(paths.TOKENIZER_DIR, "merges.txt"))
w2i = tok.get_vocab()
i2w = [None] * (max(w2i.values()) + 1)
for t_, i_ in w2i.items():
    i2w[i_] = t_
PAD = cfg.PAD_IDX
B = cfg.BATCH_SIZE

c_sum = {s: C.load_cache("cnndm", s) for s in ("train", "val")} if a.task != "key" else None
c_key = {s: C.load_cache("kptimes", s) for s in ("train", "val")} if a.task != "sum" else None
ds_sum = C.SummaryData(c_sum["train"]) if c_sum else None
ds_key = C.KeyphraseData(c_key["train"]) if c_key else None
dl_train = C.PairLoader(C.epoch_loader(ds_sum, C.collate_sum, B, a.docs_per_epoch, a.workers) if ds_sum else None,
                        C.epoch_loader(ds_key, C.collate_key, B, a.docs_per_epoch, a.workers) if ds_key else None)
if c_sum:
    iv_s = C.fixed_subset(len(c_sum["val"]["src"]), a.n_val)
    dl_val_sum = C.eval_loader(C.SummaryData(c_sum["val"], iv_s), C.collate_sum)
if c_key:
    iv_k = C.fixed_subset(len(c_key["val"]["src"]), a.n_val)
    dl_val_key = C.eval_loader(C.KeyphraseData(c_key["val"], iv_k), C.collate_key)
    gold_val = [c_key["val"]["gold"][j] for j in iv_k]
print(f"[EN] task={a.task} | CNN/DM train {len(ds_sum) if ds_sum else 0} | KPTimes train {len(ds_key) if ds_key else 0} | "
      f"{a.docs_per_epoch} articles per corpus per epoch | val {a.n_val} per corpus | data {time.time() - t0:.0f} s", flush=True)

# class weights of the auxiliary CE, computed exactly as in transmtl.trainer (from the keyphrase training labels)
ts_lop = NC.tinh_trong_so_lop(ds_key.labels)[0].to(dev) if ds_key else None
LAM = 0.1   # label smoothing of both decoders (--regularize)


def tinh_loss(model, batch):
    """Same loss terms as transmtl.trainer.train_one_epoch, each task on its own corpus."""
    b_sum, b_key = batch
    zero = torch.tensor(0.0, device=dev)
    L_sum, L_key, n, gates = zero, zero, 0, None
    if b_sum is not None:
        src = b_sum[0].to(dev)
        tgt = ensure_decoder_sos(b_sum[1].to(dev), model, dev)
        out = model(inp=src, tar=tgt, labels=None, task="sum", training=True)
        L_sum = CQK.nll_lam_muot(out["summary_log_probs"][:, :-1, :], tgt[:, 1:], PAD, cfg.IGNORE_INDEX, LAM)
        n, gates = src.size(0), out.get("mmoe_gate_probs")
    if b_key is not None:
        src, lab, tk = (x.to(dev) for x in b_key)
        out = model(inp=src, tar=None, labels=lab, task="key", training=True, tar_key=tk)
        L_key = compute_key_loss_from_raw(out.get("key_nll", None), dev)
        L_key = L_key + NC.ce_trong_so(out["key_emissions"], lab, ts_lop, cfg.IGNORE_INDEX)
        L_key = L_key + CQK.nll_lam_muot(out["key_gen_log_probs"][:, :-1, :].contiguous(), tk[:, 1:], PAD,
                                         cfg.IGNORE_INDEX, LAM)
        n = n or src.size(0)
        gates = gates if gates is not None else out.get("mmoe_gate_probs")
    return L_sum, L_key, compute_entropy_regularizer(gates, cfg.MMOE_ENTROPY_LAMBDA), n


@torch.no_grad()
def ham_validate(model):
    """English counterpart of transmtl.trainer.validate: greedy decoding, ROUGE-1 and keyphrase F1."""
    model.eval()
    res = {"val_sum_loss": 0.0, "val_key_loss": 0.0, "rouge1": 0.0, "key_f1": 0.0}
    if c_sum:
        sc = C.rouge()
        r1, tot, n = [], 0.0, 0
        for src, tgt in dl_val_sum:
            src = src.to(dev)
            tgt = ensure_decoder_sos(tgt.to(dev), model, dev)
            out = model(inp=src, tar=tgt, labels=None, task="sum", training=False)
            tot += float(T._compute_summary_loss(out, tgt, PAD, cfg.IGNORE_INDEX, cfg.LABEL_SMOOTHING, dev)) * src.size(0)
            n += src.size(0)
            gen = model.greedy_decode_batch(src, max_len=model.max_len_out)
            for t_ids, g_ids in zip(tgt.cpu().tolist(), gen):
                ref = T._decode_ids_to_text(t_ids, tok, i2w, PAD, model.cls_idx, model.sep_idx)
                hyp = T._decode_ids_to_text(g_ids, tok, i2w, PAD, model.cls_idx, model.sep_idx)
                r1.append(sc.score(ref, hyp)["rouge1"].fmeasure)
        res.update(val_sum_loss=tot / max(n, 1), rouge1=float(np.mean(r1)))
    if c_key:
        preds, tot, n = [], 0.0, 0
        for src, lab, tk in dl_val_key:
            src, tk = src.to(dev), tk.to(dev)
            out = model(inp=src, tar=None, labels=None, task="key", training=False, tar_key=tk)
            lp = out["key_gen_log_probs"][:, :-1, :].contiguous()
            tot += float(compute_summary_loss_from_logprobs(lp, tk[:, 1:1 + lp.size(1)], PAD, cfg.IGNORE_INDEX)) * src.size(0)
            n += src.size(0)
            for x in model.sinh_tham_lam(src, "key"):
                preds.append(ST.tach_cum(x, tok, model.tk_sep_idx, model.sep_idx, PAD, model.cls_idx))
        res.update(val_key_loss=tot / max(n, 1), key_f1=C.micro_f1(preds, gold_val))
    res["val_score"] = (2.0 * res["rouge1"] if a.task == "sum" else res["key_f1"] if a.task == "key"
                        else 2.0 * res["rouge1"] + res["key_f1"])
    return res


class _Ref:   # what transmtl.trainer reads from the training dataset: .tokenizer and .labels (class weights)
    tokenizer = tok
    labels = ds_key.labels if ds_key else [np.zeros(1, np.int8)]


chung = dict(pad_idx=PAD, num_layers=cfg.NUM_LAYER, d_model=cfg.D_MODEL, num_heads=cfg.NUM_HEADS, dff=cfg.DFF,
             len_in=cfg.LEN_IN, len_out=cfg.LEN_OUT, dropout=cfg.DROPOUT, freeze_embeddings=cfg.FREEZE_EMBEDDINGS,
             mmoe_num_experts=cfg.MMOE_NUM_EXPERTS, mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN,
             mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN, mmoe_dropout=cfg.MMOE_DROPOUT,
             mmoe_use_residual=cfg.MMOE_USE_RESIDUAL, mmoe_gate_temperature=cfg.MMOE_GATE_TEMPERATURE,
             mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE, ignore_index=cfg.IGNORE_INDEX, num_workers=cfg.NUM_WORKERS,
             batch_size=B, use_mmoe=True, device=dev, use_synonym=False, synonym_path=paths.SYNONYM_PATH,
             size_vocab=cfg.SIZE_VOCAB, pretrained_vec_path=paths.FASTTEXT_PATH)
json.dump({"mmoe_cong_token": True, "sua_fasttext": True, "chi_tac_vu": chi_tac_vu, "mmoe": True, "syn": False,
           "khoi_tao_tu": a.init_from, "khong_pcgrad": False,
           "kien_truc": {"num_layers": cfg.NUM_LAYER, "num_heads": cfg.NUM_HEADS, "dff": cfg.DFF, "dropout": cfg.DROPOUT,
                         "mmoe_num_experts": cfg.MMOE_NUM_EXPERTS, "mmoe_dropout": cfg.MMOE_DROPOUT,
                         "mmoe_gate_temperature": cfg.MMOE_GATE_TEMPERATURE},
           "entropy_lambda": cfg.MMOE_ENTROPY_LAMBDA, "seed": cfg.SEED,
           "english": {"task": a.task, "docs_per_epoch": a.docs_per_epoch, "n_val": a.n_val,
                       "tokenizer": paths.TOKENIZER_DIR, "fasttext": paths.FASTTEXT_PATH,
                       "V3_BF16": os.environ.get("V3_BF16")}},
          open(ck.replace(".pt", "_cau_hinh.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

t1 = time.time()
T.train_model(
    data_path=None, save_score_path=ck, label_smoothing=cfg.LABEL_SMOOTHING,
    lr=2e-4, warmup_buoc=2000, lr_trong_so=cfg.LR_BASE * 5.0,
    sinh_tu_khoa=True, buoc_trong_so=True, kem_crf=True, len_key=64,
    weight_decay=0.01, num_epochs=a.epochs,
    lam_muot=LAM, attn_dropout=0.1, bo_tu_enc=0.1, bo_tu_dec=0.1, ema_decay=0.999,
    khoi_tao_tu=a.init_from, warmup_mmoe=cfg.WARMUP_MMOE_EPOCHS, entropy_lambda=cfg.MMOE_ENTROPY_LAMBDA,
    clip_norm=cfg.CLIP_NORM, split_dir=None, early_stop_patience=(a.patience or None),
    sua_fasttext=True, mmoe_cong_token=True, chi_tac_vu=chi_tac_vu, khong_pcgrad=False,
    can_bang_grad=True, trong_so_lop=True, giai_ma_am_tiet=True,
    du_lieu_ngoai={"train_loader": dl_train, "vocab_size": len(i2w), "pad_idx": PAD, "word2idx": w2i,
                   "idx2word": i2w, "ds": _Ref, "mo_ta": f"English {a.task}: CNN/DM + KPTimes"},
    ham_validate=ham_validate, tinh_loss=tinh_loss, **chung)
t_train = time.time() - t1
json.dump({"training_time_s": t_train, "epochs_toi_da": a.epochs, "kien_nhan_dung_som": a.patience,
           **dict(T.THONG_TIN_HUAN_LUYEN)},
          open(ck.replace(".pt", "_train_info.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"[{a.name}] training time {t_train:.0f} s -> {ck}", flush=True)
