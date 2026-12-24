"""Stage 2: multi-task training of TransMTL, then scoring on the test split.

Run from the repository root:
    python -m transmtl.train --name MyRun --mmoe 1 --syn 1 [options]            # train + test
    python -m transmtl.train --name MyRun --mmoe 1 --syn 1 [options] --train-only
    python -m transmtl.train --name MyRun --mmoe 1 --syn 1 [options] --test-only

Outputs go to TRANSMTL_RUNS_DIR (default Results_Score/data_fkd): <name>.pt (EMA weights),
<name>_cau_hinh.json (architecture flags read back by the scoring scripts),
<name>_<suffix>_results.json and du_doan/<name>_<suffix>.pkl (per-article predictions).
The full recipe of the main model is in transmtl/run_pipeline.py.
"""
from . import paths
import argparse
import json
import os
import time

from . import config as cfg
from . import trainer as train_v2
from .trainer import train_model
from .tester import run_test

ap = argparse.ArgumentParser()
ap.add_argument("--name", "--ten", dest="ten", metavar="NAME", required=True)
ap.add_argument("--mmoe", type=int, required=True)
ap.add_argument("--syn", type=int, required=True)
ap.add_argument("--epochs", type=int, default=cfg.NUM_EPOCHS)
ap.add_argument("--split-dir", default=paths.SPLIT_DIR)
ap.add_argument("--out-dir", default=paths.RUNS_DIR)
ap.add_argument("--patience", "--kien-nhan", dest="kien_nhan", metavar="PATIENCE", type=int, default=15,
                help="early stopping after N epochs without a better Val Score (0 = off, run all --epochs)")
ap.add_argument("--mtl-extras", "--nang-cap13", dest="nang_cap13", action="store_true",
                help="enable --grad-balance, --class-weights and --syllable-decoding")
ap.add_argument("--grad-balance", "--can-bang-grad", dest="can_bang_grad", action="store_true", help="balance the gradient norms of the two tasks")
ap.add_argument("--class-weights", "--trong-so-lop", dest="trong_so_lop", action="store_true", help="class-weighted cross-entropy on the BIOES labels")
ap.add_argument("--syllable-decoding", "--am-tiet", dest="am_tiet", action="store_true", help="syllable-level phrase decoding; o_bias is chosen on validation")
ap.add_argument("--suffix", "--hau-to", dest="hau_to", metavar="SUFFIX", default="test_fkd", help="suffix of the result files")
ap.add_argument("--test-only", "--chi-test", dest="chi_test", action="store_true", help="skip training and score an existing checkpoint")
ap.add_argument("--train-only", dest="train_only", action="store_true", help="train and save the checkpoint, skip test scoring")
# Keyphrase decoder and training from scratch (see keyword_targets.py and scoring.py)
ap.add_argument("--generate-keywords", "--sinh-tu-khoa", dest="sinh_tu_khoa", action="store_true", help="keyphrase decoder with copying; the CRF is kept as an auxiliary loss")
ap.add_argument("--no-crf", "--khong-crf", dest="khong_crf", action="store_true", help="drop the auxiliary CRF loss")
ap.add_argument("--tie-weights", "--buoc-trong-so", dest="buoc_trong_so", action="store_true", help="tie the embedding and the output projections")
ap.add_argument("--peak-lr", "--lr-dinh", dest="lr_dinh", metavar="PEAK_LR", type=float, default=None, help="peak learning rate (enables warm-up + inverse square-root decay)")
ap.add_argument("--warmup-steps", "--warmup-buoc", dest="warmup_buoc", metavar="WARMUP_STEPS", type=int, default=4000)
ap.add_argument("--len-key", type=int, default=64)
ap.add_argument("--eval-batch", "--batch-cham", dest="batch_cham", metavar="EVAL_BATCH", type=int, default=32)
# Regularisation (see regularization.py); --regularize enables the default set
ap.add_argument("--regularize", "--chong-qua-khop", dest="chong_qua_khop", action="store_true",
                help="label smoothing 0.1, word dropout 0.1 (encoder and decoder), attention dropout 0.1, weight decay 0.01, EMA 0.999")
ap.add_argument("--label-smoothing", "--lam-muot", dest="lam_muot", metavar="LABEL_SMOOTHING", type=float, default=None)
ap.add_argument("--attn-dropout", type=float, default=None)
ap.add_argument("--word-dropout-enc", "--bo-tu-enc", dest="bo_tu_enc", metavar="WORD_DROPOUT_ENC", type=float, default=None)
ap.add_argument("--word-dropout-dec", "--bo-tu-dec", dest="bo_tu_dec", metavar="WORD_DROPOUT_DEC", type=float, default=None)
ap.add_argument("--ema", type=float, default=None)
ap.add_argument("--weight-decay", type=float, default=None)
ap.add_argument("--init-from", "--khoi-tao-tu", dest="khoi_tao_tu", metavar="INIT_FROM", default=None, help="checkpoint of the self-pretraining stage (pretrain.py)")
# Main-model options and ablations
ap.add_argument("--fixed-fasttext", "--sua-fasttext", dest="sua_fasttext", action="store_true", help="decode BPE tokens to real text before the fastText and synonym look-up")
ap.add_argument("--token-gates", "--mmoe-token", dest="mmoe_token", action="store_true", help="token-level MMoE gates (instead of article-level)")
ap.add_argument("--single-task", "--chi-tac-vu", dest="chi_tac_vu", metavar="SINGLE_TASK", choices=["sum", "key"], default=None, help="ablation: train the summary or keyphrase task only")
ap.add_argument("--no-pcgrad", "--khong-pcgrad", dest="khong_pcgrad", action="store_true", help="ablation: without gradient balancing and PCGrad")
a = ap.parse_args()
if a.nang_cap13:
    a.can_bang_grad = a.trong_so_lop = a.am_tiet = True
_mac_dinh_cqk = {"lam_muot": 0.1, "attn_dropout": 0.1, "bo_tu_enc": 0.1, "bo_tu_dec": 0.1, "ema": 0.999,
                 "weight_decay": 0.01}
for _k, _v in _mac_dinh_cqk.items():
    if getattr(a, _k) is None:
        setattr(a, _k, _v if a.chong_qua_khop else (cfg.WEIGHT_DECAY if _k == "weight_decay" else (None if _k == "ema" else 0.0)))

pretrained_vec_path = paths.FASTTEXT_PATH
synonym_path = paths.SYNONYM_PATH
os.makedirs(os.path.join(a.out_dir, "du_doan"), exist_ok=True)
ck = os.path.join(a.out_dir, f"{a.ten}.pt")
use_mmoe = True if a.mmoe else None  # None = MMoE off
use_syn = bool(a.syn)

chung = dict(pad_idx=cfg.PAD_IDX, num_layers=cfg.NUM_LAYER, d_model=cfg.D_MODEL, num_heads=cfg.NUM_HEADS,
             dff=cfg.DFF, len_in=cfg.LEN_IN, len_out=cfg.LEN_OUT, dropout=cfg.DROPOUT,
             freeze_embeddings=cfg.FREEZE_EMBEDDINGS, mmoe_num_experts=cfg.MMOE_NUM_EXPERTS,
             mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN, mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN,
             mmoe_dropout=cfg.MMOE_DROPOUT, mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
             mmoe_gate_temperature=cfg.MMOE_GATE_TEMPERATURE, mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE,
             ignore_index=cfg.IGNORE_INDEX, num_workers=cfg.NUM_WORKERS, batch_size=cfg.BATCH_SIZE,
             use_mmoe=use_mmoe, device=os.environ.get("V3_DEVICE", cfg.DEVICE), use_synonym=use_syn, synonym_path=synonym_path,
             size_vocab=cfg.SIZE_VOCAB, pretrained_vec_path=pretrained_vec_path)
print(f"[{a.ten}] MMoE={use_mmoe} Syn={use_syn} epochs={a.epochs} split={a.split_dir}", flush=True)

# Store the architecture next to the checkpoint; the scoring scripts rebuild the model from this file
_cfg_path = ck.replace(".pt", "_cau_hinh.json")
if a.chi_test and os.path.exists(_cfg_path):
    print(f"[{a.ten}] test-only: keep existing {_cfg_path}", flush=True)
else:
  json.dump({"mmoe_cong_token": a.mmoe_token, "sua_fasttext": a.sua_fasttext, "chi_tac_vu": a.chi_tac_vu,
             "mmoe": bool(a.mmoe), "syn": bool(a.syn), "khoi_tao_tu": a.khoi_tao_tu, "khong_pcgrad": a.khong_pcgrad,
             "kien_truc": {"num_layers": cfg.NUM_LAYER, "num_heads": cfg.NUM_HEADS, "dff": cfg.DFF, "dropout": cfg.DROPOUT,
                           "mmoe_num_experts": cfg.MMOE_NUM_EXPERTS, "mmoe_dropout": cfg.MMOE_DROPOUT,
                           "mmoe_gate_temperature": cfg.MMOE_GATE_TEMPERATURE},
             "entropy_lambda": cfg.MMOE_ENTROPY_LAMBDA, "seed": cfg.SEED,
             "phan_bien": {k: os.environ.get(k) for k in ("V3_SYN_ALPHA", "V3_FFN_CHIA_SE", "V3_FFN_HIDDEN", "V3_TRONG_SO_CO_DINH", "V3_BF16", "V3_SYN_PATH")}},
            open(ck.replace(".pt", "_cau_hinh.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
t_train = None
if not a.chi_test:
    t0 = time.time()
    train_model(data_path=None, save_score_path=ck, label_smoothing=cfg.LABEL_SMOOTHING,
                lr=(a.lr_dinh or cfg.LR_BASE),
                warmup_buoc=(a.warmup_buoc if a.lr_dinh else None),
                lr_trong_so=(cfg.LR_BASE * 5.0 if a.lr_dinh else None),
                sinh_tu_khoa=a.sinh_tu_khoa, buoc_trong_so=a.buoc_trong_so, kem_crf=not a.khong_crf,
                len_key=a.len_key,
                weight_decay=a.weight_decay, num_epochs=a.epochs,
                lam_muot=a.lam_muot, attn_dropout=a.attn_dropout, bo_tu_enc=a.bo_tu_enc, bo_tu_dec=a.bo_tu_dec,
                ema_decay=a.ema, khoi_tao_tu=a.khoi_tao_tu, warmup_mmoe=cfg.WARMUP_MMOE_EPOCHS,
                entropy_lambda=cfg.MMOE_ENTROPY_LAMBDA, clip_norm=cfg.CLIP_NORM, split_dir=a.split_dir,
                early_stop_patience=(a.kien_nhan or None),
                sua_fasttext=a.sua_fasttext, mmoe_cong_token=a.mmoe_token, chi_tac_vu=a.chi_tac_vu, khong_pcgrad=a.khong_pcgrad,
                can_bang_grad=a.can_bang_grad, trong_so_lop=a.trong_so_lop, giai_ma_am_tiet=a.am_tiet, **chung)
    t_train = time.time() - t0
    print(f"[{a.ten}] Training time: {t_train:.0f} s", flush=True)
    json.dump({"training_time_s": t_train, "epochs_toi_da": a.epochs, "kien_nhan_dung_som": a.kien_nhan,
               **dict(train_v2.THONG_TIN_HUAN_LUYEN)},
              open(ck.replace(".pt", "_train_info.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
if a.train_only:
    print(f"[{a.ten}] train-only: checkpoint saved to {ck}", flush=True)
    raise SystemExit(0)
if t_train is None and os.path.exists(ck.replace(".pt", "_train_info.json")):
    # test-only after a separate training run: keep the training statistics in the result file
    _ti = json.load(open(ck.replace(".pt", "_train_info.json"), encoding="utf-8"))
    t_train = _ti.get("training_time_s")
    train_v2.THONG_TIN_HUAN_LUYEN.update({k: v for k, v in _ti.items() if k not in ("training_time_s", "epochs_toi_da", "kien_nhan_dung_som")})

t1 = time.time()
if a.sinh_tu_khoa:
    from . import scoring as cham_sinh
    cham_sinh.cham(ck, chung, a.split_dir, hau_to=a.hau_to,
                   dump_path=os.path.join(a.out_dir, "du_doan", f"{a.ten}_{a.hau_to}.pkl"),
                   len_key=a.len_key, buoc_trong_so=a.buoc_trong_so, kem_crf=not a.khong_crf,
                   batch_size=a.batch_cham, log=lambda m: print(m, flush=True))
else:
  kq = run_test(ck, None, result_suffix=a.hau_to,
              dump_preds_path=os.path.join(a.out_dir, "du_doan", f"{a.ten}_{a.hau_to}.pkl"),
              split_dir=a.split_dir, giai_ma_am_tiet=a.am_tiet, chon_o_bias_val=a.am_tiet, **chung)
t_test = time.time() - t1
p = ck.replace(".pt", f"_{a.hau_to}_results.json")
d = json.load(open(p, encoding="utf-8"))
d.update({"nang_cap": {"can_bang_grad": a.can_bang_grad, "trong_so_lop": a.trong_so_lop, "am_tiet": a.am_tiet,
                       "sinh_tu_khoa": a.sinh_tu_khoa, "kem_crf": not a.khong_crf, "buoc_trong_so": a.buoc_trong_so,
                       "lr_dinh": a.lr_dinh, "warmup_buoc": (a.warmup_buoc if a.lr_dinh else None), "len_key": a.len_key,
                       "lam_muot": a.lam_muot, "attn_dropout": a.attn_dropout, "bo_tu_enc": a.bo_tu_enc,
                       "bo_tu_dec": a.bo_tu_dec, "ema": a.ema, "weight_decay": a.weight_decay,
                       "khoi_tao_tu": a.khoi_tao_tu},
          "training_time_s": t_train, "thoi_gian_test_s": t_test, "epochs_toi_da": a.epochs,
          "kien_nhan_dung_som": a.kien_nhan, **dict(train_v2.THONG_TIN_HUAN_LUYEN)})
json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"[{a.ten}] DONE -> {p}", flush=True)
