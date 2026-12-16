"""Train and test SEKE (Martinc et al., Findings of EMNLP 2025) - R1.3 (closest method with experts) and R1.2.

The published model and training recipe (seke_orig/, see PATCHES.md): DeBERTa-v3 encoder with LoRA, a noisy
top-2-of-4 mixture of experts and a BiLSTM head, token tagging, lr 2e-4, batch 8, at most 20 epochs, early stopping
on validation F1@10 (patience 5, min delta 0.005), the checkpoint with the best validation F1@10 is tested.

  --lang vi                 Vietnamese, backbone microsoft/mdeberta-v3-base (multilingual DeBERTa-v3; the
                            original English DeBERTa-v3 has no Vietnamese vocabulary), 512 subword tokens (the
                            longest the backbone takes); articles are read whole as consecutive windows of <= 510
                            tokens (prepare_seke.py), like the PhoBERT tagger, and the phrases predicted in the
                            windows of an article are merged (first occurrence order); train / validation / test =
                            the TransMTL split.
  --lang en --stage 1       KPTimes, backbone microsoft/deberta-v3-base, 256 tokens (as published): trained on
                            KPTimes-train, selected on KPTimes-valid = the same protocol as the other English
                            baselines.
  --lang en --stage 2       the published two-stage recipe: the stage-1 model is fine-tuned again on KPTimes-valid
                            (SEKE's own 80/20 split of it) and tested.

Speed: BF16 mixed precision + TF32 (published: FP16 mixed), single-device strategy, non-deterministic kernels.

Scoring: SEKE writes its predicted phrases (at most 10, present phrases only); they are scored
  vi  with the Vietnamese baseline scorer (danh_gia.cham_tu_khoa: exact match after normalisation, micro P/R/F1
      over ALL editor keyphrases, present / absent split), written like every Vietnamese baseline to
      <baselines>/ket_qua/tu_khoa_SEKE_mDeBERTa_S<seed>/ (test_results.json, du_doan.pkl);
  en  with the English scorer (common.keyphrase_scores: Porter-stemmed exact match, micro F1@M over all gold
      keyphrases, present / absent), all 20 000 test articles and NYT / JPTimes separately, written to
      Results_Score/english/baselines/seke_stage<k>_{results.json,pred.pkl}.
  SEKE's own metric (F1@5 / F1@10 against the gold keyphrases that occur in the text only, documents without such
  keyphrases dropped) is also stored, to compare with the published numbers.
"""
import argparse
import copy
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, "seke_orig"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from lightning import Callback, Trainer, seed_everything  # noqa: E402
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from config import TrainConfig  # noqa: E402  (seke_orig/config.py)
from eval import eval as seke_eval  # noqa: E402
from kw_model import TransformerModule  # noqa: E402
from preprocessing import TokenClassificationDataModule  # noqa: E402

DATA = os.path.join(ROOT, "data", "seke")
RUNS = os.path.join(ROOT, "Results_Score", "seke")


class EpochLog(Callback):
    def __init__(self):
        self.t0 = time.time()
        self.hist = []

    def on_train_epoch_end(self, trainer, pl_module):   # Lightning 2: runs after this epoch's validation
        m = {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith(("Val_", "valid_loss_epoch", "train_loss_epoch"))}
        m.update(epoch=trainer.current_epoch, t=time.time() - self.t0)
        self.hist.append(m)
        print(f"[epoch {trainer.current_epoch}] " + " | ".join(f"{k} {v:.4f}" for k, v in m.items() if k != "epoch"), flush=True)


def limited(path, n, tmp):
    """Smoke test only: first n lines of a file."""
    if not n:
        return path
    out = os.path.join(tmp, os.path.basename(path))
    with open(path, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
        for i, line in enumerate(f):
            if i >= n:
                break
            g.write(line)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["vi", "en"], required=True)
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use the first N articles of every file")
    ap.add_argument("--max-epochs", type=int, default=None, help="smoke test only")
    ap.add_argument("--batch-size", type=int, default=None, help="smoke test only")
    ap.add_argument("--out", default=None, help="smoke test: write everything under this directory")
    a = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if a.lang == "vi":
        name = f"SEKE_vi_S{a.seed}"
        backbone, max_len, d = "microsoft/mdeberta-v3-base", a.max_length or 512, os.path.join(DATA, "vi")
    else:
        name = f"SEKE_kptimes_stage{a.stage}_S{a.seed}"
        backbone, max_len, d = "microsoft/deberta-v3-base", a.max_length or 256, os.path.join(DATA, "kptimes")
    runs = a.out or RUNS
    run_dir = os.path.join(runs, name)
    os.makedirs(run_dir, exist_ok=True)
    tr, va, te = (limited(os.path.join(d, f"{s}.jsonl"), a.limit, run_dir) for s in ("train", "valid", "test"))

    cfg = copy.deepcopy(TrainConfig)
    cfg.update(seed=a.seed, pretrained_model=backbone, max_length=max_len, moe=True, rnn=True,
               model_checkpoint_dir=run_dir, results_path=os.path.join(run_dir, "test_predictions.tsv"))
    if a.max_epochs:
        cfg["max_epochs"] = a.max_epochs
    if a.batch_size:
        cfg["batch_size"] = a.batch_size
    seed_everything(a.seed, workers=True)

    pretrained = ""
    if a.lang == "en" and a.stage == 2:
        info1 = json.load(open(os.path.join(runs, f"SEKE_kptimes_stage1_S{a.seed}", "run_info.json")))
        pretrained = info1["best_checkpoint"]
        model = TransformerModule.load_from_checkpoint(checkpoint_path=pretrained, config=cfg)
        tr = ""   # SEKE: no train file -> its data module trains on 80 % of the validation file, selects on 20 %
    else:
        model = TransformerModule(config=cfg)
    n_par = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    tok = AutoTokenizer.from_pretrained(backbone, add_prefix_space=True, use_fast=True)
    dm = TokenClassificationDataModule(max_length=max_len, batch_size=cfg["batch_size"], preprocessing_num_workers=a.workers,
                                       tokenizer=tok, train_path=tr, valid_path=va, test_path=te)
    ck = ModelCheckpoint(dirpath=run_dir, filename="{epoch}-{Val_f1_10:.4f}", monitor="Val_f1_10", mode="max",
                         save_top_k=1, verbose=True)
    log = EpochLog()
    trainer = Trainer(callbacks=[EarlyStopping(monitor="Val_f1_10", min_delta=cfg["min_delta"], patience=cfg["patience"],
                                               verbose=True, mode="max"), ck, log],
                      default_root_dir=run_dir, max_epochs=cfg["max_epochs"], precision="bf16-mixed", accelerator="gpu",
                      devices=1, deterministic=False, enable_progress_bar=False, log_every_n_steps=200)
    print(f"[{name}] backbone {backbone} | max length {max_len} | parameters {n_par:,} (trainable {n_train:,}) | "
          f"train {tr or '80 % of ' + va} | init {pretrained or backbone}", flush=True)
    t0 = time.time()
    trainer.fit(model=model, datamodule=dm)
    t_train = time.time() - t0
    best = ck.best_model_path
    print(f"[{name}] training {t_train:.0f} s, best {best} ({float(ck.best_model_score):.4f})", flush=True)

    tester = Trainer(precision="bf16-mixed", accelerator="gpu", devices=1, logger=False, enable_progress_bar=False,
                     default_root_dir=run_dir)
    t1 = time.time()
    own = tester.test(model=model, datamodule=dm, ckpt_path=best)[0]
    t_test = time.time() - t1

    df = pd.read_csv(cfg["results_path"], sep="\t", keep_default_na=False)
    preds = [[p for p in s.split(";") if p] for s in df["preds"]]
    trues = [[p for p in s.split(";") if p] for s in df["true"]]
    ids = [json.loads(line)["id"] for line in open(te, encoding="utf-8")]
    assert len(ids) == len(preds), (len(ids), len(preds))
    info = {"system": "SEKE (Martinc et al. 2025), DeBERTa MoE BiLSTM", "name": name, "backbone": backbone,
            "max_length": max_len, "seed": a.seed, "stage": a.stage if a.lang == "en" else None,
            "init": pretrained or backbone, "parameters": n_par, "trainable_parameters": n_train,
            "hyper_parameters": {k: cfg[k] for k in ("lr", "batch_size", "max_epochs", "patience", "min_delta",
                                                     "num_experts", "top_k")},
            "precision": "bf16-mixed + TF32", "best_checkpoint": best, "best_val_F1@10": float(ck.best_model_score),
            "best_epoch": int(os.path.basename(best).split("-")[0].split("=")[1]), "epochs_run": trainer.current_epoch,
            "history": log.hist, "training_time_s": t_train, "test_time_s": t_test, "gpu": torch.cuda.get_device_name(0),
            "seke_protocol_test_all": {k: float(v) for k, v in own.items()}}
    json.dump(info, open(os.path.join(run_dir, "run_info.json"), "w"), ensure_ascii=False, indent=2)
    if a.limit:
        print(json.dumps({k: v for k, v in info.items() if k != "history"}, ensure_ascii=False, default=str)[:1500])

    if a.lang == "vi":
        from transmtl import paths
        sys.path.insert(0, paths.BASELINES_DIR)
        import cau_hinh as bcfg
        from danh_gia import cham_tu_khoa, ghi_ket_qua
        from du_lieu import doc_tap
        merged = {}
        for i, p in zip(ids, preds):        # windows -> article (phrases in order of first occurrence)
            seen = merged.setdefault(i, [])
            seen.extend(x for x in p if x not in seen)
        test = doc_tap("test")
        if a.limit:
            test = [b for b in test if str(b["id"]) in merged]
        # an article with no windows (empty syllable list in the shared cache) is scored with no predictions
        preds = [merged.get(str(b["id"]), []) for b in test]
        art = [str(b["id"]) for b in test]
        info["test_articles_without_windows"] = [i for i in art if i not in merged]
        info["test_windows"] = len(ids)
        kq = cham_tu_khoa(preds, [b["gold"] for b in test], [b["content"] for b in test])
        kq.update({k: info[k] for k in ("system", "backbone", "max_length", "seed", "parameters", "trainable_parameters",
                                        "hyper_parameters", "precision", "best_epoch", "best_val_F1@10", "epochs_run",
                                        "training_time_s", "history", "seke_protocol_test_all")})
        kq.update({"thoi_gian_suy_luan_test_s": t_test, "suy_luan_s_moi_bai": t_test / len(art), "test_windows": len(ids)})
        out_name = f"tu_khoa_SEKE_mDeBERTa_S{a.seed}"
        if a.limit or a.out:
            bcfg.KET_QUA = os.path.join(run_dir, "ket_qua")
        ghi_ket_qua(out_name, kq, [{"id": b["id"], "pred": p, "gold": b["gold"]} for b, p in zip(test, preds)])
        print(f"[{name}] F1 {kq['F1-score']:.4f} (P {kq['Precision']:.4f}, R {kq['Recall']:.4f}) | present "
              f"{kq['present_F1']:.4f} | absent {kq['absent_F1']:.4f} | phrases/article {kq['so_cum_du_doan_TB']:.2f}", flush=True)
    else:
        sys.path.insert(0, os.path.join(ROOT, "experiments", "english"))
        import common as C
        kt = C.load_cache("kptimes", "test")
        pos = {i: k for k, i in enumerate(kt["article_id"])}
        order = [pos[i] for i in ids]
        golds, srcs = [kt["gold"][k] for k in order], [kt["text"][k] for k in order]
        res = {"all": C.keyphrase_scores(preds, golds, srcs)}
        for sub in ("ny", "jp"):
            ix = [k for k, i in enumerate(ids) if i.startswith(sub)]
            res[{"ny": "NYT", "jp": "JPTimes"}[sub]] = C.keyphrase_scores([preds[k] for k in ix], [golds[k] for k in ix], [srcs[k] for k in ix])
            r = seke_eval([preds[k] for k in ix], [trues[k] for k in ix])
            res[{"ny": "NYT", "jp": "JPTimes"}[sub] + "_seke_protocol"] = {"F1@5": r[8], "F1@10": r[11], "F1@M": r[17]}
        out = os.path.join(a.out or os.path.join(ROOT, "Results_Score", "english"), "baselines")
        os.makedirs(out, exist_ok=True)
        json.dump({"keyphrases": {"test": res["all"], **{k: v for k, v in res.items() if k != "all"}}, **info},
                  open(os.path.join(out, f"seke_stage{a.stage}_results.json"), "w"), ensure_ascii=False, indent=2)
        pickle.dump({"article_id": ids, "pred": preds}, open(os.path.join(out, f"seke_stage{a.stage}_pred.pkl"), "wb"))
        print(f"[{name}] micro F1@M all {res['all']['micro']['F1-score']:.4f} | NYT {res['NYT']['micro']['F1-score']:.4f} "
              f"| JPTimes {res['JPTimes']['micro']['F1-score']:.4f} | SEKE protocol NYT F1@5 {res['NYT_seke_protocol']['F1@5']} "
              f"F1@10 {res['NYT_seke_protocol']['F1@10']}", flush=True)


if __name__ == "__main__":
    main()
