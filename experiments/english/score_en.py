"""R1.2 - test scoring of an English TransMTL checkpoint (same decoding selection as the Vietnamese pipeline).

Summary (CNN/DM): the decoding grid of transmtl/select_summary_decoding.py (greedy; beam 2/4/6 x 3-gram
  blocking 0/3 x minimum length 0/24/30) is searched on 1 000 fixed validation articles (ROUGE-L); the test
  split is decoded once with the chosen setting. Test ROUGE uses the released references.
Keyphrases (KPTimes): keyphrase voting of transmtl/keyword_voting.py (beam 4 and 8; uniform / score / sum
  weighting, temperature, threshold, keep-first) is selected on the full validation split (micro F1 with
  stemmed matching) and applied once to the test split (20 000 articles: NYTimes + JPTimes).
Combined = (ROUGE-L on CNN/DM + micro F1@M on KPTimes) / 2.

  python experiments/english/score_en.py --name EN_TransMTL
Outputs: Results_Score/english/<name>_test_en_results.json and du_doan/<name>_test_en.pkl
"""
import argparse
import json
import os
import pickle
import time

import common as C  # noqa: E402
import numpy as np
import torch
from tokenizers import ByteLevelBPETokenizer
from torch.utils.data import DataLoader

from transmtl import config as cfg
from transmtl import keyword_targets as ST
from transmtl import paths
from transmtl.model import TransformerMTL
from transmtl.trainer import _decode_ids_to_text
from transmtl.utils import ensure_decoder_sos, load_checkpoint_state

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--name", required=True)
ap.add_argument("--n-val-sum", type=int, default=1000)
ap.add_argument("--beams", default="4,8")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--limit-test", type=int, default=None, help="smoke test only: score the first N test articles")
ap.add_argument("--limit-val-key", type=int, default=None, help="smoke test only: first N KPTimes validation articles")
a = ap.parse_args()

dev = os.environ.get("V3_DEVICE", cfg.DEVICE)
R = paths.RUNS_DIR
DD = os.path.join(R, "du_doan")
os.makedirs(DD, exist_ok=True)
ck = os.path.join(R, f"{a.name}.pt")
ch = json.load(open(ck.replace(".pt", "_cau_hinh.json"), encoding="utf-8"))
task = ch.get("english", {}).get("task", "both")
t0 = time.time()

tok = ByteLevelBPETokenizer(os.path.join(paths.TOKENIZER_DIR, "vocab.json"), os.path.join(paths.TOKENIZER_DIR, "merges.txt"))
w2i = tok.get_vocab()
i2w = [None] * (max(w2i.values()) + 1)
for t_, i_ in w2i.items():
    i2w[i_] = t_
PAD = cfg.PAD_IDX
kt = ch.get("kien_truc", {})
st = {k: v for k, v in load_checkpoint_state(ck, dev).items() if k != "weight_logits"}
model = TransformerMTL(
    num_layers=kt.get("num_layers", cfg.NUM_LAYER), d_model=cfg.D_MODEL, num_heads=kt.get("num_heads", cfg.NUM_HEADS),
    dff=kt.get("dff", cfg.DFF), max_len_in=cfg.LEN_IN, max_len_out=cfg.LEN_OUT, dropout=kt.get("dropout", cfg.DROPOUT),
    word2idx=w2i, idx2word=i2w, num_key_labels=5, pad_idx=PAD,
    mmoe_num_experts=kt.get("mmoe_num_experts", cfg.MMOE_NUM_EXPERTS), mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN,
    mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN, mmoe_dropout=kt.get("mmoe_dropout", cfg.MMOE_DROPOUT),
    mmoe_use_residual=cfg.MMOE_USE_RESIDUAL, mmoe_gate_temperature=kt.get("mmoe_gate_temperature", cfg.MMOE_GATE_TEMPERATURE),
    mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE, use_mmoe=(True if any(k.startswith("mmoe.") for k in st) else None),
    use_copy=True, sinh_tu_khoa=True, buoc_trong_so=True, max_len_key=64,
    mmoe_cong_token=bool(ch.get("mmoe_cong_token"))).to(dev)
model.load_state_dict(st, strict=True)
model.eval()
dec = lambda ids: _decode_ids_to_text(ids, tok, i2w, PAD, model.cls_idx, model.sep_idx)
cut = (lambda x: x[:a.limit_test]) if a.limit_test else (lambda x: x)
kq = {"checkpoint": ck, "task": task}

# ------------------------------------------------------------------ summary
GRID = [("greedy", 1, 0, 0)] + [(f"beam{k}_block{b}_min{m}", k, b, m) for k in (2, 4, 6) for b in (0, 3) for m in (0, 24, 30)]


@torch.no_grad()
def decode_sum(loader, configs):
    ref, out = [], {c[0]: [] for c in configs}
    for src, tgt in loader:
        src = src.to(dev)
        tgt = ensure_decoder_sos(tgt.to(dev), model, dev)
        ref.extend(dec(t) for t in tgt.cpu().tolist())
        for name, k, b, m in configs:
            ids = (model.sinh_tham_lam(src, "sum") if name == "greedy"
                   else model.sinh_beam(src, "sum", beam=k, lp=1.0, ngram_block=b, min_len=m))
            out[name].extend(dec(x) for x in ids)
    return ref, out


if task in ("both", "sum"):
    cv, ct = C.load_cache("cnndm", "val"), C.load_cache("cnndm", "test")
    iv = C.fixed_subset(len(cv["src"]), a.n_val_sum)
    ref_v, out_v = decode_sum(C.eval_loader(C.SummaryData(cv, iv), C.collate_sum, a.batch), GRID)
    sc = C.rouge()
    table = {n: float(np.mean([sc.score(r, p)["rougeL"].fmeasure for r, p in zip(ref_v, out_v[n])])) for n, *_ in GRID}
    best = max(table, key=table.get)
    for n in table:
        print(f"[VAL summary {len(iv)}] {n:20s} R-L {table[n]:.4f}", flush=True)
    print(f"[VAL] summary decoding: {best}", flush=True)
    it = cut(list(range(len(ct["src"]))))
    _, out_t = decode_sum(C.eval_loader(C.SummaryData(ct, it), C.collate_sum, a.batch), [c for c in GRID if c[0] == best])
    pred = out_t[best]
    refs, srcs = [ct["ref"][j] for j in it], [ct["text"][j] for j in it]
    rs, rl_doc = C.rouge_scores(refs, pred)
    rs.update({f"novel_{n}gram": float(np.mean([C.novel_ngrams(p, s, n) for p, s in zip(pred, srcs)])) for n in (1, 2, 3)})
    rs["words_per_summary"] = float(np.mean([len(p.split()) for p in pred]))
    rs["ref_words_per_summary"] = float(np.mean([len(r.split()) for r in refs]))
    kq["summary"] = {"test": rs, "decoding": best, "val_R-L": table}
    print(f"[TEST CNN/DM] R-1 {rs['rouge1']:.4f} R-2 {rs['rouge2']:.4f} R-L {rs['rougeL']:.4f} R-Lsum {rs['rougeLsum']:.4f}", flush=True)
    pickle.dump({"article_id": [ct["article_id"][j] for j in it], "pred": pred, "ref": refs, "rougeL": rl_doc},
                open(os.path.join(DD, f"{a.name}_test_en_sum.pkl"), "wb"))

# ------------------------------------------------------------------ keyphrases (voting, as transmtl/keyword_voting.py)
T_GRID = {"deu": [1.0], "diem": [0.05, 0.1, 0.2, 0.5], "tong": [0.5, 1.0, 2.0, 4.0]}
TAU_GRID = [round(x, 2) for x in np.arange(0.05, 1.0, 0.05)]


def vote(hs, how, T, tau, keep_first):
    if not hs:
        return []
    if how == "deu":
        w = np.full(len(hs), 1.0 / len(hs))
    else:
        x = np.array([h[0] if how == "diem" else h[1] for h in hs], dtype=float) / T
        w = np.exp(x - x.max()); w /= w.sum()
    score, form, order = {}, {}, []
    for wi, (_, _, cums) in zip(w, hs):
        seen = set()
        for c in cums:
            k = c.lower().strip()
            if not k or k in seen:
                continue
            seen.add(k)
            if k not in score:
                score[k] = 0.0; form[k] = c; order.append(k)
            score[k] += wi
    first = {c.lower().strip() for c in hs[0][2]}
    return [form[k] for k in order if score[k] >= tau - 1e-12 or (keep_first and k in first)]


@torch.no_grad()
def hypotheses(split, K, idx):
    p = os.path.join(DD, f"{a.name}_beamkey_K{K}_{split}{'_lim' + str(a.limit_test) if (a.limit_test and split == 'test') else ''}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    c = ckey[split]
    hs, greedy = [], []
    for src, _, _ in C.eval_loader(C.KeyphraseData(c, idx), C.collate_key, a.batch):
        src = src.to(dev)
        for cand in model.sinh_beam(src, "key", beam=K, lp=1.0, ngram_block=0, tat_ca=True, tra_diem=True):
            hs.append([(d, t, ST.tach_cum(ids, tok, model.tk_sep_idx, model.sep_idx, PAD, model.cls_idx)) for d, t, ids in cand])
        if K == beams[0]:
            greedy.extend(ST.tach_cum(x, tok, model.tk_sep_idx, model.sep_idx, PAD, model.cls_idx)
                          for x in model.sinh_tham_lam(src, "key"))
    r = {"hs": hs, "greedy": greedy}
    pickle.dump(r, open(p, "wb"))
    return r


if task in ("both", "key"):
    ckey = {"val": C.load_cache("kptimes", "val"), "test": C.load_cache("kptimes", "test")}
    beams = [int(x) for x in a.beams.split(",")]
    iv = list(range(len(ckey["val"]["src"])))[:a.limit_val_key]
    it = cut(list(range(len(ckey["test"]["src"]))))
    gold_v = [ckey["val"]["gold"][j] for j in iv]
    rows = []
    for K in beams:
        hv = hypotheses("val", K, iv)["hs"]
        f_first = C.micro_f1([h[0][2] if h else [] for h in hv], gold_v)
        rows.append({"K": K, "how": "first", "T": None, "tau": None, "keep_first": True, "F1": f_first})
        for how, Ts in T_GRID.items():
            for T in Ts:
                for keep in (False, True):
                    for tau in TAU_GRID:
                        rows.append({"K": K, "how": how, "T": T, "tau": tau, "keep_first": keep,
                                     "F1": C.micro_f1([vote(h, how, T, tau, keep) for h in hv], gold_v)})
        print(f"[VAL keyphrases] K={K}: first hypothesis F1 {f_first:.4f}, best voting "
              f"{max(r['F1'] for r in rows if r['K'] == K):.4f}", flush=True)
    best = max(rows, key=lambda r: r["F1"])
    print(f"[VAL] keyphrase voting: {best}", flush=True)
    ht = hypotheses("test", best["K"], it)
    gold_t, src_t = [ckey["test"]["gold"][j] for j in it], [ckey["test"]["text"][j] for j in it]
    pred = ([h[0][2] if h else [] for h in ht["hs"]] if best["how"] == "first"
            else [vote(h, best["how"], best["T"], best["tau"], best["keep_first"]) for h in ht["hs"]])
    ks = C.keyphrase_scores(pred, gold_t, src_t)
    first = C.keyphrase_scores([h[0][2] if h else [] for h in ht["hs"]], gold_t, src_t)
    ids_t = [ckey["test"]["article_id"][j] for j in it]
    nyt = [i for i, x in enumerate(ids_t) if str(x).startswith("ny")]
    ks_nyt = C.keyphrase_scores([pred[i] for i in nyt], [gold_t[i] for i in nyt], [src_t[i] for i in nyt]) if nyt else None
    kq["keyphrases"] = {"test": ks, "test_first_hypothesis": first, "test_NYTimes_only": ks_nyt, "voting": best,
                        "val_top20": sorted(rows, key=lambda r: -r["F1"])[:20]}
    if ht["greedy"]:
        kq["keyphrases"]["test_greedy"] = C.keyphrase_scores(ht["greedy"], gold_t, src_t)
    print(f"[TEST KPTimes] F1@M micro {ks['micro']['F1-score']:.4f} (P {ks['micro']['Precision']:.4f} R {ks['micro']['Recall']:.4f}) | "
          f"macro F1@M {ks['macro_F1@M']:.4f} F1@5 {ks['macro_F1@5']:.4f} | present {ks['present']['F1-score']:.4f} "
          f"absent {ks['absent']['F1-score']:.4f} | first hypothesis {first['micro']['F1-score']:.4f}", flush=True)
    pickle.dump({"article_id": ids_t, "pred": pred, "gold": gold_t}, open(os.path.join(DD, f"{a.name}_test_en_key.pkl"), "wb"))

if "summary" in kq and "keyphrases" in kq:
    kq["Combined"] = (kq["summary"]["test"]["rougeL"] + kq["keyphrases"]["test"]["micro"]["F1-score"]) / 2
    print(f"[TEST] Combined {kq['Combined']:.4f}", flush=True)
kq["scoring_time_s"] = time.time() - t0
if a.limit_test:
    kq["limit_test"] = a.limit_test
p = ck.replace(".pt", "_test_en_results.json" if not a.limit_test else f"_test_en_lim{a.limit_test}_results.json")
json.dump(kq, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"done -> {p} ({kq['scoring_time_s']:.0f} s)", flush=True)
