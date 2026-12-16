"""R1.2 - English baselines, scored with the same functions as TransMTL (common.rouge_scores, common.keyphrase_scores).

Summaries, CNN/DM test (11 490 articles)
  lead3        first three sentences (nltk)
  bart-cnn     facebook/bart-large-cnn, released fine-tuned checkpoint, its own generation settings
               (beam 4, length penalty 2.0, 56-142 tokens, no repeated 3-grams), input 1 024 tokens
  pegasus-cnn  google/pegasus-cnn_dailymail, released fine-tuned checkpoint, its own generation settings
               (beam 8, length penalty 0.8, 32-128 tokens), input 1 024 tokens
Keyphrases, KPTimes test (20 000 articles)
  kbir         ml6team/keyphrase-extraction-kbir-kptimes (KBIR fine-tuned on KPTimes, extraction, present only),
               input truncated to 512 tokens, phrases ranked by score
  bart-kp      facebook/bart-base fine-tuned here One2Seq on KPTimes train (target = keyphrases joined by " ; ",
               present ones first, as for TransMTL), input 512 tokens, 2 epochs, AdamW 5e-5, batch 32, the epoch
               with the best validation F1@M (2 000 articles, greedy) is kept; test with beam 4
Both tasks
  qwen         Qwen/Qwen3-8B zero-shot, one prompt returning a summary and keyphrases as JSON (as in Vietnamese,
               R3.5): no thinking, greedy, <= 256 new tokens, first 512 words of the article; length hints from
               the training statistics. The summary is scored on CNN/DM, the keyphrases on KPTimes.

  python experiments/english/baselines_en.py lead3 bart-cnn pegasus-cnn kbir bart-kp qwen [--n N]
Outputs: Results_Score/english/baselines/<system>_results.json and <system>_pred.pkl
"""
import argparse
import json
import os
import pickle
import re
import time

import common as C  # noqa: E402
import numpy as np
import torch

from transmtl import keyword_targets as KT
from transmtl import paths

OUT = os.path.join(paths.RUNS_DIR, "baselines")
LIMIT_TRAIN = 0
DTYPE = torch.bfloat16      # --dtype; GPUs without native BF16 (e.g. RTX 2080 Ti): fp16 (fp32 for PEGASUS)
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")


def save(name, res, pred):
    res["time_s"] = res.get("time_s")
    res["dtype"] = str(DTYPE).replace("torch.", "")
    res["gpu"] = torch.cuda.get_device_name(0)
    json.dump(res, open(os.path.join(OUT, f"{name}_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    pickle.dump(pred, open(os.path.join(OUT, f"{name}_pred.pkl"), "wb"))
    print(f"[{name}] {json.dumps({k: v for k, v in res.items() if k in ('summary', 'keyphrases')}, default=str)[:600]}", flush=True)


def sum_data(n):
    c = C.load_cache("cnndm", "test")
    idx = C.fixed_subset(len(c["text"]), n) if n else list(range(len(c["text"])))
    return [c["article_id"][i] for i in idx], [c["text"][i] for i in idx], [c["ref"][i] for i in idx]


def key_data(n, split="test"):
    c = C.load_cache("kptimes", split)
    idx = C.fixed_subset(len(c["text"]), n) if n else list(range(len(c["text"])))
    return [c["article_id"][i] for i in idx], [c["text"][i] for i in idx], [c["gold"][i] for i in idx]


def score_sum(name, ids, srcs, refs, pred, extra):
    rs, rl = C.rouge_scores(refs, pred)
    rs.update({f"novel_{n}gram": float(np.mean([C.novel_ngrams(p, s, n) for p, s in zip(pred, srcs)])) for n in (1, 2, 3)})
    rs["words_per_summary"] = float(np.mean([len(p.split()) for p in pred]))
    save(name, {"summary": {"test": rs}, **extra}, {"article_id": ids, "pred": pred, "rougeL": rl})


def lead3(n):
    import nltk
    ids, srcs, refs = sum_data(n)
    score_sum("lead3", ids, srcs, refs, [" ".join(nltk.sent_tokenize(s)[:3]) for s in srcs], {"system": "Lead-3"})


@torch.no_grad()
def hf_summ(name, model_id, n, batch, fix=lambda s: s):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    ids, srcs, refs = sum_data(n)
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=DTYPE).to(dev).eval()
    order = np.argsort([-len(s) for s in srcs])
    pred = [None] * len(srcs)
    t0 = time.time()
    for i in range(0, len(srcs), batch):
        j = order[i:i + batch]
        enc = tok([srcs[k] for k in j], truncation=True, max_length=1024, padding=True, return_tensors="pt").to(dev)
        out = m.generate(**enc)   # the checkpoint's own generation_config
        for k, o in zip(j, tok.batch_decode(out, skip_special_tokens=True)):
            pred[k] = " ".join(fix(o).split())
        if i % (batch * 50) == 0:
            print(f"[{name}] {i + len(j)}/{len(srcs)} {time.time() - t0:.0f}s", flush=True)
    score_sum(name, ids, srcs, refs, pred, {"system": model_id, "generation": m.generation_config.to_dict(),
                                            "params": sum(p.numel() for p in m.parameters()), "time_s": time.time() - t0})


@torch.no_grad()
def kbir(n, batch=32):
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    mid = "ml6team/keyphrase-extraction-kbir-kptimes"
    ids, srcs, golds = key_data(n)
    tok = AutoTokenizer.from_pretrained(mid)
    m = AutoModelForTokenClassification.from_pretrained(mid, torch_dtype=torch.bfloat16).to(dev).eval()
    lab = m.config.id2label
    pred = []
    t0 = time.time()
    for i in range(0, len(srcs), batch):
        texts = srcs[i:i + batch]
        enc = tok(texts, truncation=True, max_length=512, padding=True, return_tensors="pt", return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        prob = torch.softmax(m(**{k: v.to(dev) for k, v in enc.items()}).logits.float(), -1).cpu()
        for b, txt in enumerate(texts):
            tags = [lab[int(x)] for x in prob[b].argmax(-1)]
            spans, cur = [], None
            for t, (tg, (s, e)) in enumerate(zip(tags, offs[b].tolist())):
                if e == 0:   # special / padding token
                    continue
                if tg.startswith("B"):
                    if cur: spans.append(cur)
                    cur = [s, e, [float(prob[b, t].max())]]
                elif tg.startswith("I") and cur is not None:
                    cur[1] = e; cur[2].append(float(prob[b, t].max()))
                else:
                    if cur: spans.append(cur)
                    cur = None
            if cur:
                spans.append(cur)
            ph = sorted(((txt[s:e].strip(), float(np.mean(p))) for s, e, p in spans), key=lambda x: -x[1])
            pred.append(C.dedup([p for p, _ in ph if p]))
        if i % (batch * 100) == 0:
            print(f"[kbir] {i + len(texts)}/{len(srcs)} {time.time() - t0:.0f}s", flush=True)
    ks = C.keyphrase_scores(pred, golds, srcs)
    save("kbir", {"keyphrases": {"test": ks}, "system": mid, "labels": lab, "time_s": time.time() - t0,
                  "params": sum(p.numel() for p in m.parameters())}, {"article_id": ids, "pred": pred})


def bart_kp(n, epochs=2, batch=32, lr=5e-5):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup
    mid = "facebook/bart-base"
    tok = AutoTokenizer.from_pretrained(mid)
    m = AutoModelForSeq2SeqLM.from_pretrained(mid).to(dev)
    import pandas as pd
    df = pd.read_json(os.path.join(C.PROC, "kptimes_train.jsonl"), lines=True, dtype={"article_id": str})
    tgt = [" ; ".join(KT.sap_xep_cum(t, k)[0]) for t, k in zip(df.content, df.keyphrases)]
    src = df.content.tolist()
    if LIMIT_TRAIN:   # smoke test only
        tgt, src = tgt[:LIMIT_TRAIN], src[:LIMIT_TRAIN]
    vid, vsrc, vgold = key_data(LIMIT_TRAIN or 2000, "val")
    torch.manual_seed(42)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(src) + batch - 1) // batch)
    sch = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    ck = os.path.join(OUT, "bart_kp_best")
    scaler = torch.amp.GradScaler("cuda", enabled=DTYPE == torch.float16)   # no-op for BF16 / FP32
    best, log = -1.0, []
    t0 = time.time()

    def gen(texts, beams):
        m.eval(); out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=DTYPE, enabled=DTYPE != torch.float32):
            for i in range(0, len(texts), 64):
                enc = tok(texts[i:i + 64], truncation=True, max_length=512, padding=True, return_tensors="pt").to(dev)
                g = m.generate(**enc, num_beams=beams, max_new_tokens=64, early_stopping=True)
                out += [C.dedup([x.strip() for x in s.split(";") if x.strip()]) for s in tok.batch_decode(g, skip_special_tokens=True)]
        return out

    for ep in range(1, epochs + 1):
        m.train()
        perm = np.random.RandomState(ep).permutation(len(src))
        for s in range(0, len(perm), batch):
            j = perm[s:s + batch]
            enc = tok([src[k] for k in j], truncation=True, max_length=512, padding=True, return_tensors="pt").to(dev)
            lab = tok(text_target=[tgt[k] for k in j], truncation=True, max_length=64, padding=True, return_tensors="pt").input_ids.to(dev)
            lab[lab == tok.pad_token_id] = -100
            with torch.autocast("cuda", dtype=DTYPE, enabled=DTYPE != torch.float32):
                loss = m(**enc, labels=lab).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            if (s // batch) % 1000 == 0:
                print(f"[bart-kp] epoch {ep} step {s // batch} loss {float(loss):.4f} {time.time() - t0:.0f}s", flush=True)
        f1 = C.micro_f1(gen(vsrc, 1), vgold)
        log.append({"epoch": ep, "val_F1@M_greedy": f1})
        print(f"[bart-kp] epoch {ep}: val F1@M {f1:.4f}", flush=True)
        if f1 > best:
            best = f1; m.save_pretrained(ck); tok.save_pretrained(ck)
    m = AutoModelForSeq2SeqLM.from_pretrained(ck).to(dev)
    ids, srcs, golds = key_data(n)
    pred = gen(srcs, 4)
    ks = C.keyphrase_scores(pred, golds, srcs)
    save("bart_kp", {"keyphrases": {"test": ks}, "system": "facebook/bart-base fine-tuned One2Seq on KPTimes",
                     "training": {"epochs": epochs, "batch": batch, "lr": lr, "val": log, "best_val_F1@M": best},
                     "decoding": "beam 4, <= 64 new tokens", "time_s": time.time() - t0,
                     "params": sum(p.numel() for p in m.parameters())}, {"article_id": ids, "pred": pred})


PROMPT = ("Read the English news article below and return ONLY a JSON object (no other text) with two fields:\n"
          "- \"summary\": an English summary of the article in 3-4 sentences, about {w} words, stating its main points.\n"
          "- \"keyphrases\": a list of about {k} short English keyphrases (usually 1-3 words) describing the main topics "
          "of the article.\n\nArticle:\n{doc}")


def _parse(s):
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    mm = re.search(r"\{.*\}", s, flags=re.S)
    if not mm:
        return None
    try:
        d = json.loads(mm.group(0))
        sm, kp = d.get("summary"), d.get("keyphrases")
        if not isinstance(sm, str) or not isinstance(kp, list):
            return None
        return sm.strip(), [str(x).strip() for x in kp if str(x).strip()]
    except Exception:
        return None


@torch.no_grad()
def qwen(n, batch=16, model_id="Qwen/Qwen3-8B"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import pandas as pd
    w = int(round(pd.read_json(os.path.join(C.PROC, "cnndm_train.jsonl"), lines=True).summary.str.split().str.len().mean()))
    k = int(round(pd.read_json(os.path.join(C.PROC, "kptimes_train.jsonl"), lines=True).keyphrases.str.len().mean()))
    prompt = PROMPT.replace("{w}", str(w)).replace("{k}", str(k))
    tok = AutoTokenizer.from_pretrained(model_id); tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    res = {"system": model_id, "prompt": prompt, "decoding": "greedy, no thinking, max_new_tokens=256, first 512 words"}
    preds = {}
    for corpus, data in (("summary", sum_data(n)), ("keyphrases", key_data(n))):
        ids, srcs, golds = data
        vb = [tok.apply_chat_template([{"role": "user", "content": prompt.replace("{doc}", " ".join(s.split()[:512]))}],
                                      tokenize=False, add_generation_prompt=True, enable_thinking=False) for s in srcs]
        order = np.argsort([len(x) for x in vb]); raw = [None] * len(vb)
        t0 = time.time()
        for i in range(0, len(vb), batch):
            j = order[i:i + batch]
            enc = tok([vb[x] for x in j], return_tensors="pt", padding=True).to(dev)
            g = m.generate(**enc, max_new_tokens=256, do_sample=False, temperature=None, top_p=None, top_k=None,
                           pad_token_id=tok.pad_token_id)
            for r, x in enumerate(j):
                raw[x] = tok.decode(g[r, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            if i % (batch * 20) == 0:
                print(f"[qwen {corpus}] {i + len(j)}/{len(vb)} {time.time() - t0:.0f}s", flush=True)
        pp = [_parse(x) for x in raw]
        res[f"{corpus}_format_errors"] = float(np.mean([p is None for p in pp]))
        if corpus == "summary":
            pred = [p[0] if p else "" for p in pp]
            rs, rl = C.rouge_scores(golds, pred)
            rs["words_per_summary"] = float(np.mean([len(p.split()) for p in pred]))
            res["summary"] = {"test": rs}
        else:
            pred = [C.dedup(p[1]) if p else [] for p in pp]
            res["keyphrases"] = {"test": C.keyphrase_scores(pred, golds, srcs)}
        res[f"{corpus}_time_s"] = time.time() - t0
        preds[corpus] = {"article_id": ids, "raw": raw, "pred": pred}
    save("qwen3_8b", res, preds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="+", choices=["lead3", "bart-cnn", "pegasus-cnn", "kbir", "bart-kp", "qwen"])
    ap.add_argument("--n", type=int, default=0, help="score a fixed random subset of N test articles per corpus (0 = all)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit-train", type=int, default=0, help="smoke test only: bart-kp on the first N training articles")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    a = ap.parse_args()
    LIMIT_TRAIN = a.limit_train
    DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    for s in a.systems:
        t = time.time()
        if s == "lead3":
            lead3(a.n)
        elif s == "bart-cnn":
            hf_summ("bart_large_cnn", "facebook/bart-large-cnn", a.n, a.batch)
        elif s == "pegasus-cnn":
            hf_summ("pegasus_cnn_dm", "google/pegasus-cnn_dailymail", a.n, a.batch, fix=lambda x: x.replace("<n>", " "))
        elif s == "kbir":
            kbir(a.n)
        elif s == "bart-kp":
            bart_kp(a.n)
        elif s == "qwen":
            qwen(a.n, a.batch)
        print(f"[{s}] done in {time.time() - t:.0f} s", flush=True)
