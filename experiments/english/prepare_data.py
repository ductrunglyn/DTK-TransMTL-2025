"""R1.2 - English data: CNN/DailyMail (summaries) + KPTimes (keyphrases), standard splits.

Steps (each step is skipped when its output exists):
  1. download  raw/cnn_dailymail/*.parquet (3.0.0) and raw/kptimes/{train,dev,test}.jsonl, cc.en.300.bin
  2. proc/     one JSONL per corpus and split: article_id, content, summary | keyphrases
               CNN/DM: content = article, summary = highlights joined by spaces (" ." -> ".")
               KPTimes: content = title + newline + body ("abstract" field); keyphrases as given
  3. tokenizer/  byte-level BPE, 40 000 tokens, min frequency 3, same special tokens as the Vietnamese
               tokenizer, trained on the TRAIN splits only (articles, summaries, keyphrases)
  4. gsg/      self-pretraining text with the Vietnamese budget: 19 513 training articles (half from each
               corpus) and 1 000 validation articles; column `content` only (no labels)
  5. cache/    token ids (first 512 tokens), summary ids (<sos> ... <eos>, <= 128), BIOES labels of the
               auxiliary CRF (same labelling rule as transmtl.data_utils) and One2Seq keyphrase targets
               (transmtl.keyword_targets, <= 64 tokens)

Run from the repository root:  python experiments/english/prepare_data.py [--workers 24]
"""
import argparse
import json
import os
import random
import subprocess
import time

import common as C  # noqa: E402  (sets environment variables before transmtl is imported)
import numpy as np
import pandas as pd

from transmtl.config import LABELS, LEN_IN, LEN_OUT
from transmtl.data_utils import MultiTaskDataset
from transmtl.preprocessing import normalize_text, train_bpe_tokenizer
from transmtl import keyword_targets as KT

RAW = os.path.join(C.EN_DIR, "raw")
TOK_DIR = os.environ["TRANSMTL_TOKENIZER_DIR"]
CNN_URL = "https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/main/3.0.0/{}.parquet"
CNN_FILES = {"train": ["train-00000-of-00003", "train-00001-of-00003", "train-00002-of-00003"],
             "val": ["validation-00000-of-00001"], "test": ["test-00000-of-00001"]}
KP_URL = "https://huggingface.co/datasets/taln-ls2n/kptimes/resolve/main/{}.jsonl"
KP_FILES = {"train": "train", "val": "dev", "test": "test"}
FT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.bin.gz"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def wget(url, out):
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        log(f"download {url}")
        subprocess.run(["wget", "-q", "-O", out + ".part", url], check=True)
        os.replace(out + ".part", out)


def download():
    for files in CNN_FILES.values():
        for f in files:
            wget(CNN_URL.format(f), os.path.join(RAW, "cnn_dailymail", f + ".parquet"))
    for f in KP_FILES.values():
        wget(KP_URL.format(f), os.path.join(RAW, "kptimes", f + ".jsonl"))
    ft = os.environ["TRANSMTL_FASTTEXT"]
    if not os.path.exists(ft):
        wget(FT_URL, ft + ".gz")
        subprocess.run(["gunzip", "-k", ft + ".gz"], check=True)


def _clean_highlights(h):
    lines = [" ".join(x.split()) for x in str(h).split("\n") if x.strip()]
    lines = [x[:-2] + "." if x.endswith(" .") else x for x in lines]
    return " ".join(lines)


def build_proc():
    os.makedirs(C.PROC, exist_ok=True)
    for split, files in CNN_FILES.items():
        out = os.path.join(C.PROC, f"cnndm_{split}.jsonl")
        if os.path.exists(out):
            continue
        df = pd.concat([pd.read_parquet(os.path.join(RAW, "cnn_dailymail", f + ".parquet")) for f in files])
        n0 = len(df)
        df["content"] = df.article.map(normalize_text)
        df["summary"] = df.highlights.map(_clean_highlights).map(normalize_text)
        if split == "train":   # a few training articles are empty; validation/test are kept as released
            df = df[(df.content.str.len() > 0) & (df.summary.str.len() > 0)]
        df[["id", "content", "summary"]].rename(columns={"id": "article_id"}).to_json(out, orient="records",
                                                                                    lines=True, force_ascii=False)
        log(f"CNN/DM {split}: {len(df)} articles (released {n0})")
    for split, f in KP_FILES.items():
        out = os.path.join(C.PROC, f"kptimes_{split}.jsonl")
        if os.path.exists(out):
            continue
        rows = []
        with open(os.path.join(RAW, "kptimes", f + ".jsonl"), encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                title, body = normalize_text(d.get("title", "")), normalize_text(d.get("abstract", ""))
                rows.append({"article_id": d["id"], "content": (title + "\n" + body).strip(),
                             "keyphrases": [k.strip() for k in d.get("keyphrases", []) if k and k.strip()]})
        n0 = len(rows)
        if split == "train":
            rows = [r for r in rows if r["content"] and r["keyphrases"]]
        pd.DataFrame(rows).to_json(out, orient="records", lines=True, force_ascii=False)
        log(f"KPTimes {split}: {len(rows)} articles (released {n0})")


def read(corpus, split):
    return pd.read_json(os.path.join(C.PROC, f"{corpus}_{split}.jsonl"), lines=True, dtype={"article_id": str})


def build_tokenizer():
    if os.path.exists(os.path.join(TOK_DIR, "vocab.json")):
        return
    os.makedirs(TOK_DIR, exist_ok=True)
    corpus = os.path.join(TOK_DIR, "corpus.txt")
    with open(corpus, "w", encoding="utf-8") as f:   # same content as transmtl.preprocessing.build_corpus_from_csv
        for r in read("cnndm", "train").itertuples():
            f.write(r.content + "\n" + r.summary + "\n")
        for r in read("kptimes", "train").itertuples():
            f.write(r.content + "\n")
            for k in r.keyphrases:
                f.write(k + "\n")
    log("training BPE tokenizer (40 000, min frequency 3) on the training splits")
    train_bpe_tokenizer(corpus, TOK_DIR, vocab_size=40000, min_frequency=3)
    os.remove(corpus)


def build_gsg():
    if os.path.exists(os.path.join(C.GSG_DIR, "train.csv")):
        return
    os.makedirs(C.GSG_DIR, exist_ok=True)
    rng = random.Random(42)
    out = {}
    for split, n in (("train", C.DOCS_PER_EPOCH), ("val", 1000)):
        a, b = read("cnndm", split).content.tolist(), read("kptimes", split).content.tolist()
        x = rng.sample(a, (n + 1) // 2) + rng.sample(b, n // 2)
        rng.shuffle(x)
        pd.DataFrame({"content": x}).to_csv(os.path.join(C.GSG_DIR, f"{split}.csv"), index=False)
        out[split] = len(x)
    log(f"self-pretraining text: {out}")


_TOK = None


def _init():
    global _TOK
    from tokenizers import ByteLevelBPETokenizer
    _TOK = ByteLevelBPETokenizer(os.path.join(TOK_DIR, "vocab.json"), os.path.join(TOK_DIR, "merges.txt"))


def _enc_sum(args):
    txt, summ = args
    ids = _TOK.encode(txt).ids[:LEN_IN] or [_TOK.token_to_id("<unk>")]
    s = ([_TOK.token_to_id("<sos>")] + _TOK.encode(summ).ids + [_TOK.token_to_id("<eos>")])[:LEN_OUT]
    return np.array(ids, np.int32), np.array(s, np.int32)


def _enc_key(args):
    txt, kws = args
    e = _TOK.encode(txt)
    toks, offs = e.tokens[:LEN_IN], e.offsets[:LEN_IN]
    ids = e.ids[:LEN_IN] or [_TOK.token_to_id("<unk>")]
    lab, spans = MultiTaskDataset._keywords_to_bioes_subword(None, toks, offs, txt, kws, LABELS)
    sos, sep, eos = (_TOK.token_to_id(t) for t in ("<sos>", "<sep>", "<eos>"))
    key = KT.tao_muc_tieu(_TOK, txt, kws, sos, sep, eos, 64)
    n_present = KT.sap_xep_cum(txt, kws)[1]
    return (np.array(ids, np.int32), np.array(lab[:LEN_IN], np.int8), np.array(key, np.int32),
            sum(1 for s in spans if s), n_present, len(kws))


def build_cache(workers):
    from multiprocessing import Pool
    os.makedirs(C.CACHE, exist_ok=True)
    from tokenizers import ByteLevelBPETokenizer
    eos_id = ByteLevelBPETokenizer(os.path.join(TOK_DIR, "vocab.json"), os.path.join(TOK_DIR, "merges.txt")).token_to_id("<eos>")
    stats = {}
    with Pool(workers, initializer=_init) as pool:
        for split in C.SPLITS:
            out = os.path.join(C.CACHE, f"cnndm_{split}.pkl")
            if not os.path.exists(out):
                df = read("cnndm", split)
                r = pool.map(_enc_sum, list(zip(df.content, df.summary)), chunksize=256)
                c = {"article_id": df.article_id.tolist(), "src": [x[0] for x in r], "sum": [x[1] for x in r]}
                if split != "train":
                    c["text"], c["ref"] = df.content.tolist(), df.summary.tolist()
                pd.to_pickle(c, out)
                stats[f"cnndm_{split}"] = {"n": len(df), "src_truncated": float(np.mean([len(x) == LEN_IN for x in c["src"]])),
                                           "sum_truncated": float(np.mean([x[-1] != eos_id for x in c["sum"]]))}
                log(f"cache {out}: {stats[f'cnndm_{split}']}")
            out = os.path.join(C.CACHE, f"kptimes_{split}.pkl")
            if not os.path.exists(out):
                df = read("kptimes", split)
                r = pool.map(_enc_key, list(zip(df.content, df.keyphrases)), chunksize=256)
                c = {"article_id": df.article_id.tolist(), "src": [x[0] for x in r], "bioes": [x[1] for x in r],
                     "key": [x[2] for x in r]}
                if split != "train":
                    c["text"], c["gold"] = df.content.tolist(), df.keyphrases.tolist()
                pd.to_pickle(c, out)
                n_kw = sum(x[5] for x in r)
                stats[f"kptimes_{split}"] = {"n": len(df), "keyphrases": n_kw,
                                             "present_in_text": sum(x[4] for x in r) / max(n_kw, 1),
                                             "labelled_by_bioes_in_512_tokens": sum(x[3] for x in r) / max(n_kw, 1),
                                             "src_truncated": float(np.mean([len(x[0]) == LEN_IN for x in r]))}
                log(f"cache {out}: {stats[f'kptimes_{split}']}")
    if stats:
        p = os.path.join(C.CACHE, "stats.json")
        old = json.load(open(p)) if os.path.exists(p) else {}
        json.dump({**old, **stats}, open(p, "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()
    if not a.skip_download:
        download()
    build_proc()
    build_tokenizer()
    build_gsg()
    build_cache(a.workers)
    log("done")
