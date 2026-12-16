"""Build SEKE input files (R1.2 / R1.3 baseline).

SEKE (Martinc et al., Findings of EMNLP 2025) is a supervised token tagger: labels 0 = outside, 1 = first word of a
keyphrase, 2 = inside. Its data module reads JSON lines with "tokens", "label_tags", "kw_all" and "kw_in_paper".

  python experiments/seke/prepare_seke.py vi        Vietnamese corpus (same split as TransMTL)
  python experiments/seke/prepare_seke.py kptimes   KPTimes (English, standard split)

vi       Words = syllables of the article (lower-cased, as SEKE lower-cases English words), taken from the same
         syllable segmentation as the other Vietnamese token taggers (PhoBERT, mT5 + CRF; baseline repository,
         du_lieu.tach_am_tiet_vi_tri). Labels come from the same labelling function (du_lieu.gan_nhan_bioes:
         editor keyphrases found verbatim, longest first, no overlap), with BIOES mapped to SEKE's three labels
         (B, S -> 1; I, E -> 2; O -> 0). kw_all = all editor keyphrases; kw_in_paper = the ones that were labelled.
         Every article is cut into windows of <= 510 subword tokens (see vi()), one JSON line per window.
kptimes  SEKE's own preprocessing (seke_orig/preprocessing.tokenize_doc: title + ". " + body, NLTK tokens,
         lower-case, Porter-stemmed matching), applied to the KPTimes release used for the English experiment
         (data/english/raw/kptimes: 259 923 / 10 000 / 20 000 articles), in parallel. An "id" field is added so that
         predictions can be matched to articles.

Output: data/seke/<vi|kptimes>/{train,valid,test}.jsonl
"""
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, "seke_orig"))
OUT = os.path.join(ROOT, "data", "seke")


def _phrases(toks, labels):
    """Labelled phrases read back from SEKE labels (what the tagger is trained to find)."""
    found, cur = [], []
    for t, y in zip(toks, labels):
        if y == 1:
            if cur:
                found.append(" ".join(cur))
            cur = [t]
        elif y == 2 and cur:
            cur.append(t)
        else:
            if cur:
                found.append(" ".join(cur))
            cur = []
    if cur:
        found.append(" ".join(cur))
    return sorted(set(found))


def _windows(n_sub, labels, budget):
    """Consecutive windows of syllables with at most `budget` subword tokens each; a window never ends inside a
    labelled phrase (the cut is moved back to the phrase start), as long as the phrase fits in one window."""
    out, s = [], 0
    while s < len(n_sub):
        e, used = s, 0
        while e < len(n_sub) and used + n_sub[e] <= budget:
            used += n_sub[e]; e += 1
        e = max(e, s + 1)
        if e < len(n_sub) and labels[e] == 2:          # cut falls inside a phrase -> move it to the phrase start
            b = e
            while b > s and labels[b] != 1:
                b -= 1
            if b > s:
                e = b
        out.append((s, e))
        s = e
    return out


def vi(budget=510):
    """Long articles: SEKE (as published) truncates every document to max_length subword tokens. The multilingual
    DeBERTa tokenizer needs about 1.8 subword tokens per Vietnamese syllable, so 512 tokens would cover only the
    first ~280 syllables (gold-label ceiling on 300 test articles: F1 0.68 instead of 0.78 for the whole article).
    As for the PhoBERT tagger, every article is therefore cut into consecutive windows of at most 510 subword tokens
    (512 with the two special tokens), which SEKE reads as separate documents; predictions are merged per article
    in run_seke.py. The SEKE code is unchanged."""
    from transformers import AutoTokenizer
    from transmtl import paths
    sys.path.insert(0, paths.BASELINES_DIR)
    from du_lieu import NHAN, doc_tap, gan_nhan_bioes
    from danh_gia import normalize_phrase
    tok = AutoTokenizer.from_pretrained("microsoft/mdeberta-v3-base", add_prefix_space=True, use_fast=True)
    seke_lab = {NHAN["O"]: 0, NHAN["B"]: 1, NHAN["S"]: 1, NHAN["I"]: 2, NHAN["E"]: 2}
    os.makedirs(os.path.join(OUT, "vi"), exist_ok=True)
    for split, name in (("train", "train"), ("val", "valid"), ("test", "test")):
        docs = doc_tap(split)
        n_kw = n_in = n_win = 0
        with open(os.path.join(OUT, "vi", f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for b in docs:
                lab = gan_nhan_bioes(b["content"], b["at"], b["gold"])
                toks = [s.lower() for s, _, _ in b["at"]]
                labels = [seke_lab[int(x)] for x in lab]
                wid = tok(toks, is_split_into_words=True, add_special_tokens=False).word_ids()
                n_sub = [0] * len(toks)
                for w in wid:
                    n_sub[w] += 1
                gold = sorted({normalize_phrase(g) for g in b["gold"]} - {""})
                n_kw += len(gold); n_in += len(_phrases(toks, labels))
                for k, (s, e) in enumerate(_windows(n_sub, labels, budget)):
                    t, y = toks[s:e], labels[s:e]
                    if y and y[0] == 2:      # a phrase longer than a window: start the window as a phrase
                        y = [1] + y[1:]
                    f.write(json.dumps({"id": str(b["id"]), "window": k, "tokens": t, "label_tags": y,
                                        "kw_all": gold, "kw_in_paper": _phrases(t, y)}, ensure_ascii=False) + "\n")
                    n_win += 1
        print(f"[vi] {name}: {len(docs)} articles -> {n_win} windows, {n_kw} editor keyphrases, "
              f"{n_in} labelled phrase types", flush=True)


def _kp_one(line):
    from nltk.stem.porter import PorterStemmer
    from preprocessing import tokenize_doc
    d = json.loads(line)
    text = (d.get("title") or "") + ". " + (d.get("abstract") or "")
    j = json.loads(tokenize_doc(text, ";".join(d["keyphrases"]), PorterStemmer()))
    j["id"] = d["id"]
    return json.dumps(j, ensure_ascii=False)


def kptimes(workers=12):
    raw = os.path.join(ROOT, "data", "english", "raw", "kptimes")
    os.makedirs(os.path.join(OUT, "kptimes"), exist_ok=True)
    for split, name in (("train", "train"), ("dev", "valid"), ("test", "test")):
        lines = open(os.path.join(raw, f"{split}.jsonl"), encoding="utf-8").readlines()
        with Pool(workers) as p:
            out = p.map(_kp_one, lines, chunksize=256)
        with open(os.path.join(OUT, "kptimes", f"{name}.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        n_in = sum(len(json.loads(x)["kw_in_paper"]) for x in out)
        print(f"[kptimes] {name}: {len(out)} articles, {n_in} keyphrases found in the text (SEKE labelling)", flush=True)


if __name__ == "__main__":
    for what in sys.argv[1:] or ["vi", "kptimes"]:
        {"vi": vi, "kptimes": kptimes}[what]()
