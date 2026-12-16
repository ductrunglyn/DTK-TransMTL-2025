"""Shared pieces of the English experiment (reviewer comment R1.2).

English has no public news corpus with editor summaries AND editor keyphrases on the same article, so the
two tasks come from two standard corpora with their standard splits:
  * summarisation: CNN/DailyMail 3.0.0 (abisee/cnn_dailymail, Apache-2.0)
  * keyphrases:    KPTimes (taln-ls2n/kptimes, CC-BY-4.0; input = title + body)
Multi-task training alternates the two corpora inside every optimisation step: one CNN/DM batch feeds the
summary loss, one KPTimes batch feeds the keyphrase loss, and the usual TransMTL step (gradient balancing +
PCGrad + learned task weights) combines the two losses. No loss is computed for a missing label.

Locations (override with environment variables):
  TRANSMTL_EN_DIR   <data dir>/english      raw/, proc/, tokenizer/, gsg/, cache/
  TRANSMTL_FASTTEXT <EN_DIR>/cc.en.300.bin  (set by the scripts of this folder when unset)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # repo root
EN_DIR = os.environ.get("TRANSMTL_EN_DIR",
                        os.path.join(os.environ.get("TRANSMTL_DATA_DIR",
                                                    os.path.join(os.path.dirname(__file__), "..", "..", "data")),
                                     "english"))
EN_DIR = os.path.abspath(EN_DIR)
# every TransMTL module reads these at import time -> set them before importing transmtl
os.environ.setdefault("TRANSMTL_TOKENIZER_DIR", os.path.join(EN_DIR, "tokenizer"))
os.environ.setdefault("TRANSMTL_FASTTEXT", os.path.join(EN_DIR, "cc.en.300.bin"))
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("TRANSMTL_RUNS_DIR", os.path.join(_ROOT, "Results_Score", "english"))
os.environ.setdefault("TRANSMTL_LOGS_DIR", os.path.join(_ROOT, "logs", "english"))

import functools
import pickle
import re

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, RandomSampler

from transmtl.config import IGNORE_INDEX

PROC = os.path.join(EN_DIR, "proc")
CACHE = os.path.join(EN_DIR, "cache")
GSG_DIR = os.path.join(EN_DIR, "gsg")
SPLITS = ("train", "val", "test")
DOCS_PER_EPOCH = 19513      # one "epoch" = as many articles per task as the Vietnamese training split
N_VAL_SELECT = 5000         # fixed validation subset per corpus used for checkpoint selection


# ----------------------------------------------------------------------------------------------------------
# cached, already tokenised data (written by prepare_data.py)
# ----------------------------------------------------------------------------------------------------------
def load_cache(corpus, split):
    with open(os.path.join(CACHE, f"{corpus}_{split}.pkl"), "rb") as f:
        return pickle.load(f)


class SummaryData(Dataset):
    """CNN/DM: (source ids, summary ids = <sos> ... <eos>)."""

    def __init__(self, cache, idx=None):
        self.c = cache
        self.idx = list(range(len(cache["src"]))) if idx is None else list(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return torch.from_numpy(self.c["src"][j].astype(np.int64)), torch.from_numpy(self.c["sum"][j].astype(np.int64))


class KeyphraseData(Dataset):
    """KPTimes: (source ids, BIOES labels for the auxiliary CRF, keyphrase target ids)."""

    def __init__(self, cache, idx=None):
        self.c = cache
        self.idx = list(range(len(cache["src"]))) if idx is None else list(idx)
        self.labels = [cache["bioes"][j] for j in self.idx]   # read by the trainer for class weights

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return (torch.from_numpy(self.c["src"][j].astype(np.int64)),
                torch.from_numpy(self.c["bioes"][j].astype(np.int64)),
                torch.from_numpy(self.c["key"][j].astype(np.int64)))


def collate_sum(b):
    s, t = zip(*b)
    return pad_sequence(s, batch_first=True, padding_value=0), pad_sequence(t, batch_first=True, padding_value=0)


def collate_key(b):
    s, l, k = zip(*b)
    return (pad_sequence(s, batch_first=True, padding_value=0),
            pad_sequence(l, batch_first=True, padding_value=IGNORE_INDEX),
            pad_sequence(k, batch_first=True, padding_value=0))


def epoch_loader(ds, collate, batch_size, docs_per_epoch=DOCS_PER_EPOCH, workers=2):
    """Each epoch draws a fresh random subset of `docs_per_epoch` articles without replacement."""
    smp = RandomSampler(ds, replacement=False, num_samples=min(docs_per_epoch, len(ds)))
    return DataLoader(ds, batch_size=batch_size, sampler=smp, num_workers=workers, collate_fn=collate,
                      pin_memory=True, persistent_workers=workers > 0)


def eval_loader(ds, collate, batch_size=32):
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate)


class PairLoader:
    """Yields (summary batch, keyphrase batch); either side is None for single-task training."""

    def __init__(self, dl_sum, dl_key):
        self.dl_sum, self.dl_key = dl_sum, dl_key
        self.dataset = (dl_sum or dl_key).dataset

    def __len__(self):
        return min(len(d) for d in (self.dl_sum, self.dl_key) if d is not None)

    def __iter__(self):
        if self.dl_key is None:
            return ((b, None) for b in self.dl_sum)
        if self.dl_sum is None:
            return ((None, b) for b in self.dl_key)
        return zip(self.dl_sum, self.dl_key)


def fixed_subset(n_total, n, seed=0):
    return sorted(np.random.RandomState(seed).choice(n_total, min(n, n_total), replace=False).tolist())


# ----------------------------------------------------------------------------------------------------------
# English metrics
# ----------------------------------------------------------------------------------------------------------
_TOK = re.compile(r"[a-z0-9]+")


@functools.lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem.porter import PorterStemmer
    return PorterStemmer()


@functools.lru_cache(maxsize=2_000_000)
def _stem(w):
    return _stemmer().stem(w)


@functools.lru_cache(maxsize=2_000_000)
def norm_phrase(p):
    """Keyphrase matching key: lower case, alphanumeric tokens, Porter stem (standard KPTimes practice)."""
    return " ".join(_stem(w) for w in _TOK.findall(str(p).lower()))


def stem_tokens(text):
    return [_stem(w) for w in _TOK.findall(str(text).lower())]


def _present(key, src_tok):
    k = key.split()
    n = len(k)
    if n == 0 or n > len(src_tok):
        return False
    first = k[0]
    return any(src_tok[i] == first and src_tok[i:i + n] == k for i in range(len(src_tok) - n + 1))


def _prf(m, p, g):
    P = m / p if p else 0.0
    R = m / g if g else 0.0
    return {"Precision": P, "Recall": R, "F1-score": (2 * P * R / (P + R)) if (P + R) else 0.0}


def dedup(preds):
    out, seen = [], set()
    for x in preds:
        k = norm_phrase(x)
        if k and k not in seen:
            seen.add(k); out.append(x)
    return out


def counts(pred, gold):
    ps = {norm_phrase(x) for x in pred} - {""}
    gs = {norm_phrase(x) for x in gold} - {""}
    return len(ps & gs), len(ps), len(gs)


def micro_f1(preds, golds):
    m, p, g = np.array([counts(a, b) for a, b in zip(preds, golds)]).sum(0)
    return _prf(m, p, g)["F1-score"]


def keyphrase_scores(preds, golds, sources):
    """micro P/R/F1@M (main number, as in the Vietnamese experiments), macro F1@M and F1@5 (KPTimes literature),
    present / absent split (a phrase is present if its stemmed tokens occur contiguously in the stemmed source)."""
    mk = mp = mg = pk = pp = pg = ak = ap = ag = 0
    f1m, f15 = [], []
    for pr, gd, src in zip(preds, golds, sources):
        pr = dedup(pr)
        ps = [norm_phrase(x) for x in pr]
        gs = {norm_phrase(x) for x in gd} - {""}
        sp = set(ps)
        m = len(sp & gs)
        mk += m; mp += len(sp); mg += len(gs)
        f1m.append(_prf(m, len(sp), len(gs))["F1-score"])
        top5 = set(ps[:5])
        f15.append(_prf(len(top5 & gs), len(top5), len(gs))["F1-score"])
        st = stem_tokens(src)
        g_pre = {k for k in gs if _present(k, st)}
        p_pre = {k for k in sp if _present(k, st)}
        pk += len(p_pre & g_pre); pp += len(p_pre); pg += len(g_pre)
        ak += len((sp - p_pre) & (gs - g_pre)); ap += len(sp - p_pre); ag += len(gs - g_pre)
    return {"micro": _prf(mk, mp, mg), "macro_F1@M": float(np.mean(f1m)), "macro_F1@5": float(np.mean(f15)),
            "present": _prf(pk, pp, pg), "absent": _prf(ak, ap, ag),
            "gold_present_ratio": pg / max(mg, 1), "phrases_per_doc": mp / max(len(preds), 1)}


@functools.lru_cache(maxsize=1)
def rouge():
    from rouge_score import rouge_scorer
    return rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)


def _sent(text):
    import nltk
    return "\n".join(nltk.sent_tokenize(text))


def rouge_scores(refs, preds):
    """Mean F1 of ROUGE-1/2/L (rouge_score, Porter stemmer) and ROUGE-Lsum (sentences split by nltk).
    Returns (summary dict, per-article ROUGE-L array)."""
    sc = rouge()
    rows = [sc.score(_sent(r), _sent(p)) for r, p in zip(refs, preds)]
    out = {k: float(np.mean([x[k].fmeasure for x in rows])) for k in ("rouge1", "rouge2", "rougeL", "rougeLsum")}
    out["n"] = len(rows)
    return out, np.array([x["rougeL"].fmeasure for x in rows])


def novel_ngrams(pred, src, n):
    p = _TOK.findall(pred.lower()); s = _TOK.findall(src.lower())
    gp = {tuple(p[i:i + n]) for i in range(len(p) - n + 1)}
    if not gp:
        return 0.0
    gs = {tuple(s[i:i + n]) for i in range(len(s) - n + 1)}
    return len(gp - gs) / len(gp)
