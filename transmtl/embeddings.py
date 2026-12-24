# Embedding initialisation from fastText and synonym synchronisation.
#
# Every byte-level BPE token is first decoded back to real text (GPT-2 byte map, word-start mark removed):
#   * fastText: exact match -> lower-case match -> vector generated from character n-grams;
#   * synonyms: every dictionary entry (as written, lower case, capitalised) is compared with the decoded
#     tokens; a group with at least two different tokens receives the group mean vector (alpha = 0).
#     An entry of several syllables that is not a single BPE token cannot be synchronised.
# Same signature as preprocessing.load_fasttext_bin_embeddings, which looks up the raw token strings.
import json
import os

import numpy as np


def _bang_byte():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTE = _bang_byte()


def giai_ma_token(tok):
    """Byte-level token string -> (real text, starts a word?). Invalid bytes become the replacement character."""
    try:
        s = bytearray(_BYTE[c] for c in tok).decode("utf-8", errors="replace")
    except KeyError:  # special tokens (<pad>, <sep>, ...) are not in the byte map
        return tok, False
    return s.strip(), s.startswith(" ")


def tao_ma_tran(word2idx, bin_path, d_model, pad_idx=0, use_synonym=False, synonym_path=None, log=print):
    import fasttext
    if not os.path.exists(bin_path):
        log(f"ERROR: vector file not found: '{bin_path}'"); return None
    fasttext.FastText.eprint = lambda x: None
    ft = fasttext.load_model(bin_path)
    ft_vocab = set(ft.get_words())
    M = np.zeros((len(word2idx), d_model), dtype="float32")
    dem = {"nguyen_van": 0, "chu_thuong": 0, "tu_sinh": 0, "token_dac_biet": 0}
    chu = {}
    for tok, i in word2idx.items():
        if i == pad_idx:
            continue
        w, _ = giai_ma_token(tok)
        chu[i] = w
        if tok.startswith("<") and tok.endswith(">"):
            M[i] = ft.get_word_vector(tok); dem["token_dac_biet"] += 1
        elif w in ft_vocab:
            M[i] = ft.get_word_vector(w); dem["nguyen_van"] += 1
        elif w.lower() in ft_vocab:
            M[i] = ft.get_word_vector(w.lower()); dem["chu_thuong"] += 1
        else:
            M[i] = ft.get_word_vector(w if w else tok); dem["tu_sinh"] += 1
    del ft, ft_vocab
    n = sum(dem.values())
    log(f"[EMBEDDING] fastText on decoded tokens: exact {dem['nguyen_van']} ({dem['nguyen_van'] / n:.1%}), "
        f"lower case {dem['chu_thuong']} ({dem['chu_thuong'] / n:.1%}), generated {dem['tu_sinh']} ({dem['tu_sinh'] / n:.1%}), "
        f"special {dem['token_dac_biet']}")
    so_nhom = 0
    if use_synonym:
        if not (synonym_path and os.path.exists(synonym_path)):
            log(f"WARNING: synonyms are enabled but '{synonym_path}' was not found")
        else:
            theo_chu = {}
            for i, w in chu.items():
                if w:
                    theo_chu.setdefault(w, []).append(i)
            for chinh, ds in json.load(open(synonym_path, encoding="utf-8")).items():
                ids = set()
                for w in [chinh] + list(ds):
                    w = str(w).strip().rstrip(".")
                    for v in {w, w.lower(), w.capitalize()}:
                        ids.update(theo_chu.get(v, []))
                ids = sorted(ids)
                if len(ids) > 1:  # V3_SYN_ALPHA is alpha of Eq. (2); 0 = group mean
                    _al = float(os.environ.get("V3_SYN_ALPHA", "0"))
                    M[ids] = _al * M[ids] + (1.0 - _al) * M[ids].mean(axis=0); so_nhom += 1
            log(f"[EMBEDDING] synchronised vectors of {so_nhom} synonym groups (alpha = {os.environ.get('V3_SYN_ALPHA', '0')})")
    return M
