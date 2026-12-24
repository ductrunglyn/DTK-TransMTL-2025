# Targets of the keyphrase decoder and conversion of generated ids back to phrases.
#
# Target sequence (One2Seq): <sos> phrase_1 <sep> phrase_2 <sep> ... phrase_n <eos>
#   * Phrases present in the article come first, by position of first occurrence, written exactly as in the
#     article (including case), so that the copy mechanism can copy them.
#   * Absent phrases follow in the original order of cleaned_keywords.
#   * Every phrase is encoded with a leading space, so its BPE tokens match those inside a sentence.
#   * Gold phrases keep their original Unicode form. About 7 % are in decomposed form (NFD) and the
#     metric (normalize_phrase) does not normalise Unicode; NFC is used only to locate phrases.
import re

from .preprocessing import normalize_text

_W = re.compile(r"\w", flags=re.UNICODE)
DAU_CAU = " \"'“”‘’(),.:;!?—-[]{}<>…"


def _chuan(s):
    return " ".join(normalize_text(s).split())


def _goc(s):
    return " ".join(str(s).split())


def _vi_tri_dau(txt_thuong, cum_thuong):
    """Character position of the first full occurrence (syllable boundaries) of the phrase; -1 if absent."""
    n = len(txt_thuong)
    i = txt_thuong.find(cum_thuong)
    while i >= 0:
        j = i + len(cum_thuong)
        if (i == 0 or not _W.match(txt_thuong[i - 1])) and (j >= n or not _W.match(txt_thuong[j])):
            return i
        i = txt_thuong.find(cum_thuong, i + 1)
    return -1


def sap_xep_cum(txt, cum_vang):
    """Return the phrases in target order and the number of phrases present in the article."""
    txt = _chuan(txt)
    txt_thuong = txt.lower()
    cung_do_dai = len(txt_thuong) == len(txt)
    co, vang, thay = [], [], set()
    for k, c0 in enumerate(cum_vang):
        c = _goc(c0)  # original gold string (Unicode form kept)
        if not c:
            continue
        if c.lower() in thay:  # remove duplicates with the key used by the metric
            continue
        thay.add(c.lower())
        kh = _chuan(c).lower()  # NFC only to find the position in the article
        p = _vi_tri_dau(txt_thuong, kh)
        if p >= 0:
            mat = txt[p:p + len(kh)] if (cung_do_dai and _chuan(c) == c) else c
            co.append((p, k, mat))
        else:
            vang.append(c)
    co.sort()
    return [m for _, _, m in co] + vang, len(co)


def tao_muc_tieu(tokenizer, txt, cum_vang, sos, sep, eos, max_len):
    """ids: <sos> c1 <sep> c2 ... <eos>, truncated at phrase boundaries to at most max_len."""
    cum, _ = sap_xep_cum(txt, cum_vang)
    ids = [sos]
    for c in cum:
        t = tokenizer.encode(" " + c).ids
        if not t:
            continue
        can = len(t) + (1 if len(ids) > 1 else 0) + 1  # + <sep> (except for the first phrase) + room for <eos>
        if len(ids) + can > max_len:
            break
        if len(ids) > 1:
            ids.append(sep)
        ids.extend(t)
    ids.append(eos)
    return ids


def tach_cum(ids, tokenizer, sep, eos, pad=0, sos=None):
    """Generated ids (without <sos>) -> list of unique phrases. Only outer spaces are removed, because
    punctuation can belong to a phrase, as in "Joker (Nhân vật điện ảnh)".
    """
    ids = [int(x) for x in ids]
    if eos in ids:
        ids = ids[:ids.index(eos)]
    doan, cur = [], []
    for x in ids:
        if x == sep:
            doan.append(cur); cur = []
        elif x != pad and x != sos:
            cur.append(x)
    doan.append(cur)
    out, thay = [], set()
    for d in doan:
        if not d:
            continue
        c = " ".join(tokenizer.decode(d).split())
        k = c.lower()
        if c and k not in thay:
            thay.add(k); out.append(c)
    return out
