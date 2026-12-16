# embeddings.py — KHOI TAO NHUNG fastText + DONG BO DONG NGHIA, BAN SUA LOI (24/11/2026).
#   Loi cu (preprocessing.load_fasttext_bin_embeddings): tra fastText va tu dien dong nghia bang CHUOI TOKEN
#   byte-level BPE (vd. "ĠphÃłng") -> chi 21,1 % token khop that, dong nghia chi dong bo 15/280 nhom.
#   Ban sua: giai ma moi token ve CHU THAT (bang anh xa byte-level cua GPT-2 / tokenizers ByteLevel), bo dau
#   cach dau tu, roi:
#     * fastText: khop nguyen van -> khop chu thuong -> vector tu sinh (n-gram ky tu) cua chuoi da giai ma;
#     * dong nghia: moi muc trong tu dien (nguyen van / thuong / viet hoa chu dau) duoc doi chieu voi chu da
#       giai ma cua token; nhom co >= 2 token khac nhau -> gan vector trung binh (alpha = 0, nhu ban goc).
#       Muc nhieu am tiet khong la MOT token thi khong dong bo duoc (gioi han cua tu vung BPE).
#   Cung chu ky voi ham goc de thay the truc tiep.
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
    """Chuoi token byte-level -> (chu that, co phai dau tu). Byte khong hop le -> ky tu thay the."""
    try:
        s = bytearray(_BYTE[c] for c in tok).decode("utf-8", errors="replace")
    except KeyError:          # token dac biet (<pad>, <sep>...) khong theo bang byte
        return tok, False
    return s.strip(), s.startswith(" ")


def tao_ma_tran(word2idx, bin_path, d_model, pad_idx=0, use_synonym=False, synonym_path=None, log=print):
    import fasttext
    if not os.path.exists(bin_path):
        log(f"⚠️ LỖI: Không tìm thấy file vector tại '{bin_path}'"); return None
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
    log(f"[NHUNG SUA] fastText tren chu da giai ma: nguyen van {dem['nguyen_van']} ({dem['nguyen_van'] / n:.1%}), "
        f"chu thuong {dem['chu_thuong']} ({dem['chu_thuong'] / n:.1%}), tu sinh {dem['tu_sinh']} ({dem['tu_sinh'] / n:.1%}), "
        f"dac biet {dem['token_dac_biet']}")
    so_nhom = 0
    if use_synonym:
        if not (synonym_path and os.path.exists(synonym_path)):
            log(f"⚠️ Bật đồng nghĩa nhưng không thấy '{synonym_path}'")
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
                if len(ids) > 1:   # THEM 06/12 (phan bien R1.7): V3_SYN_ALPHA = alpha cua cong thuc (2); 0 = trung binh nhom (v4)
                    _al = float(os.environ.get("V3_SYN_ALPHA", "0"))
                    M[ids] = _al * M[ids] + (1.0 - _al) * M[ids].mean(axis=0); so_nhom += 1
            log(f"[NHUNG SUA] đồng bộ vector cho {so_nhom} nhóm đồng nghĩa (alpha = {os.environ.get('V3_SYN_ALPHA', '0')})")
    return M
