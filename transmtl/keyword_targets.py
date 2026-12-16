# keyword_targets.py — dich muc tieu / tach cum cho nhanh SINH tu khoa cua TransMTL_v3 (20/11/2026).
# Chi dung khi bat co --sinh-tu-khoa; mac dinh cu (CRF trich xuat) khong doi.
#
# Muc tieu (One2Seq, kieu catSeq): <sos> cum_1 <sep> cum_2 <sep> ... cum_n <eos>
#   * Cum CO trong bai xep truoc theo vi tri xuat hien dau tien, viet dung NGUYEN VAN trong bai
#     (giu chu hoa nhu bai: "Donald Trump") de co che chep lay duoc token cua bai.
#   * Cum KHONG co trong bai xep sau, giu thu tu goc trong cleaned_keywords.
#   * Moi cum ma hoa voi khoang trang dau (" cum") de token BPE khop token giua cau trong bai.
#   * Thuoc do (normalize_phrase) khong phan biet hoa thuong nen viet theo bai khong doi diem.
#   * Cum vang giu NGUYEN chuoi goc (khong chuan hoa NFC): ~7 % cum vang (gan het la "Tin nóng")
#     o dang Unicode to hop NFD va normalize_phrase KHONG chuan hoa Unicode -> neu dich la NFC thi
#     mo hinh sinh dung chu van bi cham la sai. Chi dung NFC de DO cum co trong bai hay khong; cum
#     NFD giu nguyen chuoi vang ke ca khi co trong bai.
import re

from .preprocessing import normalize_text

_W = re.compile(r"\w", flags=re.UNICODE)
DAU_CAU = " \"'“”‘’(),.:;!?—-[]{}<>…"


def _chuan(s):
    return " ".join(normalize_text(s).split())


def _goc(s):
    return " ".join(str(s).split())


def _vi_tri_dau(txt_thuong, cum_thuong):
    """Vi tri ky tu dau tien cum xuat hien tron ven (bien am tiet) trong bai; -1 neu khong co."""
    n = len(txt_thuong)
    i = txt_thuong.find(cum_thuong)
    while i >= 0:
        j = i + len(cum_thuong)
        if (i == 0 or not _W.match(txt_thuong[i - 1])) and (j >= n or not _W.match(txt_thuong[j])):
            return i
        i = txt_thuong.find(cum_thuong, i + 1)
    return -1


def sap_xep_cum(txt, cum_vang):
    """Tra ve danh sach cum (chuoi) theo thu tu muc tieu + so cum co trong bai."""
    txt = _chuan(txt)
    txt_thuong = txt.lower()
    cung_do_dai = len(txt_thuong) == len(txt)
    co, vang, thay = [], [], set()
    for k, c0 in enumerate(cum_vang):
        c = _goc(c0)                     # chuoi vang goc (giu dang Unicode)
        if not c:
            continue
        if c.lower() in thay:            # bo trung theo dung khoa cua thuoc do
            continue
        thay.add(c.lower())
        kh = _chuan(c).lower()           # NFC chi de do vi tri trong bai (bai da NFC)
        p = _vi_tri_dau(txt_thuong, kh)
        if p >= 0:
            mat = txt[p:p + len(kh)] if (cung_do_dai and _chuan(c) == c) else c
            co.append((p, k, mat))
        else:
            vang.append(c)
    co.sort()
    return [m for _, _, m in co] + vang, len(co)


def tao_muc_tieu(tokenizer, txt, cum_vang, sos, sep, eos, max_len):
    """ids: <sos> c1 <sep> c2 ... <eos>, cat theo CUM NGUYEN (khong cat giua cum), dai <= max_len."""
    cum, _ = sap_xep_cum(txt, cum_vang)
    ids = [sos]
    for c in cum:
        t = tokenizer.encode(" " + c).ids
        if not t:
            continue
        can = len(t) + (1 if len(ids) > 1 else 0) + 1   # (+<sep> neu khong phai cum dau) + cho <eos>
        if len(ids) + can > max_len:
            break
        if len(ids) > 1:
            ids.append(sep)
        ids.extend(t)
    ids.append(eos)
    return ids


def tach_cum(ids, tokenizer, sep, eos, pad=0, sos=None):
    """ids sinh ra (khong co <sos>) -> danh sach cum (bo trung). Chi bo khoang trang hai dau:
    dich da la chuoi vang/nguyen van bai nen khong cat dau cau ("Joker (Nhân vật điện ảnh)")."""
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
