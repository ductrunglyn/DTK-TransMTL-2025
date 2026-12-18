# evaluation.py
import re
import unicodedata
import numpy as np
from typing import List
from rouge_score import rouge_scorer
import logging
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Bo tach tu cho ROUGE tieng Viet — sua 2026-11-18, chep tu TransMTL_FKD      #
#  (souce_code/transmtl/evaluation.py, ban sua P1 ngay 2026-10-08).           #
#                                                                              #
#  LOI DA SUA. Bo tach mac dinh cua rouge_score ha chu thuong roi thay MOI ky  #
#  tu ngoai [a-z0-9] bang khoang trang. Chu co dau bi xoa:                     #
#      "Học sinh ôn thi"  ->  ['h', 'c', 'sinh', 'n', 'thi']                   #
#  Cac manh mot chu cai khop nhau giua gan nhu moi cap van ban, nen diem bi    #
#  thoi phong. Moi so ROUGE trong Results_Score/truoc_sua_danh_gia/ deu tinh   #
#  tren cac manh ASCII nay.                                                    #
#                                                                              #
#  Cach tach moi: chuan hoa Unicode NFC, ha chu thuong, lay cac day ky tu      #
#  chu-so (\w+, co dau). Dau cau bi bo.                                        #
#                                                                              #
#  MOI cho tinh ROUGE phai goi tao_rouge_scorer(), khong goi                   #
#  rouge_scorer.RougeScorer() truc tiep.                                       #
# --------------------------------------------------------------------------- #
_TU_RE = re.compile(r"\w+", flags=re.UNICODE)


def tach_am_tiet(text: str) -> List[str]:
    """Tach van ban tieng Viet thanh am tiet: NFC, chu thuong, bo dau cau."""
    return _TU_RE.findall(unicodedata.normalize("NFC", str(text).lower()))


class TachAmTietTiengViet:
    """Bo tach dua vao rouge_scorer.RougeScorer(tokenizer=...)."""

    def tokenize(self, text):
        return tach_am_tiet(text)


def tao_rouge_scorer(loai=("rouge1", "rouge2", "rougeL")):
    return rouge_scorer.RougeScorer(list(loai), use_stemmer=False,
                                    tokenizer=TachAmTietTiengViet())

def normalize_phrase(phrase: str) -> str:
    p = phrase.replace("_", " ").lower().strip()
    p = " ".join(p.split())
    return p

def unique_preserve_order(seq: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def token_labels_to_keyphrases(decoded_seq: List[int], token_words: List[str]):
    """
    Convert numeric BIOES sequence + token words -> list of keyphrase strings
    decoded_seq: list[int] tags (0..4)
    token_words: list[str] words aligned
    """
    L = min(len(decoded_seq), len(token_words))
    kws = []
    i = 0
    cur = []
    while i < L:
        tag = int(decoded_seq[i])
        if tag == 4:  # S
            if cur:
                kws.append(" ".join(cur)); cur=[]
            kws.append(token_words[i])
            i += 1
            continue
        if tag == 1:  # B
            if cur:
                kws.append(" ".join(cur)); cur=[]
            cur = [token_words[i]]
            j = i+1
            while j < L and decoded_seq[j] in (2,3):
                cur.append(token_words[j])
                if decoded_seq[j] == 3:
                    break
                j += 1
            kws.append(" ".join(cur))
            cur = []
            i = j+1
            continue
        # O or I/E unexpected handling
        i += 1
    kws = [normalize_phrase(k) for k in kws if k.strip()]
    return unique_preserve_order(kws)

def evaluate_keyphrase_lists(predictions: List[List[str]], groundtruth: List[List[str]]):
    assert len(predictions) == len(groundtruth)
    total = len(predictions)
    pred_count = 0
    true_count = 0
    match = 0
    for p, g in zip(predictions, groundtruth):
        ps = set([normalize_phrase(x) for x in p])
        gs = set([normalize_phrase(x) for x in g])
        pred_count += len(ps)
        true_count += len(gs)
        match += len(ps & gs)
    precision = match / pred_count if pred_count > 0 else 0.0
    recall = match / true_count if true_count > 0 else 0.0
    f1 = (2*precision*recall / (precision+recall)) if (precision+recall) > 0 else 0.0
    return {"Precision": precision, "Recall": recall, "F1-score": f1}

def evaluate_summaries(preds: List[str], refs: List[str]):
    """
    Compute mean ROUGE1,2,3,L (f-measure) across lists of strings.
    """
    # Bo tach am tiet tieng Viet (sua 18/11) — xem tao_rouge_scorer o dau tep.
    scorer = tao_rouge_scorer(["rouge1", "rouge2", "rouge3", "rougeL"])
    r1, r2, r3, rl = [], [], [], []
    for p, r in zip(preds, refs):
        scores = scorer.score(r, p)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        r3.append(scores["rouge3"].fmeasure)
        rl.append(scores["rougeL"].fmeasure)
    return {
        "ROUGE1": float(np.mean(r1)) if r1 else 0.0,
        "ROUGE2": float(np.mean(r2)) if r2 else 0.0,
        "ROUGE3": float(np.mean(r3)) if r3 else 0.0,
        "ROUGEL": float(np.mean(rl)) if rl else 0.0,
    }


# ---------------------------------------------------------------------------
# THEM 18/11/2026 — chep tu TransMTL_FKD (qua single_task/danh_gia.py): novel n-gram,
# Key-F1 micro + macro + tach cum co trong bai / vang mat. Dung khi chay tren data_split.
# ---------------------------------------------------------------------------
def _ngrams(tokens, n):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def novel_ngram_ratio(pred_text: str, source_text: str, n: int = 2) -> float:
    """Ty le n-gram cua ban tom tat KHONG xuat hien trong van ban nguon (FKD, B4 muc 2)."""
    p = tach_am_tiet(pred_text)
    s = tach_am_tiet(source_text)
    if len(p) < n:
        return 0.0
    gp = _ngrams(p, n)
    if not gp:
        return 0.0
    gs = _ngrams(s, n)
    return len(gp - gs) / len(gp)



def tach_tu_xet_co_mat(text: str) -> List[str]:
    """Token dung de xet mot cum co trong bai hay khong (17/12/2026).
    Cung bo tach am tiet voi ROUGE: NFC, chu thuong, '_' -> khoang trang, chi giu day chu-so (bo moi dau cau).
    Ap dung GIONG NHAU cho cum tu khoa va cho van ban bai. Ban cu tach bai theo khoang trang nen dau cau dinh vao
    tu ("tao." != "tao") va cum co trong bai bi xep nham sang nhom vang mat."""
    return tach_am_tiet(str(text).replace("_", " "))


def _cum_co_trong_bai(cum: str, tu_nguon: List[str]) -> bool:
    """tu_nguon PHAI la tach_tu_xet_co_mat(van_ban_bai)."""
    kt = tach_tu_xet_co_mat(cum)
    n = len(kt)
    if n == 0 or n > len(tu_nguon):
        return False
    return any(tu_nguon[i:i + n] == kt for i in range(len(tu_nguon) - n + 1))


def _prf(khop: int, so_du_doan: int, so_that: int):
    p = khop / so_du_doan if so_du_doan else 0.0
    r = khop / so_that if so_that else 0.0
    f = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"Precision": p, "Recall": r, "F1-score": f}


def evaluate_keyphrase_full(predictions, groundtruth, sources=None):
    """Chep tu FKD: micro + macro-F1 + tach cum co san / vang mat trong bai."""
    assert len(predictions) == len(groundtruth)
    if sources is not None:
        assert len(sources) == len(predictions)
    m_khop = m_pred = m_that = 0
    f1_theo_bai = []
    p_khop = p_pred = p_that = 0
    a_khop = a_pred = a_that = 0
    for i, (pr, gt) in enumerate(zip(predictions, groundtruth)):
        ps = {normalize_phrase(x) for x in pr if str(x).strip()}
        gs = {normalize_phrase(x) for x in gt if str(x).strip()}
        khop = ps & gs
        m_khop += len(khop); m_pred += len(ps); m_that += len(gs)
        f1_theo_bai.append(_prf(len(khop), len(ps), len(gs))["F1-score"])
        if sources is not None:
            tu = tach_tu_xet_co_mat(sources[i])
            gs_co = {g for g in gs if _cum_co_trong_bai(g, tu)}
            gs_vang = gs - gs_co
            ps_co = {p for p in ps if _cum_co_trong_bai(p, tu)}
            ps_vang = ps - ps_co
            p_khop += len(ps_co & gs_co); p_pred += len(ps_co); p_that += len(gs_co)
            a_khop += len(ps_vang & gs_vang); a_pred += len(ps_vang); a_that += len(gs_vang)
    out = {"micro": _prf(m_khop, m_pred, m_that),
           "macro_F1": float(np.mean(f1_theo_bai)) if f1_theo_bai else 0.0}
    if sources is not None:
        out["present"] = _prf(p_khop, p_pred, p_that)
        out["absent"] = _prf(a_khop, a_pred, a_that)
        out["ty_le_cum_vang_du_doan"] = a_pred / max(m_pred, 1)
        out["tran_present"] = p_that / max(m_that, 1)
    return out


