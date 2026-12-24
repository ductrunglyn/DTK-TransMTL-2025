# Optional training components, each enabled by a flag of train.py.
#
# 1. Gradient balancing (can_bang_grad). On the shared encoder the summary gradient is about 46 times larger
#    than the keyphrase gradient. For the parameters that receive gradients from both tasks, both gradients
#    are scaled to the mean of their norms, projected with PCGrad and mixed with the task weights w_sum and
#    w_key (sum = 1). Task-specific parameters keep their own gradient.
# 2. Label imbalance (trong_so_lop, o_bias). Only 1.26 % of the tokens have a label other than O. A weighted
#    cross-entropy on the emissions is added to the CRF loss: weight 1 for O and sqrt(n_O / n_not_O),
#    counted on the training split, for B/I/E/S. At decoding, o_bias is subtracted from the O emission before
#    Viterbi; it is chosen on validation (grid 0..4) and the test set is scored once.
# 3. Syllable-level phrase decoding. Spans are taken on subwords, converted to character positions, widened
#    to syllable boundaries (\w) and stripped of outer punctuation, so a phrase is an exact substring of the
#    article ("Mỹ" instead of "Mỹ,").
import math
import re

import numpy as np
import torch
import torch.nn.functional as F

_W = re.compile(r"\w", flags=re.UNICODE)


# ------------------------------------------------ 3. syllable-level decoding ---
def _la_chu(ch):
    return bool(_W.match(ch))


def _cat_bien(text, s, e):
    """Strip outer punctuation and spaces, then widen the span to syllable boundaries."""
    n = len(text)
    while s < e and not _la_chu(text[s]):
        s += 1
    while e > s and not _la_chu(text[e - 1]):
        e -= 1
    if s >= e:
        return None
    while s > 0 and _la_chu(text[s - 1]):
        s -= 1
    while e < n and _la_chu(text[e]):
        e += 1
    return s, e


def giai_ma_cum_am_tiet(nhan, offsets, text):
    """Subword BIOES tags -> list of phrases (exact substrings of the article). As tolerant as
    convert_tags_to_keyphrases: an I/E without B opens a phrase, O closes an open phrase.
    """
    spans, cur = [], None          # cur = (t0, t1)
    for t, y in enumerate(nhan):
        y = int(y)
        if y == 0:
            if cur: spans.append(cur); cur = None
        elif y == 4:
            if cur: spans.append(cur); cur = None
            spans.append((t, t))
        elif y == 1:
            if cur: spans.append(cur)
            cur = (t, t)
        elif y == 2:
            cur = (cur[0], t) if cur else (t, t)
        elif y == 3:
            spans.append((cur[0], t) if cur else (t, t)); cur = None
    if cur:
        spans.append(cur)
    out, seen = [], set()
    for t0, t1 in spans:
        if t0 >= len(offsets) or t1 >= len(offsets):
            continue
        r = _cat_bien(text, offsets[t0][0], offsets[t1][1])
        if r is None:
            continue
        cum = text[r[0]:r[1]]
        k = " ".join(cum.lower().split())
        if k and k not in seen:
            seen.add(k); out.append(cum)
    return out


def offsets_cua(tokenizer, text, n):
    return tokenizer.encode(text).offsets[:n]


# ------------------------------------------------ 2. label imbalance ---
def tinh_trong_so_lop(nhan_train, so_nhan=5):
    dem = np.zeros(so_nhan, dtype=np.float64)
    for l in nhan_train:
        a = np.asarray(l)
        a = a[a >= 0]
        dem += np.bincount(a, minlength=so_nhan)[:so_nhan]
    n_o, n_khac = dem[0], dem[1:].sum()
    w = math.sqrt(n_o / max(n_khac, 1.0))
    return torch.tensor([1.0] + [w] * (so_nhan - 1), dtype=torch.float), dem


def ce_trong_so(emissions, labels, trong_so, ignore_index=-100):
    L = min(emissions.size(1), labels.size(1))
    return F.cross_entropy(emissions[:, :L].reshape(-1, emissions.size(-1)),
                           labels[:, :L].reshape(-1), weight=trong_so.to(emissions.device),
                           ignore_index=ignore_index)


@torch.no_grad()
def giai_ma_crf(model, emissions, src, pad_idx, o_bias=0.0):
    """CRF Viterbi with o_bias subtracted from the emission of label O. Returns np.array (B, T)."""
    em = emissions.clone()
    if o_bias:
        em[..., 0] -= o_bias
    mask = (src != pad_idx)
    mask[:, 0] = True
    seqs = model.crf_decoder.decode(em, mask=mask)
    out = np.zeros((len(seqs), em.size(1)), dtype=int)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out


# ------------------------------------------------ 1. gradient balancing ---
def can_bang_va_chieu(grads_sum, grads_key, w_sum, w_key, eps=1e-12):
    """Scale both task gradients on the SHARED parameters to one norm, project with PCGrad, mix by task weight.
    Returns (combined, thong_tin).
    """
    chung = [k for k, (a, b) in enumerate(zip(grads_sum, grads_key)) if a is not None and b is not None]
    n_s = torch.sqrt(sum((grads_sum[k] ** 2).sum() for k in chung)) if chung else torch.tensor(0.0)
    n_k = torch.sqrt(sum((grads_key[k] ** 2).sum() for k in chung)) if chung else torch.tensor(0.0)
    muc = 0.5 * (n_s + n_k)
    hs_s = (muc / (n_s + eps)).item() if chung else 1.0
    hs_k = (muc / (n_k + eps)).item() if chung else 1.0
    gs = list(grads_sum); gk = list(grads_key)
    for k in chung:
        gs[k] = gs[k] * hs_s
        gk[k] = gk[k] * hs_k
    # PCGrad, tensor by tensor: remove the conflicting component
    task = [gs, gk]
    proj = [list(gs), list(gk)]
    for i in range(2):
        j = 1 - i
        for k, (gi, gj) in enumerate(zip(task[i], task[j])):
            if gi is None or gj is None:
                continue
            dot = (gi * gj).sum()
            if dot < 0:
                n2 = (gj * gj).sum()
                if n2.item() > 0:
                    proj[i][k] = gi - (dot / (n2 + eps)) * gj
    combined = []
    for a, b in zip(proj[0], proj[1]):
        if a is None and b is None:
            combined.append(None)
        elif a is None:
            combined.append(w_key * b)  # task-specific parameter (= g/2 when w = 0.5)
        elif b is None:
            combined.append(w_sum * a)
        else:
            combined.append(w_sum * a + w_key * b)
    return combined, {"chuan_sum": float(n_s), "chuan_key": float(n_k), "ty_le": float(n_s / (n_k + eps))}


# ------------------------------------------------ choice of o_bias on validation ---
@torch.no_grad()
def chon_o_bias(model, loader, gold, tokenizer, pad_idx, device,
                luoi=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0), tra_du_doan=False):
    """Run the keyphrase branch once on validation, try every o_bias and choose by micro F1
    (gold = all phrases of cleaned_keywords, phrases decoded at syllable level).
    """
    from .evaluation import evaluate_keyphrase_lists
    model.eval()
    du_doan = {b: [] for b in luoi}
    for batch in loader:
        src, raw_texts, token_maps = batch[0].to(device), batch[4], batch[5]
        out = model(inp=src, task="key", training=False)
        em = out["key_emissions"]
        for b in luoi:
            dec = giai_ma_crf(model, em, src, pad_idx, b)
            for i in range(src.size(0)):
                n = min(len(token_maps[i]), int((src[i] != pad_idx).sum().item()))
                offs = offsets_cua(tokenizer, raw_texts[i], n)
                du_doan[b].append(giai_ma_cum_am_tiet(dec[i][:n], offs, raw_texts[i]))
    bang = {}
    for b in luoi:
        r = evaluate_keyphrase_lists(du_doan[b], gold)
        bang[b] = {"P": r["Precision"], "R": r["Recall"], "F1": r["F1-score"],
                   "cum_moi_bai": float(np.mean([len(x) for x in du_doan[b]]))}
    tot = max(luoi, key=lambda b: bang[b]["F1"])
    if tra_du_doan:  # also return the validation predictions at the chosen o_bias
        return tot, bang, du_doan[tot]
    return tot, bang
