# trainer.py
from . import paths
import math
import os
import time
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from rouge_score import rouge_scorer

from .data_utils import get_loaders, get_loaders_presplit
from .model import TransformerMTL
from .preprocessing import load_fasttext_bin_embeddings, seed_everything, convert_tags_to_keyphrases
from .evaluation import evaluate_keyphrase_lists, tao_rouge_scorer
from . import training_extras as NC
from . import regularization as CQK
from .utils import (
    compute_summary_loss_from_logits,
    compute_summary_loss_from_logprobs,
    compute_key_loss_from_raw,
    compute_entropy_regularizer,
    combine_task_losses,
    ensure_decoder_sos,
    subword_labels_to_word_labels_fallback,
    load_checkpoint_state,
)

logger = logging.getLogger("train_v2")
logger.setLevel(logging.INFO)

# ============================================================
#  Cấu hình weight floor
# ============================================================
MIN_SUM_WEIGHT  = 0.25
SUM_LOGIT_FLOOR = math.log(MIN_SUM_WEIGHT / (1.0 - MIN_SUM_WEIGHT))   # ≈ -1.099


THONG_TIN_HUAN_LUYEN = {}   # epoch tot nhat / so epoch da chay — train.py ghi vao ket qua


def _param_count(params):
    return sum(p.numel() for p in params if p is not None)


# ============================================================
#  FIX 2: Decode ids → text dùng tokenizer.decode() (BPE-aware)
# ============================================================
def _decode_ids_to_text(ids, tokenizer, idx2word, pad_idx, cls_idx, sep_idx):
    """
    Ưu tiên tokenizer.decode() để xử lý đúng byte-level BPE prefix (Ġ).
    Tránh lỗi: "ng" + "ày" → "ng ày" thay vì "ngày".
    """
    # SUA 18/11/2026 (giong testing_v2 / FKD): cat tai <eos> dau tien.
    ids = list(ids)
    if sep_idx is not None:
        for _k, _v in enumerate(ids):
            if int(_v) == int(sep_idx):
                ids = ids[:_k]
                break
    filtered = [
        int(i) for i in ids
        if i != pad_idx
        and (cls_idx is None or i != cls_idx)
        and (sep_idx is None or i != sep_idx)
        and 0 <= int(i) < len(idx2word)
    ]
    if not filtered:
        return ""
    if tokenizer is not None:
        try:
            return tokenizer.decode(filtered).strip()
        except Exception:
            pass
    return " ".join(idx2word[i] for i in filtered).strip()


# ============================================================
#  FIX 4: Chọn loss function phù hợp với output của model
# ============================================================
def _compute_summary_loss(out, tgt_sum, pad_idx, ignore_index, label_smoothing, device):
    """
    Dùng NLLLoss nếu model trả về 'summary_log_probs' (copy mechanism bật).
    Dùng CrossEntropyLoss nếu chỉ có 'summary_logits' (không có copy).
    """
    log_probs = out.get("summary_log_probs")
    logits    = out.get("summary_logits")

    if log_probs is not None:
        pred_lp = (log_probs[:, :-1, :] if log_probs.size(1) >= 2 else log_probs).contiguous()
        gold    = tgt_sum[:, 1: 1 + pred_lp.size(1)].to(pred_lp.device)
        return compute_summary_loss_from_logprobs(pred_lp, gold, pad_idx, ignore_index)

    if logits is not None:
        pred_lg = (logits[:, :-1, :] if logits.size(1) >= 2 else logits).contiguous()
        gold    = tgt_sum[:, 1: 1 + pred_lg.size(1)].to(pred_lg.device)
        return compute_summary_loss_from_logits(pred_lg, gold, pad_idx, ignore_index, label_smoothing)

    return torch.tensor(0.0, device=device)


# ============================================================
#  train_one_epoch
# ============================================================
# THEM 10/12/2026 (nguoi dung): BF16 tu dong + TF32 khi V3_BF16=1. Mac dinh TAT -> moi lan chay cu KHONG doi.
# Trong so chinh van FP32 (khong can GradScaler voi BF16); chi forward + loss chay duoi autocast; CRF o FP32.
BF16 = os.environ.get("V3_BF16", "0") == "1"
if BF16:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
def _ac():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16)


def train_one_epoch(
    model, train_loader, optimizer_model, optimizer_w, device,
    pad_idx, ignore_index, label_smoothing, entropy_lambda, clip_norm,
    weight_update_per_batch=True,
    update_weights_enabled=True,
    loss_norm_alpha=0.99,
    avg_sum=1.0,
    avg_key=1.0,
    weight_softmax_temp=1.0,
    use_pcgrad=True,
    can_bang_grad=False,      # NANG CAP muc 1
    trong_so_lop=None,        # NANG CAP muc 2 (tensor 5 phan tu) hoac None
    lich_lr=None,             # THEM 20/11: LambdaLR buoc theo batch (warmup + nghich can) hoac None
    kem_crf=True,             # THEM 20/11: khi sinh tu khoa, giu CRF (+CE trong so) lam loss phu
    lam_muot=0.0,             # THEM 20/11 (chong qua khop): label smoothing cho hai decoder sinh
    ema=None,                 # THEM 20/11 (chong qua khop): CQK.EMA cap nhat sau moi buoc
    chi_tac_vu=None,          # THEM 24/11 (cat bo TAC VU): "sum" / "key" -> chi lan truyen loss cua MOT tac vu
    tinh_loss=None,           # THEM 14/12 (phan bien R1.2, tieng Anh): ham(model, batch) -> (L_sum, L_key, ent, n);
                              #   None = cach tinh loss goc ben duoi (tieng Viet KHONG doi)
):
    model.train()
    thong_ke_ty_le = []
    sum_batch_loss = 0.0
    n_examples     = 0

    params = [p for p in model.parameters() if p.requires_grad and p is not model.weight_logits]
    eps    = 1e-8

    for batch in train_loader:
        if tinh_loss is not None:   # THEM 14/12 (R1.2): vd. mot batch tom tat + mot batch tu khoa tu hai kho khac nhau
            with _ac():
                L_sum, L_key, ent_contrib, n_b = tinh_loss(model, batch)
        else:
          if len(batch) >= 7:
              src, tgt_sum, attn, labels, raw_texts, token_maps, word_texts = batch[:7]
          else:
              src, tgt_sum, attn, labels = batch[:4]
              raw_texts = token_maps = word_texts = None
          tgt_key = batch[7].to(device) if (len(batch) > 7 and getattr(model, "sinh_tu_khoa", False)) else None

          src     = src.to(device)
          tgt_sum = tgt_sum.to(device)
          labels  = labels.to(device)

          tgt_sum = ensure_decoder_sos(tgt_sum, model, device)
          dung_crf = (tgt_key is None) or kem_crf
          with _ac():   # THEM 10/12 (V3_BF16)
              out     = model(inp=src, tar=tgt_sum, labels=(labels if dung_crf else None), task="both",
                              training=True, tar_key=tgt_key)

              # FIX 4: tự động chọn CE hoặc NLL tuỳ copy mechanism
              if lam_muot > 0 and out.get("summary_log_probs") is not None:
                  L_sum = CQK.nll_lam_muot(out["summary_log_probs"][:, :-1, :], tgt_sum[:, 1:], pad_idx, ignore_index, lam_muot)
              else:
                  L_sum = _compute_summary_loss(out, tgt_sum, pad_idx, ignore_index, label_smoothing, device)
              if dung_crf:
                  L_key = compute_key_loss_from_raw(out.get("key_nll", None), device)
                  if trong_so_lop is not None and out.get("key_emissions") is not None:
                      L_key = L_key + NC.ce_trong_so(out["key_emissions"], labels, trong_so_lop, ignore_index)
              else:
                  L_key = torch.tensor(0.0, device=device)
              if tgt_key is not None:   # THEM 20/11: NLL sinh chuoi tu khoa (co chep)
                  _lp = out["key_gen_log_probs"][:, :-1, :].contiguous()
                  if lam_muot > 0:
                      L_key = L_key + CQK.nll_lam_muot(_lp, tgt_key[:, 1:], pad_idx, ignore_index, lam_muot)
                  else:
                      L_key = L_key + compute_summary_loss_from_logprobs(_lp, tgt_key[:, 1:1 + _lp.size(1)], pad_idx, ignore_index)
              ent_contrib = compute_entropy_regularizer(out.get("mmoe_gate_probs"), entropy_lambda)
          n_b = src.size(0)

        s_val   = float(L_sum.detach().cpu().item()) if isinstance(L_sum, torch.Tensor) else float(L_sum)
        k_val   = float(L_key.detach().cpu().item()) if isinstance(L_key, torch.Tensor) else float(L_key)
        avg_sum = loss_norm_alpha * avg_sum + (1.0 - loss_norm_alpha) * s_val
        avg_key = loss_norm_alpha * avg_key + (1.0 - loss_norm_alpha) * k_val

        norm_L_sum = L_sum / (avg_sum + eps)
        norm_L_key = L_key / (avg_key + eps)

        if chi_tac_vu is not None:   # THEM 24/11: mot tac vu -> grad thuan cua tac vu do (khong can bang/PCGrad/tron)
            L_mot = L_sum if chi_tac_vu == "sum" else L_key
            optimizer_model.zero_grad()
            L_mot.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=clip_norm)
            optimizer_model.step()
            if lich_lr is not None:
                lich_lr.step()
            if ema is not None:
                ema.cap_nhat(model)
            sum_batch_loss += float(L_mot.detach().item()) * n_b
            n_examples     += n_b
            continue

        if use_pcgrad:
            optimizer_model.zero_grad()
            if L_sum.requires_grad:
                L_sum.backward(retain_graph=True)
            grads_sum = [p.grad.clone() if p.grad is not None else None for p in params]

            optimizer_model.zero_grad()
            if L_key.requires_grad:
                L_key.backward(retain_graph=True)
            grads_key = [p.grad.clone() if p.grad is not None else None for p in params]

            optimizer_model.zero_grad()

            if can_bang_grad:
                _w = torch.softmax(model.weight_logits.detach() / float(weight_softmax_temp), dim=0)
                combined, _tt = NC.can_bang_va_chieu(grads_sum, grads_key, float(_w[0]), float(_w[1]))
                thong_ke_ty_le.append(_tt["ty_le"])
            else:
                task_grads = [grads_sum, grads_key]
                T          = len(task_grads)

                for i in range(T):
                    gi = task_grads[i]
                    for j in range(T):
                        if i == j: continue
                        gj = task_grads[j]
                        for k, (gik, gjk) in enumerate(zip(gi, gj)):
                            if gik is None or gjk is None: continue
                            dot = (gik * gjk).sum()
                            if dot < 0:
                                gj_norm2 = (gjk * gjk).sum()
                                if gj_norm2.item() > 0:
                                    gi[k] = gik - (dot / (gj_norm2 + 1e-12)) * gjk

                combined = []
                for k in range(len(params)):
                    g_total = None
                    for t in range(T):
                        gt = task_grads[t][k]
                        if gt is None: continue
                        g_total = gt.clone() if g_total is None else g_total + gt
                    combined.append(None if g_total is None else g_total / float(T))

            # THEM 30/11 (do ben): dieu chuan entropy cong MMoE cung co hieu luc o duong PCGrad (truoc day chi
            # duong khong PCGrad tru ent_contrib). Chi chay khi lambda > 0 -> mac dinh (lambda = 0) KHONG doi.
            if isinstance(ent_contrib, torch.Tensor) and ent_contrib.requires_grad:
                _ge = torch.autograd.grad(-ent_contrib, params, allow_unused=True, retain_graph=False)
                combined = [g if ge is None else (ge if g is None else g + ge) for g, ge in zip(combined, _ge)]

            for p, g in zip(params, combined):
                p.grad = None if g is None else g.to(p.device)

            torch.nn.utils.clip_grad_norm_(params, max_norm=clip_norm)
            optimizer_model.step()
            if lich_lr is not None:
                lich_lr.step()
            if ema is not None:
                ema.cap_nhat(model)

            if update_weights_enabled and weight_update_per_batch:
                optimizer_w.zero_grad()
                w_probs = torch.softmax(model.weight_logits / float(weight_softmax_temp), dim=0)
                (w_probs[0] * norm_L_sum.detach() + w_probs[1] * norm_L_key.detach()).backward()
                optimizer_w.step()

                # FIX 1: Áp sàn tối thiểu — sum weight ≥ MIN_SUM_WEIGHT
                with torch.no_grad():
                    if (model.weight_logits[0] - model.weight_logits[1]).item() < SUM_LOGIT_FLOOR:
                        model.weight_logits[0] = model.weight_logits[1] + SUM_LOGIT_FLOOR

                w_after = torch.softmax(model.weight_logits.detach() / float(weight_softmax_temp), dim=0)
                recorded_loss = float(w_after[0].item() * s_val + w_after[1].item() * k_val)
            else:
                w_curr = torch.softmax(model.weight_logits.detach() / float(weight_softmax_temp), dim=0)
                recorded_loss = float(w_curr[0].item() * s_val + w_curr[1].item() * k_val)

        else:
            optimizer_model.zero_grad(); optimizer_w.zero_grad()
            loss_for_model, _, _ = combine_task_losses(L_sum, L_key, model.weight_logits)
            if ent_contrib != 0.0:
                loss_for_model = loss_for_model - ent_contrib
            loss_for_model.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer_model.step()
            if lich_lr is not None:
                lich_lr.step()
            if ema is not None:
                ema.cap_nhat(model)

            if update_weights_enabled and weight_update_per_batch:
                optimizer_w.zero_grad()
                w_probs = torch.softmax(model.weight_logits / float(weight_softmax_temp), dim=0)
                (w_probs[0] * norm_L_sum.detach() + w_probs[1] * norm_L_key.detach()).backward()
                optimizer_w.step()

                with torch.no_grad():
                    if (model.weight_logits[0] - model.weight_logits[1]).item() < SUM_LOGIT_FLOOR:
                        model.weight_logits[0] = model.weight_logits[1] + SUM_LOGIT_FLOOR

                w_after = torch.softmax(model.weight_logits.detach() / float(weight_softmax_temp), dim=0)
                recorded_loss = float(w_after[0].item() * s_val + w_after[1].item() * k_val)
            else:
                w_curr = torch.softmax(model.weight_logits.detach() / float(weight_softmax_temp), dim=0)
                recorded_loss = float(w_curr[0].item() * s_val + w_curr[1].item() * k_val)

        sum_batch_loss += recorded_loss * n_b
        n_examples     += n_b

    if thong_ke_ty_le:
        THONG_TIN_HUAN_LUYEN["ty_le_grad_sum_key_epoch_cuoi"] = float(np.mean(thong_ke_ty_le))
    return sum_batch_loss / n_examples if n_examples > 0 else 0.0, avg_sum, avg_key


# ============================================================
#  validate
# ============================================================
def validate(
    model, val_loader, device, pad_idx, ignore_index, label_smoothing,
    idx2word, tokenizer=None, use_fallback_mapper=False,
    giai_ma_am_tiet=False, gold_val=None,     # NANG CAP muc 3: cum theo am tiet, vang = toan bo cleaned_keywords
    chi_tac_vu=None,                          # THEM 24/11: diem chon checkpoint chi theo tac vu duoc train
):
    sinh_tk = getattr(model, "sinh_tu_khoa", False)   # THEM 20/11: tu khoa = greedy nhanh sinh
    if sinh_tk:
        from . import keyword_targets as ST
    model.eval()
    val_sum_loss  = 0.0
    val_key_loss  = 0.0
    val_n         = 0
    rouge1_scores = []
    all_pred_kws  = []
    all_gold_kws  = []
    # SUA 18/11/2026: ROUGE tach am tiet tieng Viet (bo mac dinh cua rouge_score xoa chu co dau)
    scorer        = tao_rouge_scorer(["rouge1"])

    try:
        from .data_utils import subword_labels_to_word_labels
    except Exception:
        subword_labels_to_word_labels = None

    use_fallback = (subword_labels_to_word_labels is None) or use_fallback_mapper

    with torch.no_grad():
        for batch in val_loader:
            if len(batch) >= 7:
                src, tgt_sum, attn, labels, raw_texts, token_maps, word_texts = batch[:7]
            else:
                src, tgt_sum, attn, labels = batch[:4]
                raw_texts = token_maps = word_texts = None
            tgt_key = batch[7].to(device) if (len(batch) > 7 and sinh_tk) else None

            src     = src.to(device)
            tgt_sum = tgt_sum.to(device)
            labels  = labels.to(device)

            tgt_sum_sos = ensure_decoder_sos(tgt_sum, model, device)

            # Forward teacher-forced → chỉ để tính LOSS
            out = model(inp=src, tar=tgt_sum_sos, labels=labels, task="both", training=False, tar_key=tgt_key)

            # FIX 4: dùng _compute_summary_loss (tự chọn CE/NLL)
            loss_s = _compute_summary_loss(out, tgt_sum_sos, pad_idx, ignore_index, label_smoothing, device)
            key_nll = out.get("key_nll", torch.tensor(0.0, device=device))
            loss_k  = key_nll if isinstance(key_nll, torch.Tensor) else torch.tensor(float(key_nll), device=device)
            if tgt_key is not None:   # THEM 20/11: Val KeyLoss = NLL sinh chuoi tu khoa
                _lp = out["key_gen_log_probs"][:, :-1, :].contiguous()
                loss_k = compute_summary_loss_from_logprobs(_lp, tgt_key[:, 1:1 + _lp.size(1)], pad_idx, ignore_index)
                tk_sinh = model.sinh_tham_lam(src, "key")

            # FIX 3: Auto-regressive greedy generation để tính ROUGE (không inflate)
            gen_ids_list = model.greedy_decode_batch(src, max_len=model.max_len_out)

            key_decoded = out.get("key_decoded", None)
            key_dec_np  = key_decoded.cpu().numpy() if key_decoded is not None else None

            B      = src.size(0)
            tgt_np = tgt_sum_sos.cpu().numpy()

            for i in range(B):
                token_words = word_texts[i] if word_texts is not None else [
                    idx2word[int(idx)] if 0 <= int(idx) < len(idx2word) else "<unk>"
                    for idx in src.cpu().numpy()[i].tolist() if int(idx) != pad_idx
                ]
                num_words = len(token_words)

                # FIX 2: dùng tokenizer.decode()
                ref_text = _decode_ids_to_text(
                    tgt_np[i].tolist(), tokenizer, idx2word, pad_idx, model.cls_idx, model.sep_idx
                )
                pred_text = _decode_ids_to_text(
                    gen_ids_list[i], tokenizer, idx2word, pad_idx, model.cls_idx, model.sep_idx
                )

                try:
                    score = scorer.score(ref_text, pred_text)
                    rouge1_scores.append(score["rouge1"].fmeasure)
                except Exception:
                    pass

                token_map = token_maps[i] if token_maps is not None else None
                label_row = labels.cpu().numpy()[i].tolist()
                sub_len   = min(len(token_map), len(label_row)) if token_map is not None else len(label_row)

                sub_pred  = [int(x) for x in key_dec_np[i][:sub_len]] if key_dec_np is not None else []
                sub_gold  = [int(x if x != ignore_index else 0) for x in label_row[:sub_len]]

                if token_map is not None and num_words > 0:
                    mapper = (
                        subword_labels_to_word_labels_fallback if use_fallback
                        else subword_labels_to_word_labels
                    )
                    word_pred_labels = mapper(sub_pred, token_map, num_words) if sub_pred else [0] * num_words
                    word_gold_labels = mapper(sub_gold, token_map, num_words)
                else:
                    word_pred_labels = sub_pred[:num_words] if sub_pred else []
                    word_gold_labels = sub_gold[:num_words]

                if sinh_tk:
                    all_pred_kws.append(ST.tach_cum(tk_sinh[i], tokenizer, model.tk_sep_idx, model.sep_idx,
                                                    pad_idx, model.cls_idx))
                    all_gold_kws.append(list(gold_val[val_n]))
                elif giai_ma_am_tiet:
                    _offs = NC.offsets_cua(tokenizer, raw_texts[i], sub_len)
                    all_pred_kws.append(NC.giai_ma_cum_am_tiet(sub_pred, _offs, raw_texts[i]) if sub_pred else [])
                    all_gold_kws.append(list(gold_val[val_n]))
                else:
                    all_pred_kws.append(
                        convert_tags_to_keyphrases(word_pred_labels, token_words) if word_pred_labels else []
                    )
                    all_gold_kws.append(
                        convert_tags_to_keyphrases(word_gold_labels, token_words) if word_gold_labels else []
                    )
                val_n += 1

            val_sum_loss += float(loss_s.item()) * B
            val_key_loss += float(loss_k.item()) * B

    val_sum_loss /= val_n if val_n > 0 else 1
    val_key_loss /= val_n if val_n > 0 else 1
    r1  = float(np.mean(rouge1_scores)) if rouge1_scores else 0.0
    key_res = evaluate_keyphrase_lists(all_pred_kws, all_gold_kws)
    kf1 = key_res["F1-score"]

    # FIX 1: ưu tiên summary khi chọn checkpoint
    val_score = 2.0 * r1 + kf1
    if chi_tac_vu == "sum":
        val_score = 2.0 * r1
    elif chi_tac_vu == "key":
        val_score = kf1

    return {
        "val_sum_loss": val_sum_loss,
        "val_key_loss": val_key_loss,
        "rouge1": r1,
        "key_f1": kf1,
        "val_score": val_score,
        "all_pred_kws": all_pred_kws,
        "all_gold_kws": all_gold_kws,
    }


# ============================================================
#  train_model
# ============================================================
def train_model(
    data_path, save_score_path, pad_idx, label_smoothing, pretrained_vec_path,
    num_layers, d_model, num_heads, dff, len_in, len_out, dropout, freeze_embeddings,
    mmoe_num_experts, mmoe_expert_hidden, mmoe_gate_hidden, mmoe_dropout,
    mmoe_use_residual, mmoe_gate_temperature, mmoe_residual_scale, lr, weight_decay,
    num_epochs, warmup_mmoe, entropy_lambda, clip_norm, ignore_index,
    num_workers, batch_size, use_mmoe, device, use_synonym, synonym_path, size_vocab,
    split_dir=None, tokenizer_dir=paths.TOKENIZER_DIR,
    early_stop_patience=None,
    can_bang_grad=False, trong_so_lop=False, giai_ma_am_tiet=False,   # NANG CAP muc 1, 2, 3
    # THEM 20/11/2026: sinh tu khoa / buoc trong so / lich LR warmup (lr = LR DINH khi warmup_buoc)
    sinh_tu_khoa=False, buoc_trong_so=False, warmup_buoc=None, kem_crf=True, len_key=64,
    lr_trong_so=None,   # LR cho weight_logits (None = lr * weight_lr_mult nhu cu); giu nhu cu khi doi lr dinh
    # THEM 20/11/2026 — chong qua khop (0/None = nhu cu)
    lam_muot=0.0, attn_dropout=0.0, bo_tu_enc=0.0, bo_tu_dec=0.0, ema_decay=None,
    khoi_tao_tu=None,   # THEM 21/11: checkpoint tu tien huan luyen (pretrain.py) de khoi tao
    # THEM 24/11 (nang cap + cat bo tac vu; mac dinh = nhu cu):
    sua_fasttext=False,     # khoi tao nhung bang nhung_sua.tao_ma_tran (giai ma token BPE ve chu that)
    mmoe_cong_token=False,  # cong MMoE theo tung token
    chi_tac_vu=None,        # "sum" / "key": chi train MOT tac vu
    khong_pcgrad=False,     # THEM 25/11 (cat bo): bo can bang grad + PCGrad -> tong loss co trong so hoc duoc
    # THEM 14/12 (phan bien R1.2, tieng Anh; mac dinh None = tieng Viet KHONG doi):
    du_lieu_ngoai=None,     # dict: train_loader, vocab_size, pad_idx, word2idx, idx2word, ds (.tokenizer, .labels)
    ham_validate=None,      # ham(model) -> dict nhu validate() (val_sum_loss, val_key_loss, rouge1, key_f1, val_score)
    tinh_loss=None,         # ham(model, batch) -> (L_sum, L_key, ent, n), truyen cho train_one_epoch
):
    summary_lr_mult     = 2.0
    crf_lr_mult         = 1.0
    weight_lr_mult      = 5.0      # FIX 1: giảm từ 10 → 5
    weight_update_per_batch = True
    loss_norm_alpha     = 0.99
    weight_softmax_temp = 1.0
    patience            = 5

    seed_everything(int(os.environ.get("V3_SEED", 42)))   # THEM 30/11: seed theo bien moi truong
    print(f"Using device: {device}")

    # FIX 2: lấy tokenizer từ dataset object (ds ở vị trí cuối)
    if du_lieu_ngoai is not None:
        # THEM 14/12 (R1.2): loader va tu vung do script ngoai cung cap (vd. experiments/english)
        train_loader, val_loader = du_lieu_ngoai["train_loader"], None
        vocab, pad_idx = du_lieu_ngoai["vocab_size"], du_lieu_ngoai["pad_idx"]
        word2idx, idx2word, ds = du_lieu_ngoai["word2idx"], du_lieu_ngoai["idx2word"], du_lieu_ngoai["ds"]
        gold_val = None
        print(f"[du_lieu_ngoai] {du_lieu_ngoai.get('mo_ta', '')} | tokenizer {tokenizer_dir}")
    elif split_dir is not None:
        # THEM 18/11/2026: data_split cua FKD (train/val/test chia san, tokenizer FKD)
        train_loader, val_loader, _, vocab, pad_idx, word2idx, idx2word, _, ds, ds_va, _ = get_loaders_presplit(
            split_dir, len_in, len_out, num_workers, batch_size,
            tokenizer_dir=tokenizer_dir, vocab_size=size_vocab, min_frequency=3,
            muc_tieu_tk=sinh_tu_khoa, len_key=len_key,
        )
        print(f"[data_split] train {len(train_loader.dataset)} | val {len(val_loader.dataset)} | tokenizer {tokenizer_dir}")
        gold_val = [list(g) for g in ds_va.keywords_text]
    else:
        train_loader, val_loader, _, vocab, pad_idx, word2idx, idx2word, _, ds = get_loaders(
            data_path, len_in, len_out, num_workers, batch_size,
            val_ratio=0.2, test_ratio=0.2, seed=42, min_freq=3, vocab_size=size_vocab,
        )
    tokenizer = getattr(ds, "tokenizer", None)
    if tokenizer is None:
        logger.warning("Dataset không có .tokenizer — ROUGE sẽ dùng fallback ids_to_text.")
    if sinh_tu_khoa and split_dir is None and du_lieu_ngoai is None:
        raise ValueError("sinh_tu_khoa can split_dir (vang day du cua tap val)")
    if giai_ma_am_tiet and split_dir is None and du_lieu_ngoai is None:
        raise ValueError("giai_ma_am_tiet can split_dir (vang day du cua tap val)")
    ts_lop = None
    if trong_so_lop:
        ts_lop, _dem = NC.tinh_trong_so_lop(ds.labels)
        ts_lop = ts_lop.to(device)
        print(f"[NANG CAP 2] dem nhan train O/B/I/E/S = {_dem.astype(int).tolist()} -> trong so {ts_lop.tolist()}")
    print(f"[NANG CAP] can_bang_grad={can_bang_grad} trong_so_lop={bool(trong_so_lop)} giai_ma_am_tiet={giai_ma_am_tiet}")
    print(f"[SINH TK] sinh_tu_khoa={sinh_tu_khoa} kem_crf={kem_crf} buoc_trong_so={buoc_trong_so} "
          f"warmup_buoc={warmup_buoc} lr={lr} len_key={len_key}")

    if sua_fasttext:
        from . import embeddings as nhung_sua
        emb_matrix = nhung_sua.tao_ma_tran(word2idx, pretrained_vec_path, d_model, pad_idx, use_synonym, synonym_path)
    else:
        emb_matrix = load_fasttext_bin_embeddings(
            word2idx, pretrained_vec_path, d_model, pad_idx, use_synonym, synonym_path
        )
    print(f"[NANG CAP 24/11] sua_fasttext={sua_fasttext} mmoe_cong_token={mmoe_cong_token} chi_tac_vu={chi_tac_vu} khong_pcgrad={khong_pcgrad}")

    print("Initializing TransformerMTL...")
    model = TransformerMTL(
        num_layers=num_layers, d_model=d_model, num_heads=num_heads, dff=dff,
        max_len_in=len_in, max_len_out=len_out, dropout=dropout,
        emb_matrix=emb_matrix, word2idx=word2idx, idx2word=idx2word,
        num_key_labels=5, freeze_embeddings=freeze_embeddings,
        mmoe_num_experts=mmoe_num_experts, mmoe_expert_hidden=mmoe_expert_hidden,
        mmoe_gate_hidden=mmoe_gate_hidden, pad_idx=pad_idx,
        mmoe_dropout=mmoe_dropout, mmoe_use_residual=mmoe_use_residual,
        mmoe_gate_temperature=mmoe_gate_temperature,
        mmoe_residual_scale=mmoe_residual_scale, use_mmoe=use_mmoe,
        use_copy=True,    # FIX 4: bật copy mechanism
        sinh_tu_khoa=sinh_tu_khoa, buoc_trong_so=buoc_trong_so, max_len_key=len_key,
        attn_dropout=attn_dropout, bo_tu_enc=bo_tu_enc, bo_tu_dec=bo_tu_dec,
        mmoe_cong_token=mmoe_cong_token,
    )
    print(f"[CHONG QUA KHOP] lam_muot={lam_muot} attn_dropout={attn_dropout} bo_tu_enc={bo_tu_enc} "
          f"bo_tu_dec={bo_tu_dec} ema_decay={ema_decay} weight_decay={weight_decay}")
    model = model.to(device)
    print(f"So tham so mo hinh: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    if khoi_tao_tu:
        _st = {k: v for k, v in load_checkpoint_state(khoi_tao_tu, device).items() if k != "weight_logits"}
        _thieu, _thua = model.load_state_dict(_st, strict=False)
        print(f"[KHOI TAO] tu {khoi_tao_tu}: nap {len(_st) - len(_thua)} tensor | thieu {len(_thieu)} | thua {len(_thua)}")

    # FIX 1: khởi tạo bias nhẹ về phía summary
    weight_logits = nn.Parameter(torch.zeros(2, device=device))
    model.register_parameter("weight_logits", weight_logits)
    with torch.no_grad():
        model.weight_logits.data = torch.tensor([0.2, 0.0], device=device)
    # THEM 06/12 (phan bien R3.7): V3_TRONG_SO_CO_DINH=1 -> w = 0,5/0,5 CO DINH (khong hoc, khong nudge)
    TRONG_SO_CO_DINH = os.environ.get("V3_TRONG_SO_CO_DINH", "0") == "1"
    if TRONG_SO_CO_DINH:
        with torch.no_grad():
            model.weight_logits.data = torch.zeros(2, device=device)
        print("[PHAN BIEN R3.7] trong so tac vu CO DINH 0,5 / 0,5")

    crf_params       = list(model.crf_decoder.parameters()) + list(model.final_key_proj.parameters())
    crf_param_ids    = {id(p) for p in crf_params}
    weight_logits_id = id(weight_logits)

    summary_keywords = ["summary", "sum", "decoder", "dec", "final", "out_proj", "generator", "decode"]
    key_keywords     = ["key", "crf", "final_key", "key_proj"]
    copy_keywords    = ["copy_gate"]

    summary_params = []
    other_params   = []

    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        pid   = id(p)
        lname = name.lower()
        if pid in crf_param_ids or pid == weight_logits_id: continue
        if any(k in lname for k in key_keywords): continue
        if any(k in lname for k in summary_keywords) or any(k in lname for k in copy_keywords):
            summary_params.append(p)
        else:
            other_params.append(p)

    if not summary_params:
        for name, p in model.named_parameters():
            if not p.requires_grad: continue
            if "decoder" in name.lower() and id(p) not in crf_param_ids and id(p) != weight_logits_id:
                summary_params.append(p)

    print("Param group sizes: summary=%d, shared=%d, crf=%d" % (
        _param_count(summary_params), _param_count(other_params), _param_count(crf_params)
    ))

    optimizer_model = AdamW(
        [
            {"params": summary_params, "lr": lr * summary_lr_mult},
            {"params": other_params,   "lr": lr},
            {"params": crf_params,     "lr": lr * crf_lr_mult},
        ],
        weight_decay=weight_decay,
    )
    optimizer_w = AdamW(
        [{"params": [weight_logits], "lr": (lr_trong_so if lr_trong_so else lr * weight_lr_mult), "weight_decay": 0.0}],
        weight_decay=0.0,
    )

    ema = CQK.EMA(model, ema_decay) if ema_decay else None
    if warmup_buoc:
        # THEM 20/11: warmup tuyen tinh `warmup_buoc` buoc toi LR dinh roi giam theo nghich can bac hai
        # (cach huan luyen Transformer tu dau); buoc theo batch trong train_one_epoch.
        _W = float(warmup_buoc)
        lich_lr = torch.optim.lr_scheduler.LambdaLR(
            optimizer_model, lambda b: min((b + 1) / _W, math.sqrt(_W / (b + 1))))
        scheduler = None
    else:
        lich_lr = None
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer_model, mode="min", factor=0.5, patience=3
        )

    avg_sum            = 1.0
    avg_key            = 1.0
    best_val_score     = -1.0
    no_improve_counter = 0
    use_fallback_mapper = False
    # THEM 19/11/2026: dung som that su (patience cu chi "nudge" trong so roi dem lai, khong dung).
    # Dem so epoch lien tiep Val Score khong vuot muc tot nhat; None = tat (chay du num_epochs).
    so_epoch_khong_tang = 0
    THONG_TIN_HUAN_LUYEN.clear()

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        if getattr(model, "mmoe", None) is not None:
            frozen = epoch <= warmup_mmoe
            for p in model.mmoe.parameters():
                p.requires_grad = not frozen

        train_loss, avg_sum, avg_key = train_one_epoch(
            model, train_loader, optimizer_model, optimizer_w, device,
            pad_idx, ignore_index, label_smoothing, entropy_lambda, clip_norm,
            weight_update_per_batch=weight_update_per_batch,
            update_weights_enabled=not TRONG_SO_CO_DINH,
            loss_norm_alpha=loss_norm_alpha,
            avg_sum=avg_sum,
            avg_key=avg_key,
            weight_softmax_temp=weight_softmax_temp,
            use_pcgrad=not khong_pcgrad,
            can_bang_grad=can_bang_grad,
            trong_so_lop=ts_lop,
            lich_lr=lich_lr, kem_crf=kem_crf, lam_muot=lam_muot, ema=ema, chi_tac_vu=chi_tac_vu,
            tinh_loss=tinh_loss,
        )

        if ema is not None:   # THEM 20/11: danh gia + luu checkpoint bang trong so EMA
            ema.ap_dung(model)
        with _ac():   # THEM 10/12 (V3_BF16)
          if ham_validate is not None:   # THEM 14/12 (R1.2)
            val_res = ham_validate(model)
          else:
            val_res = validate(
            model, val_loader, device, pad_idx, ignore_index, label_smoothing,
            idx2word, tokenizer=tokenizer, use_fallback_mapper=use_fallback_mapper,
            giai_ma_am_tiet=giai_ma_am_tiet,
            gold_val=(gold_val if (giai_ma_am_tiet or sinh_tu_khoa) else None),
            chi_tac_vu=chi_tac_vu,
        )

        if scheduler is not None:
            scheduler.step(val_res["val_sum_loss"])
        print(f"LR hien tai (nhom chung): {optimizer_model.param_groups[1]['lr']:.2e}")

        w_print = torch.softmax(
            model.weight_logits.detach() / float(weight_softmax_temp), dim=0
        ).cpu().numpy()

        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"Train Loss {train_loss:.4f} | "
            f"Val SumLoss {val_res['val_sum_loss']:.4f} | "
            f"Val KeyLoss {val_res['val_key_loss']:.4f}"
        )
        print(
            f"Metrics: ROUGE1 {val_res['rouge1']:.4f} | "
            f"Key F1 {val_res['key_f1']:.4f} | "
            f"Val Score {val_res['val_score']:.4f} | "
            f"time {(time.time() - t0):.1f}s"
        )
        print(f"Auto-balancing weights: Sum ~ {w_print[0]:.4f}, Key ~ {w_print[1]:.4f}")
        print(f"Running avg norm: avg_sum={avg_sum:.6f}, avg_key={avg_key:.6f}")
        if can_bang_grad and "ty_le_grad_sum_key_epoch_cuoi" in THONG_TIN_HUAN_LUYEN:
            print(f"[NANG CAP 1] |grad tom tat| / |grad tu khoa| tren tham so chung (TB epoch, truoc can bang): "
                  f"{THONG_TIN_HUAN_LUYEN['ty_le_grad_sum_key_epoch_cuoi']:.1f}")

        current_val_score = val_res["val_score"]
        if current_val_score > best_val_score:
            best_val_score     = current_val_score
            no_improve_counter = 0
            so_epoch_khong_tang = 0
            THONG_TIN_HUAN_LUYEN["epoch_tot_nhat"] = epoch
            THONG_TIN_HUAN_LUYEN["val_score_tot_nhat"] = current_val_score
            torch.save(model.state_dict(), save_score_path)
            print(f"✅ Saved BEST SCORE model: {current_val_score:.4f} → {save_score_path}")
        else:
            so_epoch_khong_tang += 1
            no_improve_counter += 1
            if no_improve_counter >= patience and not TRONG_SO_CO_DINH:
                # FIX 1: KHÔNG nhân đôi LR — nudge nhẹ nếu sum weight thấp
                with torch.no_grad():
                    w = torch.softmax(model.weight_logits, dim=0)
                    if w[0].item() < MIN_SUM_WEIGHT:
                        model.weight_logits.data[0] = (
                            model.weight_logits.data[1] + SUM_LOGIT_FLOOR
                        )
                        print(
                            f"[INFO] No improvement + sum weight thấp "
                            f"({w[0].item():.3f}) → nudge logits về sum."
                        )
                    else:
                        print(f"[INFO] No improvement in {patience} epochs.")
                no_improve_counter = 0

        if ema is not None:
            ema.khoi_phuc(model)
        THONG_TIN_HUAN_LUYEN["so_epoch_da_chay"] = epoch
        if early_stop_patience is not None and so_epoch_khong_tang >= early_stop_patience:
            print(f"[DUNG SOM] {so_epoch_khong_tang} epoch khong cai thien Val Score -> dung o epoch {epoch} "
                  f"(tot nhat: epoch {THONG_TIN_HUAN_LUYEN.get('epoch_tot_nhat')}, {best_val_score:.4f})")
            THONG_TIN_HUAN_LUYEN["dung_som"] = True
            break

    return best_val_score