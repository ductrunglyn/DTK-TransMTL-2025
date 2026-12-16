# tester.py
from . import paths
import logging
import time
import numpy as np
import torch
from rouge_score import rouge_scorer

from .data_utils import get_loaders, get_loaders_presplit, subword_labels_to_word_labels
# FIX: đổi TransMTL_v2 → TransMTL
from .model import TransformerMTL
from .preprocessing import load_fasttext_bin_embeddings, seed_everything, ids_to_text, convert_tags_to_keyphrases
# FIX: đổi utils_v2 → utils  +  thêm compute_summary_loss_from_logprobs
from .utils import (
    compute_summary_loss_from_logits,
    compute_summary_loss_from_logprobs,   # FIX 4: cần cho copy mechanism
    subword_labels_to_word_labels_fallback,
    load_checkpoint_state,
    ensure_decoder_sos,
)

seed_everything(42)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test")


# ============================================================
#  FIX 2: Decode ids → text dùng tokenizer.decode() (BPE-aware)
# ============================================================
def _decode_ids_to_text(ids, tokenizer, idx2word, pad_idx, cls_idx, sep_idx, cat_eos=True):
    """
    Ưu tiên tokenizer.decode() để xử lý đúng byte-level BPE prefix (Ġ).
    Tránh lỗi: "ng" + "ày" → "ng ày" thay vì "ngày".
    Fallback về ids_to_text() khi tokenizer không có sẵn.
    """
    # SUA 18/11 (chep tu TransMTL_FKD, P1 08/10): CAT tai <eos> dau tien truoc
    # khi loc. Truoc day ham chi LOC ky hieu <eos> nen moi token beam search sinh
    # sau <eos> (beam da xong van tiep tuc noi token) lot vao van ban tom tat.
    # Chuoi vang chi co mot <eos> o cuoi nen khong doi.
    # cat_eos=False chi dung de tai tao cach cham cu khi doi chieu.
    ids = list(ids)
    if cat_eos and sep_idx is not None:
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
    # fallback
    return ids_to_text(filtered, idx2word, pad_idx, cls_idx, sep_idx)


# ============================================================
#  FIX 4: Chọn loss function phù hợp (CE vs NLL)
# ============================================================
def _compute_summary_loss(out, tgt_sum, pad_idx, ignore_index, label_smoothing, device):
    """
    Dùng NLLLoss khi copy mechanism bật (summary_log_probs có sẵn).
    Dùng CrossEntropyLoss khi chỉ có summary_logits.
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
#  run_test
# ============================================================
def run_test(path_weight, data_path, len_in, len_out, num_workers, batch_size, d_model, pad_idx,
             pretrained_vec_path, num_layers, num_heads, dff, dropout, freeze_embeddings, mmoe_num_experts,
             mmoe_expert_hidden, mmoe_gate_hidden, mmoe_dropout, mmoe_use_residual, mmoe_gate_temperature,
             mmoe_residual_scale, ignore_index, device, use_mmoe, use_synonym, synonym_path, size_vocab,
             # Ten tep ket qua: <checkpoint>_<result_suffix>_results.txt
             result_suffix="test",
             # Ghi du doan tung bai (pickle) de doi chieu / bootstrap ngoai tuyen
             dump_preds_path=None,
             # THEM 18/11/2026: cham tren data_split cua FKD (test.csv), vang tu khoa = TOAN BO cleaned_keywords
             split_dir=None, tokenizer_dir=paths.TOKENIZER_DIR,
             # THEM 19/11/2026 — nang cap muc 2–3 (chi dung voi split_dir):
             giai_ma_am_tiet=False, o_bias=0.0, chon_o_bias_val=False):

    # FIX 2: lấy tokenizer từ dataset object (ds ở vị trí cuối)
    if split_dir is not None:
        _, val_loader, test_loader, vocab, pad_idx, word2idx, idx2word, _, ds, ds_va, ds_te = get_loaders_presplit(
            split_dir, len_in, len_out, num_workers, batch_size,
            tokenizer_dir=tokenizer_dir, vocab_size=size_vocab, min_frequency=3, chi_test=True,
            kem_val=chon_o_bias_val,
        )
    else:
        ds_te = None
        _, _, test_loader, vocab, pad_idx, word2idx, idx2word, _, ds = get_loaders(
            data_path, len_in, len_out, num_workers, batch_size,
            val_ratio=0.2, test_ratio=0.2, seed=42, min_freq=3, vocab_size=size_vocab
        )
    tokenizer = getattr(ds, "tokenizer", None)
    if tokenizer is None:
        logger.warning("Tokenizer not found in dataset — ROUGE sẽ dùng fallback ids_to_text.")

    emb_matrix = None
    if pretrained_vec_path is not None:
        emb_matrix = load_fasttext_bin_embeddings(
            word2idx, pretrained_vec_path, d_model, pad_idx, use_synonym, synonym_path
        )

    # FIX 4 + FIX 6: thêm use_copy=True
    model = TransformerMTL(
        num_layers=num_layers, d_model=d_model, num_heads=num_heads, dff=dff,
        max_len_in=len_in, max_len_out=len_out, dropout=dropout,
        emb_matrix=emb_matrix, word2idx=word2idx, idx2word=idx2word, num_key_labels=5,
        freeze_embeddings=freeze_embeddings,
        mmoe_num_experts=mmoe_num_experts,
        mmoe_expert_hidden=mmoe_expert_hidden,
        mmoe_gate_hidden=mmoe_gate_hidden,
        mmoe_dropout=mmoe_dropout,
        mmoe_use_residual=mmoe_use_residual,
        mmoe_gate_temperature=mmoe_gate_temperature,
        mmoe_residual_scale=mmoe_residual_scale,
        use_mmoe=use_mmoe,
        use_copy=True,    # FIX 4: phải khớp với lúc train
    )
    model = model.to(device)

    state = load_checkpoint_state(path_weight, device)
    _missing, _unexpected = model.load_state_dict(state, strict=False)
    # SUA 18/11: strict=False tung im lang bo qua tham so lech cau hinh -> bao ra.
    if _missing or _unexpected:
        logger.warning(f"Checkpoint KHONG khop mo hinh: thieu {list(_missing)[:5]} "
                       f"(tong {len(_missing)}), thua {list(_unexpected)[:5]} (tong {len(_unexpected)})")
    else:
        logger.info("Checkpoint khop mo hinh: khong thieu, khong thua tham so.")
    model.eval()

    # THEM 19/11: chon o_bias tren VAL (test chi chay mot lan voi gia tri da chon)
    from . import training_extras as NC
    bang_o_bias = None
    if chon_o_bias_val:
        o_bias, bang_o_bias = NC.chon_o_bias(model, val_loader, [list(g) for g in ds_va.keywords_text],
                                             ds.tokenizer, pad_idx, device)
        for _b, _r in bang_o_bias.items():
            logger.info(f"[VAL o_bias {_b:.2f}] P {_r['P']:.4f} R {_r['R']:.4f} F1 {_r['F1']:.4f} | {_r['cum_moi_bai']:.2f} cum/bai")
        logger.info(f"[VAL] chon o_bias = {o_bias}")
    kw_at_b0 = []; kw_at_b = []

    # SUA 18/11: bo tach am tiet tieng Viet — bo mac dinh cua rouge_score xoa chu co dau.
    from .evaluation import tao_rouge_scorer
    scorer       = tao_rouge_scorer(["rouge1", "rouge2", "rougeL"])
    rouge1_list  = []; rouge2_list = []; rougel_list = []
    dump_records = [] if dump_preds_path else None
    all_pred_kws = []; all_gold_kws = []
    all_pred_sums = []; all_src_texts = []
    total_sum_loss = 0.0; total_key_loss = 0.0; n_samples = 0

    logger.info("Running evaluation on test set...")
    start = time.time()

    with torch.no_grad():
        for batch in test_loader:
            if len(batch) == 7:
                src, tgt_sum, attn, labels, raw_texts, token_maps, word_texts = batch
            else:
                src, tgt_sum, attn, labels = batch[:4]
                raw_texts = None; token_maps = None; word_texts = None

            src    = src.to(device); tgt_sum = tgt_sum.to(device); labels = labels.to(device)
            B_cur  = src.size(0)

            # Đảm bảo target có SOS để tính loss chuẩn như lúc train
            tgt_sum_sos = ensure_decoder_sos(tgt_sum, model, device)
            out = model(inp=src, tar=tgt_sum_sos, labels=labels, task="both", training=False)
            key_nll = out.get("key_nll", 0.0)

            # FIX 3 + FIX 5: Beam search (auto-regressive, có copy mechanism)
            # Fallback đúng: dùng greedy_decode_batch thay vì teacher-forced argmax
            gen_ids_list = None
            try:
                gen_ids_list = model.beam_search_generate_batch(
                    src, model.max_len_out, beam_size=3, len_penalty=0.6, n_gram_block=3
                )
            except Exception as e:
                logger.debug(f"Beam search failed → fallback greedy: {e}")
                try:
                    # FIX 5: dùng greedy auto-regressive (không phải teacher-forced argmax)
                    gen_ids_list = model.greedy_decode_batch(src, max_len=model.max_len_out)
                except Exception as e2:
                    logger.debug(f"Greedy decode also failed: {e2}")
                    gen_ids_list = [[] for _ in range(B_cur)]

            key_decoded = out.get("key_decoded")
            if key_decoded is not None and isinstance(key_decoded, torch.Tensor):
                key_decoded = key_decoded.cpu().numpy()
            dec_b = (NC.giai_ma_crf(model, out["key_emissions"], src, pad_idx, o_bias)
                     if (giai_ma_am_tiet and o_bias) else None)

            tgt_np = tgt_sum_sos.cpu().numpy()

            for i in range(B_cur):
                if word_texts is not None:
                    token_words = word_texts[i]
                else:
                    token_ids   = src.cpu().numpy()[i].tolist()
                    token_words = [
                        idx2word[int(idx)] if 0 <= int(idx) < len(idx2word) else "<unk>"
                        for idx in token_ids if int(idx) != pad_idx
                    ]
                num_words = len(token_words)

                subword_len = len(token_maps[i]) if token_maps is not None else src.size(1)

                # FIX 2: reference text dùng tokenizer.decode()
                ref_ids  = tgt_np[i].tolist()
                ref_text = _decode_ids_to_text(
                    ref_ids, tokenizer, idx2word, pad_idx, model.cls_idx, model.sep_idx
                )

                # FIX 2: predicted text dùng tokenizer.decode()
                gen_seq  = gen_ids_list[i] if i < len(gen_ids_list) else []
                pred_ids = list(gen_seq) if isinstance(gen_seq, (list, tuple, np.ndarray)) else []
                pred_text = _decode_ids_to_text(
                    pred_ids, tokenizer, idx2word, pad_idx, model.cls_idx, model.sep_idx
                )

                # ROUGE
                _r1 = _r2 = _rl = None
                try:
                    score = scorer.score(ref_text, pred_text)
                    _r1, _r2, _rl = (score["rouge1"].fmeasure,
                                     score["rouge2"].fmeasure,
                                     score["rougeL"].fmeasure)
                    rouge1_list.append(_r1)
                    rouge2_list.append(_r2)
                    rougel_list.append(_rl)
                except Exception as e:
                    logger.debug(f"ROUGE scoring failed sample {i}: {e}")

                # KEY: map subword → word-level
                if key_decoded is not None:
                    sub_pred = [int(x) for x in key_decoded[i][:subword_len]]
                else:
                    sub_pred = []
                label_row = labels.cpu().numpy()[i].tolist()
                sub_gold  = [int(x) for x in label_row[:subword_len]]

                if token_maps is not None and num_words > 0:
                    token_map = token_maps[i]
                    if not token_map:
                        token_map = list(range(subword_len))
                    try:
                        if callable(subword_labels_to_word_labels):
                            word_pred_labels = subword_labels_to_word_labels(
                                sub_pred, token_map, num_words
                            ) if sub_pred else [0] * num_words
                            word_gold_labels = subword_labels_to_word_labels(
                                sub_gold, token_map, num_words
                            )
                        else:
                            raise Exception("not callable")
                    except Exception:
                        word_pred_labels = subword_labels_to_word_labels_fallback(
                            sub_pred, token_map, num_words
                        ) if sub_pred else [0] * num_words
                        word_gold_labels = subword_labels_to_word_labels_fallback(
                            sub_gold, token_map, num_words
                        )
                else:
                    word_pred_labels = sub_pred[:num_words] if sub_pred else []
                    word_gold_labels = sub_gold[:num_words]

                all_pred_kws.append(
                    convert_tags_to_keyphrases(word_pred_labels, token_words) if word_pred_labels else []
                )
                all_gold_kws.append(
                    convert_tags_to_keyphrases(word_gold_labels, token_words) if word_gold_labels else []
                )
                if giai_ma_am_tiet:
                    _offs = NC.offsets_cua(tokenizer, raw_texts[i], subword_len)
                    kw_at_b0.append(NC.giai_ma_cum_am_tiet(sub_pred, _offs, raw_texts[i]) if sub_pred else [])
                    kw_at_b.append(NC.giai_ma_cum_am_tiet(list(dec_b[i][:subword_len]), _offs, raw_texts[i])
                                   if dec_b is not None else kw_at_b0[-1])
                all_pred_sums.append(pred_text)
                all_src_texts.append(" ".join(token_words) if token_words else "")
                if dump_records is not None:
                    dump_records.append({
                        "pred_sum": pred_text,
                        # ban KHONG cat <eos> (cach cu) — chi de doi chieu
                        "pred_sum_khong_cat_eos": _decode_ids_to_text(
                            pred_ids, tokenizer, idx2word, pad_idx,
                            model.cls_idx, model.sep_idx, cat_eos=False),
                        "ref_sum": ref_text,
                        "r1": _r1, "r2": _r2, "rl": _rl,
                        "pred_kws": all_pred_kws[-1], "gold_kws": all_gold_kws[-1],
                    })
                n_samples += 1

            # FIX 4: tính summary loss dùng _compute_summary_loss (hỗ trợ copy)
            batch_sum_loss = float(
                _compute_summary_loss(
                    out, tgt_sum_sos, pad_idx, ignore_index,
                    label_smoothing=0.0, device=device
                ).item()
            )
            batch_key_loss = float(key_nll.item()) if isinstance(key_nll, torch.Tensor) else float(key_nll)
            total_sum_loss += batch_sum_loss * B_cur
            total_key_loss += batch_key_loss * B_cur

    # ---- THEM 18/11/2026: cham giong FKD tren data_split -------------------------------
    ket_qua_fkd = None
    if ds_te is not None:
        import json as _json
        from .evaluation import evaluate_keyphrase_full, novel_ngram_ratio, evaluate_keyphrase_lists as _ekl
        assert n_samples == len(ds_te.keywords_text), "test loader phai giu thu tu (shuffle=False)"
        gold_full = [list(g) for g in ds_te.keywords_text]
        # Cum du doan lay theo tu tach bang khoang trang nen co the dinh dau cau ("Mỹ,").
        # Ban "bo_dau_cau" chi bo dau cau O HAI DAU cum (nhu normalize_keyword_for_matching
        # khi gan nhan) — xu ly dau ra cua mo hinh, khong doi thuoc do.
        _DC = " \"'“”‘’(),.:;!?—-[]{}<>…"
        pred_bdc = [[x for x in (k.strip(_DC) for k in ks) if x] for ks in all_pred_kws]
        k_tho = evaluate_keyphrase_full(all_pred_kws, gold_full, all_src_texts)
        k_bdc = evaluate_keyphrase_full(pred_bdc, gold_full, all_src_texts)
        k_nhan = _ekl(all_pred_kws, all_gold_kws)   # vang tu nhan BIOES (cach v3 cu)
        nov = {f"novel-{n}gram": float(np.mean([novel_ngram_ratio(p, s_, n) for p, s_ in zip(all_pred_sums, all_src_texts)]))
               for n in (1, 2, 3)}
        r = {"ROUGE-1": float(np.mean(rouge1_list)), "ROUGE-2": float(np.mean(rouge2_list)),
             "ROUGE-L": float(np.mean(rougel_list)), "n": n_samples, **nov}
        nang_cap = {}
        if giai_ma_am_tiet:
            k_at0 = evaluate_keyphrase_full(kw_at_b0, gold_full, all_src_texts)
            k_atb = evaluate_keyphrase_full(kw_at_b, gold_full, all_src_texts)
            nang_cap = {
                "tu_khoa_am_tiet_o_bias_0": k_at0,
                "tu_khoa_am_tiet_o_bias_chon": k_atb,
                "o_bias_chon_tren_val": o_bias,
                "bang_o_bias_val": {str(k): v for k, v in (bang_o_bias or {}).items()},
                "Combined_am_tiet_o_bias_chon": (r["ROUGE-L"] + k_atb["micro"]["F1-score"]) / 2,
                "Combined_am_tiet_o_bias_0": (r["ROUGE-L"] + k_at0["micro"]["F1-score"]) / 2,
                "cum_moi_bai_o_bias_chon": float(np.mean([len(x) for x in kw_at_b])),
                "ty_le_bai_khong_co_cum": float(np.mean([len(x) == 0 for x in kw_at_b])),
            }
            logger.info(f"[NANG CAP] Key-F1 am tiet o_bias 0: {k_at0['micro']['F1-score']:.4f} | "
                        f"o_bias {o_bias}: {k_atb['micro']['F1-score']:.4f} "
                        f"(P {k_atb['micro']['Precision']:.4f} R {k_atb['micro']['Recall']:.4f}) | "
                        f"Combined {nang_cap['Combined_am_tiet_o_bias_chon']:.4f}")
        ket_qua_fkd = {
            **nang_cap,
            "tom_tat": r,
            "tu_khoa_vang_day_du": k_tho,
            "tu_khoa_vang_day_du_bo_dau_cau": k_bdc,
            "tu_khoa_vang_tu_nhan_BIOES": k_nhan,
            "Combined": (r["ROUGE-L"] + k_tho["micro"]["F1-score"]) / 2,
            "Combined_bo_dau_cau": (r["ROUGE-L"] + k_bdc["micro"]["F1-score"]) / 2,
            "checkpoint": path_weight, "use_mmoe": use_mmoe, "use_synonym": use_synonym,
        }
        with open(path_weight.replace(".pt", f"_{result_suffix}_results.json"), "w", encoding="utf-8") as _f:
            _json.dump(ket_qua_fkd, _f, ensure_ascii=False, indent=2)
        if dump_records is not None:
            for _k, (_rec, _g, _pb) in enumerate(zip(dump_records, gold_full, pred_bdc)):
                _rec["gold_kws_day_du"] = _g
                _rec["pred_kws_bo_dau_cau"] = _pb
                if giai_ma_am_tiet:
                    _rec["pred_kws_am_tiet_o_bias_0"] = kw_at_b0[_k]
                    _rec["pred_kws_am_tiet_o_bias_chon"] = kw_at_b[_k]
        logger.info(f"[FKD] R-1 {r['ROUGE-1']:.4f} R-2 {r['ROUGE-2']:.4f} R-L {r['ROUGE-L']:.4f} | "
                    f"Key-F1 day du {k_tho['micro']['F1-score']:.4f} (bo dau cau {k_bdc['micro']['F1-score']:.4f}) | "
                    f"Key-F1 vang tu nhan {k_nhan['F1-score']:.4f}")

    if dump_records is not None:
        import pickle as _pkl
        with open(dump_preds_path, "wb") as _f:
            _pkl.dump({"model": path_weight, "records": dump_records}, _f)
        logger.info(f"Đã ghi {len(dump_records)} dự đoán/mẫu → {dump_preds_path}")

    elapsed = time.time() - start
    logger.info(f"Evaluation finished in {elapsed:.1f}s on {n_samples} samples.")

    rouge1 = float(np.mean(rouge1_list)) if rouge1_list else 0.0
    rouge2 = float(np.mean(rouge2_list)) if rouge2_list else 0.0
    rougel = float(np.mean(rougel_list)) if rougel_list else 0.0

    from .evaluation import evaluate_keyphrase_lists
    key_metrics  = evaluate_keyphrase_lists(all_pred_kws, all_gold_kws)
    avg_sum_loss = total_sum_loss / n_samples if n_samples > 0 else 0.0
    avg_key_loss = total_key_loss / n_samples if n_samples > 0 else 0.0

    logger.info("=== FINAL TEST RESULTS ===")
    logger.info(f"Mode: {'MMoE' if use_mmoe else 'Direct'} | Copy: ON")
    logger.info(f"Avg Summary Loss: {avg_sum_loss:.4f}")
    logger.info(f"Avg Key Loss:     {avg_key_loss:.4f}")
    logger.info(f"ROUGE-1: {rouge1:.4f}")
    logger.info(f"ROUGE-2: {rouge2:.4f}")
    logger.info(f"ROUGE-L: {rougel:.4f}")
    logger.info(
        f"Keyphrase F1: {key_metrics['F1-score']:.4f} "
        f"(P: {key_metrics['Precision']:.4f}, R: {key_metrics['Recall']:.4f})"
    )

    result_txt_path = path_weight.replace(".pt", f"_{result_suffix}_results.txt")
    with open(result_txt_path, "w", encoding="utf-8") as f:
        f.write(f"=== FINAL TEST RESULTS ({'MMoE' if use_mmoe else 'Direct'} | Copy: ON) ===\n")
        f.write("# Danh gia da sua 18/11: ROUGE tach am tiet tieng Viet + cat tai <eos> dau tien\n")
        f.write(f"# So bai test: {n_samples}\n")
        f.write(f"Avg Summary Loss: {avg_sum_loss:.4f}\n")
        f.write(f"Avg Key Loss:     {avg_key_loss:.4f}\n")
        f.write(f"ROUGE-1: {rouge1:.4f}\n")
        f.write(f"ROUGE-2: {rouge2:.4f}\n")
        f.write(f"ROUGE-L: {rougel:.4f}\n")
        f.write(
            f"Keyphrase F1: {key_metrics['F1-score']:.4f} "
            f"(P: {key_metrics['Precision']:.4f}, R: {key_metrics['Recall']:.4f})\n"
        )

    return {
        "avg_sum_loss": avg_sum_loss,
        "avg_key_loss": avg_key_loss,
        "rouge1": rouge1,
        "rouge2": rouge2,
        "rougeL": rougel,
        "key_metrics": key_metrics,
        "n_samples": n_samples,
        "ket_qua_fkd": ket_qua_fkd,
    }