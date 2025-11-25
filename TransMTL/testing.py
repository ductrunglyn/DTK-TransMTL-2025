# test.py
import os
import logging
import time
from typing import List
import numpy as np
import torch
from rouge_score import rouge_scorer

from data_utils import get_loaders
from TransMTL import TransformerMTL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test")

# ---------------- utility functions ----------------
def load_fasttext_bin_embeddings(word2idx, bin_path, d_model, pad_idx=0):
    try:
        import fasttext
    except ImportError:
        try:
            import fasttext_wheel as fasttext
        except ImportError:
            logger.error("Vui lòng cài đặt thư viện: pip install fasttext (hoặc fasttext-wheel)")
            return None

    if not os.path.exists(bin_path):
        logger.error(f"LỖI: Không tìm thấy file tại '{bin_path}'")
        return None

    logger.info(f"Đang load FastText model từ {bin_path}...")
    fasttext.FastText.eprint = lambda x: None
    ft_model = fasttext.load_model(bin_path)
    
    vec_dim = ft_model.get_dimension()
    if vec_dim != d_model:
        logger.warning(f"CẢNH BÁO: Dimension của model ({vec_dim}) KHÁC d_model ({d_model}).")

    logger.info("Đang tạo ma trận embedding...")
    ft_vocab = set(ft_model.get_words())
    vocab_size = len(word2idx)
    embedding_matrix = np.zeros((vocab_size, d_model), dtype='float32')
    
    exact_cnt = 0
    compound_cnt = 0
    generated_cnt = 0
    
    for word, i in word2idx.items():
        if i == pad_idx: continue 
        if word in ft_vocab:
            embedding_matrix[i] = ft_model.get_word_vector(word)
            exact_cnt += 1
            continue
        if '_' in word:
            subwords = word.split('_')
            valid_subwords_vecs = []
            for sw in subwords:
                if sw in ft_vocab: valid_subwords_vecs.append(ft_model.get_word_vector(sw))
                elif sw.lower() in ft_vocab: valid_subwords_vecs.append(ft_model.get_word_vector(sw.lower()))
            if len(valid_subwords_vecs) == len(subwords):
                embedding_matrix[i] = np.mean(valid_subwords_vecs, axis=0)
                compound_cnt += 1
                continue
        embedding_matrix[i] = ft_model.get_word_vector(word)
        generated_cnt += 1
            
    del ft_model 
    del ft_vocab
    total_loaded = exact_cnt + compound_cnt + generated_cnt
    logger.info(f"Đã tạo vector: {total_loaded}/{vocab_size}")
    return embedding_matrix

def ids_to_text(ids: List[int], idx2word: List[str], pad_idx:int, cls_idx:int=None, sep_idx:int=None) -> str:
    words = []
    for i in ids:
        if i == pad_idx: continue
        if cls_idx is not None and i == cls_idx: continue
        if sep_idx is not None and i == sep_idx: continue
        if 0 <= int(i) < len(idx2word):
            w = idx2word[int(i)]
        else:
            w = "<unk>"
        words.append(w)
    return " ".join(words).strip()

def convert_tags_to_keyphrases(tag_seq: List[int], token_words: List[str]) -> List[str]:
    kws = []
    cur = []
    for tag, word in zip(tag_seq, token_words):
        if tag == 0: 
            if cur: kws.append(" ".join(cur)); cur=[]
        elif tag == 4: 
            if cur: kws.append(" ".join(cur)); cur=[]
            kws.append(word)
        elif tag == 1: 
            if cur: kws.append(" ".join(cur))
            cur = [word]
        elif tag == 2: 
            if cur: cur.append(word)
            else: cur = [word]
        elif tag == 3: 
            if cur: cur.append(word); kws.append(" ".join(cur)); cur=[]
            else: kws.append(word); cur=[]
    if cur: kws.append(" ".join(cur))
    
    out = []
    for k in kws:
        kk = " ".join(k.strip().split()).lower()
        if kk: out.append(kk)
    seen = set(); final = []
    for x in out:
        if x not in seen: final.append(x); seen.add(x)
    return final

def evaluate_keyphrase_lists(preds: List[List[str]], golds: List[List[str]]):
    match = 0; pred_count = 0; gold_count = 0
    for p, g in zip(preds, golds):
        pset = set([x.strip().lower() for x in p])
        gset = set([x.strip().lower() for x in g])
        pred_count += len(pset); gold_count += len(gset)
        match += len(pset & gset)
    precision = match / pred_count if pred_count>0 else 0.0
    recall = match / gold_count if gold_count>0 else 0.0
    f1 = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0
    return {"Precision": precision, "Recall": recall, "F1-score": f1}

# ---------------- main test routine ----------------
def run_test(path_weight, data_path, len_in, len_out, num_workers, batch_size, d_model, pad_idx, 
             pretrained_vec_path, num_layers, num_heads, dff, dropout, freeze_embeddings, mmoe_num_experts, 
             mmoe_expert_hidden, mmoe_gate_hidden, mmoe_dropout, mmoe_use_residual, mmoe_gate_temperature,
             mmoe_residual_scale, ignore_index, device, n_examples=5, use_mmoe=True): # <--- Thêm use_mmoe
    
    logger.info(f"Using device: {device}")
    logger.info(f"Mode: {'MMoE Enabled' if use_mmoe else 'MMoE Disabled (Direct)'}")

    # 1. Load Loaders & Vocab
    _, _, test_loader, vocab_size, pad_idx, word2idx, idx2word, _, _ = get_loaders(data_path, len_in, len_out, 
                                                                                   num_workers, batch_size,
                                                                                   val_ratio=0.1, test_ratio=0.1, 
                                                                                   seed=42, min_freq=3)
    logger.info(f"Loaders ready. vocab_size={vocab_size}, pad_idx={pad_idx}")

    # 2. Load Pre-trained Embeddings
    emb_matrix = load_fasttext_bin_embeddings(word2idx, pretrained_vec_path, d_model, pad_idx)

    # 3. Instantiate Model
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
        use_mmoe=use_mmoe # <--- Truyền tham số vào model
    )
    model = model.to(device)

    # 4. Load Checkpoint
    if not os.path.exists(path_weight):
        raise FileNotFoundError(f"Checkpoint not found: {path_weight}")
    
    logger.info(f"Loading checkpoint: {path_weight}")
    state = torch.load(path_weight, map_location=device)
    
    new_state = {}
    for k,v in state.items():
        if k.startswith("module."): new_state[k[7:]] = v
        else: new_state[k] = v
    
    # Bỏ qua lỗi nếu model trong checkpoint khác cấu trúc (ví dụ MMoE vs No-MMoE)
    # Nhưng tốt nhất là cấu trúc phải khớp
    model.load_state_dict(new_state, strict=False) 
    model.eval()

    # 5. Metrics Setup
    scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=False)
    rouge1_list = []; rouge2_list = []; rougel_list = []
    all_pred_kws = []; all_gold_kws = []

    total_sum_loss = 0.0
    total_key_loss = 0.0
    n_samples = 0

    logger.info("Running evaluation on test set...")
    start = time.time()
    
    # --- TESTING LOOP ---
    with torch.no_grad():
        for batch in test_loader:
            src, tgt_sum, attn, labels = batch
            src = src.to(device); tgt_sum = tgt_sum.to(device); labels = labels.to(device)

            # Forward
            out = model(inp=src, tar=tgt_sum, labels=labels, task="both", training=False)
            
            logits = out.get("summary_logits")
            key_nll = out.get("key_nll", torch.tensor(0.0, device=device))
            key_decoded = out.get("key_decoded") 
            key_dec_np = key_decoded.cpu().numpy() if key_decoded is not None else None

            # Generation (Beam Search)
            gen_ids_list = model.beam_search_generate_batch(
                src, 
                max_len=model.max_len_out, 
                beam_size=5,           
                len_penalty=1.0,       
                n_gram_block=3         
            )

            src_np = src.cpu().numpy()
            tgt_np = tgt_sum.cpu().numpy()
            B = src_np.shape[0]

            for i in range(B):
                token_ids = src_np[i].tolist()
                token_words = [ idx2word[idx] if 0 <= int(idx) < len(idx2word) else "<unk>" for idx in token_ids if idx != pad_idx ]

                ref_ids = tgt_np[i].tolist()
                if model.cls_idx is not None and len(ref_ids) > 0 and ref_ids[0] == model.cls_idx:
                    ref_body = ref_ids[1:]
                else:
                    ref_body = ref_ids
                ref_text = ids_to_text(ref_body, idx2word, pad_idx, cls_idx=model.cls_idx, sep_idx=model.sep_idx)

                pred_ids = gen_ids_list[i].tolist() if isinstance(gen_ids_list[i], np.ndarray) else gen_ids_list[i]
                if model.cls_idx is not None and len(pred_ids) > 0 and pred_ids[0] == model.cls_idx:
                    pred_body = pred_ids[1:]
                else:
                    pred_body = pred_ids
                pred_text = ids_to_text(pred_body, idx2word, pad_idx, cls_idx=model.cls_idx, sep_idx=model.sep_idx)

                try:
                    sc = scorer.score(ref_text, pred_text)
                    rouge1_list.append(sc["rouge1"].fmeasure)
                    rouge2_list.append(sc["rouge2"].fmeasure)
                    rougel_list.append(sc["rougeL"].fmeasure)
                except Exception: pass

                if key_dec_np is not None:
                    decoded_seq = key_dec_np[i].tolist()
                    pred_tags = [ int(x) for x in decoded_seq[:len(token_words)] ]
                    pred_kws = convert_tags_to_keyphrases(pred_tags, token_words)
                else:
                    pred_kws = []

                label_row = labels.cpu().numpy()[i].tolist()
                gold_tags = []
                for pos in range(min(len(token_words), len(label_row))):
                    v = label_row[pos]
                    gold_tags.append(0 if v == ignore_index else int(v))
                gold_kws = convert_tags_to_keyphrases(gold_tags, token_words)

                all_pred_kws.append(pred_kws)
                all_gold_kws.append(gold_kws)
                n_samples += 1

            if logits is not None:
                if logits.size(1) >= 2:
                    pred_logits = logits[:, :-1, :].contiguous()
                    gold_targets = tgt_sum[:, 1: 1 + pred_logits.size(1)].to(pred_logits.device)
                else:
                    pred_logits = logits.contiguous()
                    gold_targets = tgt_sum[:, 1: 1 + pred_logits.size(1)].to(pred_logits.device)
                
                tgt = gold_targets.clone()
                tgt[tgt == pad_idx] = ignore_index
                loss_fn = torch.nn.CrossEntropyLoss(ignore_index=ignore_index, reduction="sum")
                loss_val = loss_fn(pred_logits.reshape(-1, pred_logits.size(-1)), tgt.reshape(-1))
                non_ignored = int((tgt.reshape(-1) != ignore_index).sum().item())
                batch_sum_loss = float(loss_val.item() / non_ignored) if non_ignored>0 else 0.0
            else:
                batch_sum_loss = 0.0

            batch_key_loss = float(key_nll.item()) if isinstance(key_nll, torch.Tensor) else float(key_nll)
            total_sum_loss += batch_sum_loss * B
            total_key_loss += batch_key_loss * B

    elapsed = time.time() - start
    logger.info(f"Evaluation finished in {elapsed:.1f}s on {n_samples} samples.")

    rouge1 = float(np.mean(rouge1_list)) if rouge1_list else 0.0
    rouge2 = float(np.mean(rouge2_list)) if rouge2_list else 0.0
    rougel = float(np.mean(rougel_list)) if rougel_list else 0.0

    key_metrics = evaluate_keyphrase_lists(all_pred_kws, all_gold_kws)
    avg_sum_loss = total_sum_loss / n_samples if n_samples>0 else 0.0
    avg_key_loss = total_key_loss / n_samples if n_samples>0 else 0.0

    logger.info("=== FINAL TEST RESULTS ===")
    logger.info(f"Mode: {'MMoE' if use_mmoe else 'Direct'}")
    logger.info(f"Avg Summary Loss: {avg_sum_loss:.4f}")
    logger.info(f"Avg Key Loss: {avg_key_loss:.4f}")
    logger.info(f"ROUGE-1: {rouge1:.4f}")
    logger.info(f"ROUGE-2: {rouge2:.4f}")
    logger.info(f"ROUGE-L: {rougel:.4f}")
    logger.info(f"Keyphrase F1: {key_metrics['F1-score']:.4f} (P: {key_metrics['Precision']:.4f}, R: {key_metrics['Recall']:.4f})")

    result_txt_path = path_weight.replace('.pt', '_test_results.txt')
    with open(result_txt_path, 'w', encoding='utf-8') as f:
        f.write(f"=== FINAL TEST RESULTS ({'MMoE' if use_mmoe else 'Direct'}) ===\n")
        f.write(f"Avg Summary Loss: {avg_sum_loss:.4f}\n")
        f.write(f"Avg Key Loss: {avg_key_loss:.4f}\n")
        f.write(f"ROUGE-1: {rouge1:.4f}\n")
        f.write(f"ROUGE-2: {rouge2:.4f}\n")
        f.write(f"ROUGE-L: {rougel:.4f}\n")
        f.write(f"Keyphrase F1: {key_metrics['F1-score']:.4f} (P: {key_metrics['Precision']:.4f}, R: {key_metrics['Recall']:.4f})\n")
