# train.py
import os
import time
import json
from typing import List, Optional
import numpy as np
import torch
import random
import torch.nn as nn
from torch.optim import AdamW
from rouge_score import rouge_scorer

from data_utils import get_loaders
from TransMTL import TransformerMTL

# --- 0. HÀM CỐ ĐỊNH SEED ---
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"🔒 Đã cố định Seed = {seed}")

# --- Helper Functions ---
# 1. Hàm load .bin (FastText) - ĐÃ CẬP NHẬT XỬ LÝ SYNONYM
def load_fasttext_bin_embeddings(word2idx, bin_path, d_model, pad_idx=0, use_synonym=False, synonym_path=None):
    try:
        import fasttext
    except ImportError:
        try:
            import fasttext_wheel as fasttext
        except ImportError:
            print("⚠️ Lỗi import fasttext. Vui lòng cài đặt.")
            return None

    if not os.path.exists(bin_path):
        print(f"⚠️ LỖI: Không tìm thấy file vector tại '{bin_path}'")
        return None

    print(f"⏳ Đang load FastText model từ {bin_path}...")
    fasttext.FastText.eprint = lambda x: None
    ft_model = fasttext.load_model(bin_path)
    
    vec_dim = ft_model.get_dimension()
    if vec_dim != d_model:
        print(f"⚠️ CẢNH BÁO: Dimension model ({vec_dim}) KHÁC d_model ({d_model}).")

    print("🚀 Đang tạo ma trận embedding cơ sở...")
    ft_vocab = set(ft_model.get_words())
    vocab_size = len(word2idx)
    embedding_matrix = np.zeros((vocab_size, d_model), dtype='float32')
    
    exact_cnt = 0
    compound_cnt = 0
    generated_cnt = 0
    
    # --- BƯỚC 1: Tạo vector cơ bản ---
    for word, i in word2idx.items():
        if i == pad_idx: continue 
        
        # Ưu tiên 1: Chính xác
        if word in ft_vocab:
            embedding_matrix[i] = ft_model.get_word_vector(word)
            exact_cnt += 1
            continue
            
        # Ưu tiên 2: Từ ghép (dấu _)
        if '_' in word:
            subwords = word.split('_')
            valid_vecs = []
            for sw in subwords:
                if sw in ft_vocab: valid_vecs.append(ft_model.get_word_vector(sw))
                elif sw.lower() in ft_vocab: valid_vecs.append(ft_model.get_word_vector(sw.lower()))
            
            if len(valid_vecs) == len(subwords):
                embedding_matrix[i] = np.mean(valid_vecs, axis=0)
                compound_cnt += 1
                continue

        # Ưu tiên 3: Generated
        embedding_matrix[i] = ft_model.get_word_vector(word)
        generated_cnt += 1
            
    # Giải phóng RAM FastText
    del ft_model 
    del ft_vocab

    total_loaded = exact_cnt + compound_cnt + generated_cnt
    print(f"✅ Đã tạo vector: {total_loaded}/{vocab_size}")
    print(f"📊 Thống kê chi tiết chất lượng Vector:")
    print(f"   🔹 Tuyệt đối (Exact Match):   {exact_cnt} từ ({(exact_cnt/total_loaded)*100:.1f}%) - Tốt nhất")
    print(f"   🔹 Từ ghép (Compositional):   {compound_cnt} từ ({(compound_cnt/total_loaded)*100:.1f}%) - Rất tốt")
    print(f"   🔸 Tự sinh (Generated):       {generated_cnt} từ ({(generated_cnt/total_loaded)*100:.1f}%) - Khá")

    # --- BƯỚC 2: Xử lý Từ Đồng Nghĩa (Nếu được bật) ---
    if use_synonym:
        if synonym_path and os.path.exists(synonym_path):
            print(f"🔄 Đang đồng bộ hóa vector cho từ đồng nghĩa từ: {synonym_path}")
            try:
                with open(synonym_path, 'r', encoding='utf-8') as f:
                    synonym_dict = json.load(f)
                
                synonym_groups_processed = 0
                
                for main_word, synonyms in synonym_dict.items():
                    # 1. Tạo nhóm từ
                    group_raw = [main_word] + synonyms
                    
                    # 2. Chuẩn hóa (thêm dấu _ để khớp với VnCoreNLP)
                    group_indices = []
                    for w in group_raw:
                        w_clean = w.strip()
                        variants = [
                            w_clean, 
                            w_clean.replace(' ', '_'), 
                            w_clean.replace(' ', '_').lower(),
                            w_clean.replace(' ', '_').capitalize(),
                            w_clean.lower()
                        ]
                        
                        for v in variants:
                            if v in word2idx:
                                group_indices.append(word2idx[v])
                    
                    # Loại bỏ trùng lặp
                    group_indices = list(set(group_indices))
                    
                    # 3. Đồng bộ vector nếu nhóm có >= 2 từ trong vocab
                    if len(group_indices) > 1:
                        # Lấy các vector hiện tại
                        vectors = embedding_matrix[group_indices]
                        # Tính trung bình
                        mean_vector = np.mean(vectors, axis=0)
                        # Gán ngược lại
                        embedding_matrix[group_indices] = mean_vector
                        synonym_groups_processed += 1
                
                print(f"✅ Đã đồng bộ hóa vector cho {synonym_groups_processed} nhóm từ đồng nghĩa.")
                
            except Exception as e:
                print(f"⚠️ Lỗi khi xử lý file đồng nghĩa: {e}")
        else:
            print(f"⚠️ CẢNH BÁO: Bật use_synonym nhưng không tìm thấy file tại '{synonym_path}'")
    else:
        print("ℹ️ Chế độ đồng nghĩa: TẮT")

    return embedding_matrix

def ids_to_text(ids: List[int], idx2word: List[str], pad_idx: int, cls_idx: Optional[int] = None, sep_idx: Optional[int] = None) -> str:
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

def summary_loss_from_logits(logits, targets, pad_idx, ignore_index, label_smoothing):
    device = logits.device
    B, T_pred, V = logits.size()
    if targets.size(1) < T_pred:
        pad_more = torch.full((targets.size(0), T_pred - targets.size(1)), pad_idx, dtype=targets.dtype, device=device)
        targets = torch.cat([targets.to(device), pad_more], dim=1)
    elif targets.size(1) > T_pred:
        targets = targets[:, :T_pred].to(device)

    tgt = targets.clone().to(device)
    tgt[tgt == pad_idx] = ignore_index
    logits_flat = logits.reshape(-1, V)
    tgt_flat = tgt.reshape(-1)
    
    loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction="sum", label_smoothing=label_smoothing)
    loss = loss_fn(logits_flat, tgt_flat)
    non_ignored = int((tgt_flat != ignore_index).sum().item())
    if non_ignored == 0: return torch.tensor(0.0, device=device)
    return loss / non_ignored

def convert_tags_to_keyphrases(tag_seq: List[int], token_words: List[str]) -> List[str]:
    kws = []
    cur = []
    for tag, word in zip(tag_seq, token_words):
        if tag == 0: 
            if cur: kws.append(" ".join(cur)); cur = []
        elif tag == 4:
            if cur: kws.append(" ".join(cur)); cur = []
            kws.append(word)
        elif tag == 1:
            if cur: kws.append(" ".join(cur))
            cur = [word]
        elif tag == 2:
            if cur: cur.append(word)
            else: cur = [word] 
        elif tag == 3:
            if cur: cur.append(word); kws.append(" ".join(cur)); cur = []
            else: kws.append(word); cur = []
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
        pred_count += len(pset)
        gold_count += len(gset)
        match += len(pset & gset)
    precision = match / pred_count if pred_count > 0 else 0.0
    recall = match / gold_count if gold_count > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"Precision": precision, "Recall": recall, "F1-score": f1}

# --- Main Training Function ---
def train_model(data_path, save_score_path, save_loss_path, pad_idx, label_smoothing, pretrained_vec_path, num_layers, d_model, 
                num_heads, dff, len_in, len_out, dropout, freeze_embeddings, mmoe_num_experts, mmoe_expert_hidden, mmoe_gate_hidden, 
                mmoe_dropout, mmoe_use_residual, mmoe_gate_temperature, mmoe_residual_scale, lr, weight_decay,
                num_epochs, warmup_mmoe, warmup_key, alpha_sum, alpha_key_base, entropy_lambda, clip_norm, ignore_index, 
                num_workers, batch_size, use_mmoe, device, use_synonym, synonym_path):
    # --- 1. Cố định SEED ---
    seed_everything(42) # Bạn có thể lấy seed từ config nếu muốn
    print(f"Using device: {device}")

    train_loader, val_loader, _, vocab_size, pad_idx, word2idx, idx2word, _, _ = get_loaders(data_path, len_in, len_out, 
                                                                                             num_workers, batch_size,
                                                                                             val_ratio=0.1, test_ratio=0.1, 
                                                                                             seed=42, min_freq=3)
    print(f"Loaders ready. vocab_size={vocab_size}, pad_idx={pad_idx}")

    # Tự động chọn hàm load và truyền tham số synonym
    emb_matrix = load_fasttext_bin_embeddings(word2idx, pretrained_vec_path, d_model, pad_idx, use_synonym, synonym_path)

    print("Initializing TransformerMTL...")
    model = TransformerMTL(
        num_layers=num_layers, d_model=d_model, num_heads=num_heads, dff=dff,
        max_len_in=len_in, max_len_out=len_out, dropout=dropout, 
        emb_matrix=emb_matrix, word2idx=word2idx, idx2word=idx2word, num_key_labels=5,
        freeze_embeddings=freeze_embeddings, mmoe_num_experts=mmoe_num_experts, 
        mmoe_expert_hidden=mmoe_expert_hidden, mmoe_gate_hidden=mmoe_gate_hidden, pad_idx=pad_idx,
        mmoe_dropout=mmoe_dropout, mmoe_use_residual=mmoe_use_residual, 
        mmoe_gate_temperature=mmoe_gate_temperature, mmoe_residual_scale=mmoe_residual_scale, use_mmoe=use_mmoe
    )

    model = model.to(device)

    # ================= Tính số lượng tham số =================
    def count_parameters(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)
    
    def count_all_parameters(m):
        return sum(p.numel() for p in m.parameters())

    trainable_params = count_parameters(model)
    total_params = count_all_parameters(model)
    
    print(f"\n{'='*40}")
    print(f"📊 MODEL STATISTICS:")
    print(f"   - Total Parameters:     {total_params:,}")
    print(f"   - Trainable Parameters: {trainable_params:,}")
    print(f"   - Frozen Parameters:    {total_params - trainable_params:,}")
    print(f"{'='*40}\n")
    # =====================================================

    print("Model created and moved to device.")

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10)
    
    best_score = -1.0
    best_loss = float('inf')

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        model.train()
        sum_batch_loss = 0.0
        n_examples = 0

        # Kiểm tra mmoe tồn tại
        if epoch <= warmup_mmoe and model.mmoe is not None:
            for p in model.mmoe.parameters(): p.requires_grad = False
        elif model.mmoe is not None:
            for p in model.mmoe.parameters(): p.requires_grad = True

        for batch in train_loader:
            src, tgt_sum, attn, labels = batch
            src = src.to(device); tgt_sum = tgt_sum.to(device); labels = labels.to(device)

            optimizer.zero_grad()

            if model.cls_idx is not None:
                if tgt_sum.size(1) == 0 or (tgt_sum[:, 0] != model.cls_idx).any():
                    B = tgt_sum.size(0)
                    sos = torch.full((B, 1), model.cls_idx, dtype=tgt_sum.dtype, device=device)
                    tgt_sum = torch.cat([sos, tgt_sum], dim=1)
                    if tgt_sum.size(1) > model.max_len_out: tgt_sum = tgt_sum[:, :model.max_len_out]

            out = model(inp=src, tar=tgt_sum, labels=labels, task="both", training=True)

            logits = out.get("summary_logits")
            if logits is not None:
                pred_logits = logits[:, :-1, :].contiguous()
                gold_targets = tgt_sum[:, 1: 1 + pred_logits.size(1)].to(pred_logits.device)
                loss_sum = summary_loss_from_logits(pred_logits, gold_targets, pad_idx=pad_idx, 
                                                    ignore_index=ignore_index, label_smoothing=label_smoothing)
            else:
                loss_sum = torch.tensor(0.0, device=device)

            key_nll = out.get("key_nll", torch.tensor(0.0, device=device))
            
            if epoch <= warmup_key:
                alpha_key_current = float(alpha_key_base) * (epoch / float(max(1, warmup_key))) * 0.2
            else:
                alpha_key_current = float(alpha_key_base)

            loss = float(alpha_sum) * loss_sum + float(alpha_key_current) * key_nll

            gate_probs = out.get("mmoe_gate_probs")
            if gate_probs is not None and entropy_lambda > 0.0:
                ent = 0.0
                for g in gate_probs:
                    p = g.clamp(min=1e-12)
                    ent += -(p * p.log()).sum(dim=1).mean()
                loss = loss - entropy_lambda * (ent / len(gate_probs))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()

            sum_batch_loss += float(loss.item()) * src.size(0)
            n_examples += src.size(0)
        
        train_loss = sum_batch_loss / n_examples if n_examples > 0 else 0.0

        # --- Validation ---
        model.eval()
        val_sum_loss = 0.0; val_key_loss = 0.0; val_n = 0
        rouge1_scores = []; rouge2_scores = []; rougel_scores = []
        all_pred_kws = []; all_gold_kws = []
        scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=False)

        with torch.no_grad():
            for batch in val_loader:
                src, tgt_sum, attn, labels = batch
                src = src.to(device); tgt_sum = tgt_sum.to(device); labels = labels.to(device)
                
                if model.cls_idx is not None:
                    if tgt_sum.size(1) == 0 or (tgt_sum[:, 0] != model.cls_idx).any():
                        sos = torch.full((tgt_sum.size(0), 1), model.cls_idx, dtype=tgt_sum.dtype, device=device)
                        tgt_sum = torch.cat([sos, tgt_sum], dim=1)
                        if tgt_sum.size(1) > model.max_len_out: tgt_sum = tgt_sum[:, :model.max_len_out]

                out = model(inp=src, tar=tgt_sum, labels=labels, task="both", training=False)
                
                logits = out.get("summary_logits")
                key_nll = out.get("key_nll", torch.tensor(0.0, device=device))
                if logits is not None:
                    pred_logits = logits[:, :-1, :].contiguous()
                    gold_targets = tgt_sum[:, 1: 1 + pred_logits.size(1)].to(pred_logits.device)
                    loss_s = summary_loss_from_logits(pred_logits, gold_targets, pad_idx=pad_idx, ignore_index=ignore_index, label_smoothing=label_smoothing)
                else: loss_s = torch.tensor(0.0)

                val_sum_loss += float(loss_s.item()) * src.size(0)
                val_key_loss += float(key_nll.item()) * src.size(0)
                val_n += src.size(0)

                gen_ids_list = model.beam_search_generate_batch(src, max_len=model.max_len_out, beam_size=3, len_penalty=0.6, n_gram_block=3)
                
                key_decoded = out.get("key_decoded")
                if key_decoded is not None: key_decoded = key_decoded.cpu().numpy()
                src_np = src.cpu().numpy(); tgt_np = tgt_sum.cpu().numpy()

                for i in range(src.size(0)):
                    token_ids = src_np[i].tolist()
                    token_words = [idx2word[idx] if 0 <= int(idx) < len(idx2word) else "<unk>" for idx in token_ids if idx != pad_idx]

                    ref_ids = tgt_np[i].tolist()
                    if model.cls_idx is not None and ref_ids and ref_ids[0] == model.cls_idx: ref_ids = ref_ids[1:]
                    ref_text = ids_to_text(ref_ids, idx2word, pad_idx, model.cls_idx, model.sep_idx)

                    pred_ids = gen_ids_list[i].tolist() if isinstance(gen_ids_list[i], np.ndarray) else gen_ids_list[i]
                    if model.cls_idx is not None and pred_ids and pred_ids[0] == model.cls_idx: pred_ids = pred_ids[1:]
                    pred_text = ids_to_text(pred_ids, idx2word, pad_idx, model.cls_idx, model.sep_idx)

                    score = scorer.score(ref_text, pred_text)
                    rouge1_scores.append(score["rouge1"].fmeasure)
                    rouge2_scores.append(score["rouge2"].fmeasure)
                    rougel_scores.append(score["rougeL"].fmeasure)

                    if key_decoded is not None:
                        pred_tags = [int(x) for x in key_decoded[i][:len(token_words)]]
                        pred_kws = convert_tags_to_keyphrases(pred_tags, token_words)
                    else: pred_kws = []

                    label_row = labels.cpu().numpy()[i].tolist()
                    gold_tags = [int(x) if x != ignore_index else 0 for x in label_row[:len(token_words)]]
                    gold_kws = convert_tags_to_keyphrases(gold_tags, token_words)

                    all_pred_kws.append(pred_kws)
                    all_gold_kws.append(gold_kws)

        val_sum_loss /= val_n if val_n > 0 else 1.0
        val_key_loss /= val_n if val_n > 0 else 1.0
        
        current_total_val_loss = val_sum_loss + val_key_loss

        r1 = np.mean(rouge1_scores) if rouge1_scores else 0.0
        r2 = np.mean(rouge2_scores) if rouge2_scores else 0.0
        rl = np.mean(rougel_scores) if rougel_scores else 0.0
        key_res = evaluate_keyphrase_lists(all_pred_kws, all_gold_kws)
        kf1 = key_res["F1-score"]

        val_score = r1 + kf1 

        try: scheduler.step(val_sum_loss)
        except: pass

        print(f"Epoch {epoch}/{num_epochs} | Train Loss {train_loss:.4f} | Val SumLoss {val_sum_loss:.4f} | Val KeyLoss {val_key_loss:.4f}")
        print(f"Metrics: ROUGE1 {r1:.4f} ROUGE2 {r2:.4f} ROUGEL {rl:.4f} | Key F1 {kf1:.4f} | time {(time.time()-t0):.1f}s")

        if val_score > best_score:
            best_score = val_score
            torch.save(model.state_dict(), save_score_path)
            print(f"✅ Saved BEST SCORE model: {val_score:.4f} to {save_score_path}")

        if current_total_val_loss < best_loss:
            best_loss = current_total_val_loss
            torch.save(model.state_dict(), save_loss_path)
            print(f"📉 Saved MIN LOSS model: {best_loss:.4f} to {save_loss_path}")
