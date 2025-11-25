# data_utils.py
import os
import logging
import unicodedata
from typing import Tuple, List, Iterable, Dict
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from conf import IGNORE_INDEX, LABELS, LEN_IN, LEN_OUT, PAD_IDX

logger = logging.getLogger("data_utils")
logger.setLevel(logging.INFO)

# VnCoreNLP lazy init
_rdrsegmenter = None
def get_rdrsegmenter():
    global _rdrsegmenter
    if _rdrsegmenter is None:
        try:
            from vncorenlp import VnCoreNLP
        except Exception as e:
            raise RuntimeError("vncorenlp not installed or cannot import: " + str(e))
        jar_path = "./VnCoreNLP/VnCoreNLP-1.2.jar"
        if os.path.exists(jar_path):
            _rdrsegmenter = VnCoreNLP(jar_path, annotators="wseg", max_heap_size='-Xmx2g')
        else:
            # fallback; may raise
            _rdrsegmenter = VnCoreNLP()
    return _rdrsegmenter

def normalize_and_segment(text: str) -> str:
    """Normalize unicode and segment using VnCoreNLP; return space-joined tokens."""
    if text is None:
        return ""
    s = str(text).strip()
    if not s:
        return ""
    s = unicodedata.normalize("NFC", s)
    try:
        rdr = get_rdrsegmenter()
        sents = rdr.tokenize(s)
        tokens = [tok for sent in sents for tok in sent]
        return " ".join(tokens)
    except Exception as e:
        logger.warning(f"VnCoreNLP failed ({e}), falling back to whitespace split")
        return " ".join(s.split())

def tokenize_to_list(segmented_text: str) -> List[str]:
    if segmented_text is None:
        return []
    if isinstance(segmented_text, str):
        return segmented_text.split()
    return list(segmented_text)

def build_vocab_from_dataset(all_token_sequences: Iterable[str], min_freq: int = 1) -> Tuple[Dict[str,int], List[str]]:
    from collections import Counter
    counter = Counter()
    for s in all_token_sequences:
        if not s:
            continue
        counter.update(s.split())

    # start with specials
    special_tokens = ["<pad>", "<unk>", "<sos>", "<eos>", "<sep>"]
    word2idx = {tok: idx for idx, tok in enumerate(special_tokens)}
    idx2word = list(special_tokens)
    
    # add tokens by descending freq
    # --- LOGIC LỌC TỪ MỚI ---
    for word, freq in counter.most_common():
        if freq < min_freq:
            break # Vì counter đã sort, nên gặp < min_freq là dừng luôn
            
        if word not in word2idx:
            word2idx[word] = len(idx2word)
            idx2word.append(word)
            
    return word2idx, idx2word

# BIOES mapping function (word-level)
def keywords_to_bioes_tokens(tokens: List[str], keywords: List[str], labels2idx: Dict[str,int], allow_overlapping: bool = False):
    n = len(tokens)
    labels = [labels2idx["O"]] * n
    keyword_spans = []
    for kw in keywords:
        kw = str(kw).strip()
        if not kw:
            keyword_spans.append("")
            continue
        kw_tokens = kw.split()
        L = len(kw_tokens)
        matched = False
        i = 0
        while i <= n - L:
            if tokens[i:i+L] == kw_tokens:
                if not allow_overlapping and any(l != labels2idx["O"] for l in labels[i:i+L]):
                    i += 1
                    continue
                if L == 1:
                    labels[i] = labels2idx["S"]
                else:
                    labels[i] = labels2idx["B"]
                    for j in range(1, L-1):
                        labels[i+j] = labels2idx["I"]
                    labels[i+L-1] = labels2idx["E"]
                keyword_spans.append(" ".join([str(k+1) for k in range(i, i+L)]))
                matched = True
                break
            else:
                i += 1
        if not matched:
            keyword_spans.append("")
    return labels, keyword_spans


class MultiTaskDataset(Dataset):
    def __init__(self, csv_file: str, max_len_in: int = LEN_IN, max_len_out: int = LEN_OUT,
                 add_special_tokens: bool = True, allow_overlapping: bool = False, min_freq: int = 3): 
        super().__init__()
        df = pd.read_csv(csv_file)
        text_col = "content"
        summary_col = "summary"
        keywords_col = "keywords"

        texts_seg = []
        summaries_seg = []
        keywords_tokenized = []

        logger.info("Segmenting dataset texts with VnCoreNLP (lazy)...")
        for _, row in df.iterrows():
            txt = normalize_and_segment(str(row.get(text_col, "")))
            sumry = normalize_and_segment(str(row.get(summary_col, "")))
            raw_kws = str(row.get(keywords_col, ""))
            kw_list = []
            for kw in raw_kws.split(","):
                kw = kw.strip()
                if not kw:
                    continue
                kw_tok = normalize_and_segment(kw)
                if kw_tok:
                    kw_list.append(kw_tok)
            texts_seg.append(txt)
            summaries_seg.append(sumry)
            keywords_tokenized.append(kw_list)

        # Build vocab from dataset tokens (contents + summaries + keywords)
        all_tokens = []
        for t in texts_seg:
            all_tokens.append(t)
        for s in summaries_seg:
            all_tokens.append(s)
        for kws in keywords_tokenized:
            for kw in kws:
                all_tokens.append(kw)

        # --- GỌI HÀM BUILD VOCAB VỚI min_freq ---
        word2idx, idx2word = build_vocab_from_dataset(all_tokens, min_freq=min_freq)

        # embeddings not provided -> emb_matrix = None (train from scratch)
        emb_matrix = None

        # update attrs
        self.emb_matrix = emb_matrix
        self.word2idx = word2idx
        self.idx2word = idx2word
        self.vocab_size = len(idx2word)
        self.pad_idx = word2idx.get("<pad>", PAD_IDX)
        self.unk_idx = word2idx.get("<unk>", 1)
        self.cls_idx = word2idx.get("<sos>", 2)
        self.sep_idx = word2idx.get("<eos>", 3)
        self.add_special_tokens = add_special_tokens
        self.allow_overlapping = allow_overlapping

        logger.info(f"✅ Built vocab from dataset: vocab_size={self.vocab_size}")
        logger.info(f"✅ Loaded dataset: {len(texts_seg)} samples | seq_in={max_len_in} | seq_out={max_len_out}")

        # convert to ids and labels
        inputs_ids = []
        attention_masks = []
        labels_arr = []
        summaries_ids = []
        keyword_maps = []

        for i, txt in enumerate(texts_seg):
            toks = txt.split()
            ids = [ self.word2idx.get(unicodedata.normalize("NFC", w), self.unk_idx) for w in toks ]
            if len(ids) > max_len_in:
                ids = ids[:max_len_in]
                attn = [1] * max_len_in
            else:
                attn = [1] * len(ids) + [0] * (max_len_in - len(ids))
                ids = ids + [self.pad_idx] * (max_len_in - len(ids))

            kw_list = keywords_tokenized[i]
            labels_tok, kw_spans = keywords_to_bioes_tokens(toks, kw_list, LABELS, allow_overlapping=self.allow_overlapping)
            if len(labels_tok) > max_len_in:
                labels_tok = labels_tok[:max_len_in]
            else:
                labels_tok = labels_tok + [IGNORE_INDEX] * (max_len_in - len(labels_tok))

            s_txt = summaries_seg[i]
            s_toks = s_txt.split()
            if add_special_tokens:
                s_ids = []
                if self.cls_idx is not None:
                    s_ids.append(self.cls_idx)
                for w in s_toks:
                    wid = self.word2idx.get(unicodedata.normalize("NFC", w), self.unk_idx)
                    s_ids.append(wid)
                if self.sep_idx is not None:
                    s_ids.append(self.sep_idx)
                if len(s_ids) > max_len_out:
                    s_ids = s_ids[:max_len_out]
                else:
                    s_ids = s_ids + [self.pad_idx] * (max_len_out - len(s_ids))
            else:
                s_ids = [ self.word2idx.get(unicodedata.normalize("NFC", w), self.unk_idx) for w in s_toks ]
                if len(s_ids) > max_len_out:
                    s_ids = s_ids[:max_len_out]
                else:
                    s_ids = s_ids + [self.pad_idx] * (max_len_out - len(s_ids))

            inputs_ids.append(ids)
            attention_masks.append(attn)
            labels_arr.append(labels_tok)
            summaries_ids.append(s_ids)
            keyword_maps.append(kw_spans)

        self.inputs = np.array(inputs_ids, dtype=np.int64)
        self.attention_masks = np.array(attention_masks, dtype=np.int64)
        self.labels = np.array(labels_arr, dtype=np.int64)
        self.summaries_ids = np.array(summaries_ids, dtype=np.int64)
        self.keyword_maps = keyword_maps

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.inputs[idx], dtype=torch.long),
            torch.tensor(self.summaries_ids[idx], dtype=torch.long),
            torch.tensor(self.attention_masks[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )

# Collator
class CollateCPU:
    def __init__(self, pad_idx: int, vocab_size: int):
        self.pad_idx = int(pad_idx)
        self.vocab_size = int(vocab_size)

    def __call__(self, batch):
        src_batch, s_batch, attn_batch, lbl_batch = zip(*batch)
        src = torch.stack(src_batch)
        s_ids = torch.stack(s_batch)
        attn = torch.stack(attn_batch)
        labels = torch.stack(lbl_batch)
        # sanitize out-of-range
        try:
            bad_mask = (src < 0) | (src >= self.vocab_size)
            if bad_mask.any():
                src = src.masked_fill(bad_mask, self.pad_idx)
                attn = attn.masked_fill(bad_mask, 0)
        except Exception:
            pass
        return src, s_ids, attn, labels

def get_loaders(data_path, len_in, len_out, num_workers, batch_size, val_ratio=0.1, test_ratio=0.1, seed=42, min_freq=1):
    """
    Returns train_loader, val_loader, test_loader, vocab_size, pad_idx, word2idx, idx2word, emb_matrix, ds
    Added min_freq param to prune vocabulary.
    """
    # Truyền min_freq vào dataset
    ds = MultiTaskDataset(data_path, max_len_in=len_in, max_len_out=len_out, 
                          add_special_tokens=True, allow_overlapping=False, min_freq=min_freq)
    
    n = len(ds)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set, test_set = torch.utils.data.random_split(ds, [n_train, n_val, n_test], generator=generator)

    pad_idx = ds.pad_idx
    vocab_size = ds.vocab_size
    word2idx = ds.word2idx
    idx2word = ds.idx2word
    emb_matrix = ds.emb_matrix  # None (train from scratch)

    collate_fn = CollateCPU(pad_idx=pad_idx, vocab_size=vocab_size)
    using_cuda = torch.cuda.is_available()
    pin_memory = True if using_cuda else False

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, 
                            num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, 
                             num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_fn)

    return train_loader, val_loader, test_loader, vocab_size, pad_idx, word2idx, idx2word, emb_matrix, ds
