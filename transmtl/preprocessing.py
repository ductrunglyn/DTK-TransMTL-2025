import logging
import logging
import os
import json
import numpy as np
import torch
import random
import torch.nn as nn
import os
import unicodedata
import hashlib
import re
from typing import Tuple, List, Dict, Optional
import pandas as pd
import torch
from tokenizers import ByteLevelBPETokenizer

from .config import LABELS

try:
    import fasttext
except ImportError:
    try:
        import fasttext_wheel as fasttext
    except ImportError:
        print("WARNING: fasttext cannot be imported. Please install it.")

logger = logging.getLogger("preprocessing")
logger.setLevel(logging.INFO)

# Random seed
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed = {seed}")

# Text normalisation, tokenizer corpus, tokenizer training and checksum
def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    s = str(text).strip()
    if not s:
        return ""
    return unicodedata.normalize("NFC", s)

def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def build_corpus_from_csv(csv_file, out_corpus_path, text_col="content", summary_col="summary", keywords_col="cleaned_keywords"):
    # Same corpus as the tokenizer was built from (and as HeirMTL / TransMTL_OntoKG): article, summary and the
    # phrases of cleaned_keywords, each NFC-normalised on its own line. On data/split/trainval.csv this
    # reproduces tokenizer/corpus.sha256, and re-training BPE on it reproduces vocab.json and merges.txt.
    df = pd.read_csv(csv_file)
    if keywords_col not in df.columns:
        raise ValueError(f"CSV '{csv_file}' is missing the required column '{keywords_col}'. "
                         f"Columns found: {list(df.columns)}.")
    os.makedirs(os.path.dirname(out_corpus_path) or ".", exist_ok=True)
    with open(out_corpus_path, "w", encoding="utf-8") as fout:
        for _, row in df.iterrows():
            c = normalize_text(row.get(text_col, ""))
            if c:
                fout.write(c + "\n")
            s = normalize_text(row.get(summary_col, ""))
            if s:
                fout.write(s + "\n")
            for kw in parse_keywords_field(row.get(keywords_col, "")):
                kwn = normalize_text(kw)
                if kwn:
                    fout.write(kwn + "\n")
    logger.info(f"Built corpus at {out_corpus_path}")

def train_bpe_tokenizer(corpus_path, out_dir, vocab_size, min_frequency):
    os.makedirs(out_dir, exist_ok=True)
    tokenizer = ByteLevelBPETokenizer()
    special_tokens = ["<pad>", "<unk>", "<sos>", "<eos>", "<sep>"]
    tokenizer.train(files=[corpus_path],
                    vocab_size=vocab_size,
                    min_frequency=min_frequency,
                    special_tokens=special_tokens)
    tokenizer.save_model(out_dir)
    logger.info(f"✅ Trained BPE tokenizer and saved to {out_dir} (vocab.json + merges.txt)")

ALLOW_TOKENIZER_TRAINING_ENV = "TRANSMTL_ALLOW_TOKENIZER_TRAINING"


def ensure_tokenizer_for_csv(csv_file, vocab_size, min_frequency, tokenizer_dir="vocab_subword", corpus_name="corpus.txt"):
    """Check that the tokenizer in tokenizer_dir was built from the text of csv_file.

    The released checkpoints only work with the tokenizer shipped in tokenizer/, so this function never
    replaces an existing tokenizer: if the corpus checksum differs it raises an error. A new tokenizer is
    trained only when tokenizer_dir has no tokenizer yet AND the environment variable
    TRANSMTL_ALLOW_TOKENIZER_TRAINING=1 is set; otherwise a missing tokenizer is also an error.
    The corpus used for the checksum is written to a temporary file, never into tokenizer_dir.
    """
    import tempfile
    vocab_path = os.path.join(tokenizer_dir, "vocab.json")
    merges_path = os.path.join(tokenizer_dir, "merges.txt")
    sha_path = os.path.join(tokenizer_dir, "corpus.sha256")
    allow = os.environ.get(ALLOW_TOKENIZER_TRAINING_ENV) == "1"

    if os.path.exists(vocab_path) or os.path.exists(merges_path):
        if not (os.path.exists(vocab_path) and os.path.exists(merges_path)):
            raise RuntimeError(f"Incomplete tokenizer in '{tokenizer_dir}': vocab.json and merges.txt are both "
                               "required. Restore the files of tokenizer/ from the repository.")
        if not os.path.exists(sha_path):
            logger.warning(f"No corpus.sha256 in '{tokenizer_dir}'; using the tokenizer without a checksum test.")
            return tokenizer_dir
        with tempfile.TemporaryDirectory() as tmp:
            corpus_path = os.path.join(tmp, corpus_name)
            build_corpus_from_csv(csv_file, corpus_path)
            new_sha = compute_file_sha256(corpus_path)
        with open(sha_path, "r", encoding="utf-8") as f:
            old_sha = f.read().strip()
        if old_sha == new_sha:
            logger.info("Tokenizer exists and corpus checksum unchanged -> using it.")
            return tokenizer_dir
        raise RuntimeError(
            f"The tokenizer in '{tokenizer_dir}' was not built from the text of '{csv_file}' "
            f"(corpus checksum {new_sha[:12]}... != {old_sha[:12]}...). The tokenizer is NOT re-trained, because "
            "the checkpoints only work with the original tokenizer. Use the fixed split loaders "
            "(get_loaders_presplit), pass ensure_tokenizer=False, or point TRANSMTL_TOKENIZER_DIR to an empty "
            f"folder and set {ALLOW_TOKENIZER_TRAINING_ENV}=1 to build a separate tokenizer.")

    if not allow:
        raise RuntimeError(
            f"No tokenizer in '{tokenizer_dir}'. Restore tokenizer/ from the repository or set "
            "TRANSMTL_TOKENIZER_DIR; to build a new tokenizer in this empty folder, set "
            f"{ALLOW_TOKENIZER_TRAINING_ENV}=1.")
    logger.info(f"Tokenizer missing in {tokenizer_dir} and {ALLOW_TOKENIZER_TRAINING_ENV}=1 -> training a new tokenizer.")
    os.makedirs(tokenizer_dir, exist_ok=True)
    corpus_path = os.path.join(tokenizer_dir, corpus_name)
    build_corpus_from_csv(csv_file, corpus_path)
    train_bpe_tokenizer(corpus_path, tokenizer_dir, vocab_size=vocab_size, min_frequency=min_frequency)
    with open(sha_path, "w", encoding="utf-8") as f:
        f.write(compute_file_sha256(corpus_path))
    return tokenizer_dir

# Character spans of the whitespace-separated words
def get_word_spans(text: str) -> List[Tuple[str, int, int]]:
    spans = []
    for m in re.finditer(r'\S+', text):
        spans.append((m.group(0), m.start(), m.end()))
    return spans

# Normalise a keyphrase for matching (strip surrounding punctuation, lower case)
def normalize_keyword_for_matching(kw: str) -> str:
    if kw is None:
        return ""
    s = unicodedata.normalize("NFC", str(kw)).strip()
    s = re.sub(r'\s+', ' ', s)
    s = s.lower()
    s = s.strip(" \"'“”‘’(),.:;!?—-[]{}<>")
    return s

def find_token_span_for_keyword(raw_text: str, token_offsets: List[Tuple[int, int]], keyword: str) -> List[Tuple[int, int]]:
    out_spans = []
    if not keyword:
        return out_spans
    text_proc = raw_text.lower()
    kw_proc = keyword.lower()
    start = 0
    while True:
        idx = text_proc.find(kw_proc, start)
        if idx == -1:
            break
        end_char = idx + len(kw_proc)
        tok_start = None
        tok_end = None
        for ti, (ts, te) in enumerate(token_offsets):
            if te <= idx:
                continue
            if ts >= end_char:
                break
            if tok_start is None:
                tok_start = ti
            tok_end = ti
        if tok_start is not None:
            out_spans.append((tok_start, tok_end))
        start = idx + 1
    return out_spans

# Convert subword BIOES tags to word BIOES tags (for evaluation)
def subword_labels_to_word_labels(subword_labels: List[int], token_to_word_map: List[int], num_words: int, labels_map: Dict[str,int] = LABELS) -> List[int]:
    O = labels_map["O"]; B = labels_map["B"]; I = labels_map["I"]; E = labels_map["E"]; S = labels_map["S"]
    word_labels = [O] * num_words
    n = len(subword_labels)
    i = 0
    while i < n:
        tag = int(subword_labels[i])
        if tag == O:
            i += 1
            continue
        # Single token (S)
        if tag == S:
            w = token_to_word_map[i]
            if 0 <= w < num_words:
                word_labels[w] = S
            i += 1
            continue
        # B: look for the closing E
        if tag == B:
            j = i
            while j < n and int(subword_labels[j]) != E:
                j += 1
            if j >= n:
                # No explicit E: the span ends at the last non-O token
                j = i
                while j + 1 < n and int(subword_labels[j + 1]) in (I,):
                    j += 1
            w_start = token_to_word_map[i]
            w_end = token_to_word_map[j]
            if w_start == w_end:
                # The phrase lies within one word -> S
                if 0 <= w_start < num_words:
                    word_labels[w_start] = S
            else:
                if 0 <= w_start < num_words:
                    word_labels[w_start] = B
                for w in range(w_start + 1, w_end):
                    if 0 <= w < num_words:
                        word_labels[w] = I
                if 0 <= w_end < num_words:
                    word_labels[w_end] = E
            i = j + 1
            continue
        # Unexpected I/E tag here: skip it
        i += 1
    return word_labels

# Embedding matrix from fastText, looked up by raw token string (see embeddings.py for the version used
# by the main model)
def load_fasttext_bin_embeddings(word2idx, bin_path, d_model, pad_idx=0, use_synonym=False, synonym_path=None):
    if not os.path.exists(bin_path):
        print(f"ERROR: vector file not found: '{bin_path}'")
        return None

    print(f"Loading the fastText model from {bin_path}...")
    fasttext.FastText.eprint = lambda x: None
    ft_model = fasttext.load_model(bin_path)
    
    vec_dim = ft_model.get_dimension()
    if vec_dim != d_model:
        print(f"WARNING: the vector dimension ({vec_dim}) differs from d_model ({d_model}).")

    print("Building the embedding matrix...")
    ft_vocab = set(ft_model.get_words())
    vocab_size = len(word2idx)
    embedding_matrix = np.zeros((vocab_size, d_model), dtype='float32')
    
    exact_cnt = 0
    compound_cnt = 0
    generated_cnt = 0
    
    # Step 1: base vectors
    for word, i in word2idx.items():
        if i == pad_idx: continue 
        
        # 1a. exact match
        if word in ft_vocab:
            embedding_matrix[i] = ft_model.get_word_vector(word)
            exact_cnt += 1
            continue
            
        # 1b. compound word (joined with _): mean of its parts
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

        # 1c. generated from character n-grams
        embedding_matrix[i] = ft_model.get_word_vector(word)
        generated_cnt += 1
            
    del ft_model 
    del ft_vocab

    total_loaded = exact_cnt + compound_cnt + generated_cnt
    print(f"Vectors created: {total_loaded}/{vocab_size}")
    print(f"Source of the vectors:")
    print(f"   exact match:   {exact_cnt} ({(exact_cnt/total_loaded)*100:.1f}%)")
    print(f"   compositional: {compound_cnt} ({(compound_cnt/total_loaded)*100:.1f}%)")
    print(f"   generated:     {generated_cnt} ({(generated_cnt/total_loaded)*100:.1f}%)")

    # Step 2: synonym synchronisation (optional)
    if use_synonym:
        if synonym_path and os.path.exists(synonym_path):
            print(f"Synchronising synonym vectors from: {synonym_path}")
            try:
                with open(synonym_path, 'r', encoding='utf-8') as f:
                    synonym_dict = json.load(f)
                
                synonym_groups_processed = 0
                
                for main_word, synonyms in synonym_dict.items():
                    group_raw = [main_word] + synonyms
                    
                    # Spelling variants; "_" joins the syllables of a word as VnCoreNLP does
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
                    
                    group_indices = list(set(group_indices))
                    
                    # Groups with at least two entries in the vocabulary receive their mean vector
                    if len(group_indices) > 1:
                        vectors = embedding_matrix[group_indices]
                        mean_vector = np.mean(vectors, axis=0)
                        embedding_matrix[group_indices] = mean_vector
                        synonym_groups_processed += 1
                
                print(f"Synchronised the vectors of {synonym_groups_processed} synonym groups.")
                
            except Exception as e:
                print(f"WARNING: the synonym file could not be processed: {e}")
        else:
            print(f"WARNING: use_synonym is on but '{synonym_path}' was not found")
    else:
        print("Synonym synchronisation: off")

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


# Parser of the `cleaned_keywords` column of the fixed split
import ast as _ast


def parse_keywords_field(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        items = list(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == "nan":
            return []
        parsed = None
        try:
            parsed = _ast.literal_eval(text)
        except Exception:
            parsed = None
        if isinstance(parsed, (list, tuple, set)):
            items = list(parsed)
        elif parsed is not None and not isinstance(parsed, (dict, bytes)):
            items = [parsed]
        else:
            items = re.split(r"\s*[,;|]\s*", text)
    else:
        try:
            if value != value:  # NaN
                return []
        except Exception:
            pass
        items = [value]
    out = []
    for it in items:
        s = str(it).strip()
        if s:
            out.append(s)
    return out
