"""Filesystem locations used by TransMTL.

Every location can be overridden with an environment variable, so the code runs on any machine
without editing source files. Defaults are relative to the repository root.

| Variable                   | Default                                 | Content                                   |
|----------------------------|-----------------------------------------|-------------------------------------------|
| TRANSMTL_DATA_DIR          | <repo>/data                             | data folder (split, synonyms)             |
| TRANSMTL_SPLIT_DIR         | <data>/split                            | train.csv, val.csv, test.csv, trainval.csv|
| TRANSMTL_FASTTEXT          | <repo>/word_embedding_pretrain/cc.vi.300.bin | fastText Vietnamese vectors (.bin)   |
| V3_SYN_PATH                | <data>/vietnamese_synonyms.json         | synonym groups used for training          |
| TRANSMTL_TOKENIZER_DIR     | <repo>/tokenizer                        | byte-level BPE tokenizer (vocab + merges) |
| TRANSMTL_RUNS_DIR          | Results_Score/data_fkd                  | checkpoints, predictions, result files    |
| TRANSMTL_LOGS_DIR         | logs/data_fkd                           | logs written by run_pipeline             |
| TRANSMTL_BASELINES_DIR     | <repo>/../2025-ICTA-Single_Task/single_task | single-task baselines (some revision scripts) |
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.environ.get("TRANSMTL_DATA_DIR", os.path.join(ROOT, "data"))
SPLIT_DIR = os.environ.get("TRANSMTL_SPLIT_DIR", os.environ.get("V3_SPLIT_DIR", os.path.join(DATA_DIR, "split")))
FASTTEXT_PATH = os.environ.get("TRANSMTL_FASTTEXT",
                               os.path.join(ROOT, "word_embedding_pretrain", "cc.vi.300.bin"))
SYNONYM_ORIGINAL_PATH = os.path.join(DATA_DIR, "vietnamese_synonyms.json")
SYNONYM_TRAIN_ONLY_PATH = os.path.join(DATA_DIR, "vietnamese_synonyms_train_only.json")
SYNONYM_PATH = os.environ.get("V3_SYN_PATH", SYNONYM_ORIGINAL_PATH)

TOKENIZER_DIR = os.environ.get("TRANSMTL_TOKENIZER_DIR", os.path.join(ROOT, "tokenizer"))
RUNS_DIR = os.environ.get("TRANSMTL_RUNS_DIR", "Results_Score/data_fkd")
LOGS_DIR = os.environ.get("TRANSMTL_LOGS_DIR", "logs/data_fkd")
BASELINES_DIR = os.environ.get("TRANSMTL_BASELINES_DIR",
                               os.path.join(os.path.dirname(ROOT), "2025-ICTA-Single_Task", "single_task"))
