# Changes to the upstream SEKE code

Upstream: https://github.com/matejMartinc/SEKE_keyword_extraction (MIT licence, see `LICENSE.md`),
commit in `UPSTREAM_COMMIT.txt`. The files here are copied unchanged except:

| File | Change | Why |
|---|---|---|
| `kw_model.py` | the backbone name is read from `config["pretrained_model"]` instead of the hard-coded `"microsoft/deberta-v3-base"` | the Vietnamese run needs `microsoft/mdeberta-v3-base`; the English run keeps `microsoft/deberta-v3-base`, so it is unaffected |

Model, data module, labelling (`preprocessing.tokenize_doc`), keyword extraction (`_extract_keywords`) and the
SEKE evaluation (`eval.py`) are used as published. `train.py` / `predict.py` are kept for reference only: the
experiments are driven by `../run_seke.py`, which calls the same Lightning module and data module with the
upstream hyper-parameters (`config.TrainConfig`: lr 2e-4, batch 8, at most 20 epochs, early stopping on
validation F1@10 with patience 5 and min delta 0.005, top-2 of 4 experts, BiLSTM head, LoRA r = 16) and
only these run-time differences: BF16 mixed precision + TF32 instead of FP16 mixed precision, a single-device
strategy instead of DDP with one device, and non-deterministic cuDNN kernels (faster).
