# TransMTL: joint abstractive summarisation and keyphrase generation for Vietnamese news

Code of the paper *TransMTL: A Lightweight Multi-Task Transformer with Multi-Gate Mixture-of-Experts for Joint
Vietnamese Summarization and Keyphrase Generation*.

## Description

TransMTL is a compact (29.2 M parameters) Transformer that produces a summary and a list of keyphrases for a
Vietnamese news article with a single model, without an external pretrained language model. It is trained in
two stages:

1. **Self-pretraining** on the training articles only (gap-sentence generation).
2. **Multi-task training**: a shared encoder, token-level MMoE (one gate per task), a pointer-generator summary
   decoder and a keyphrase decoder that generates present and absent keyphrases. Training uses gradient
   balancing with PCGrad and learned task weights. Keyphrases are obtained by voting over beam hypotheses.

Main model (`SinhTK_CQK_GSG2_FTMT`), test set, mean ± SD over seeds 41, 42 and 43:

| ROUGE-L | Keyphrase F1 | Combined = (R-L + F1) / 2 |
|---|---|---|
| 0.2101 ± 0.0009 | 0.3766 ± 0.0046 | 0.2934 ± 0.0026 |

Contents: [Dataset information](#dataset-information) · [Code information](#code-information) ·
[Requirements and installation](#requirements-and-installation) · [Usage instructions](#usage-instructions) ·
[Experiments](#experiments) · [Baselines](#baselines) · [Methodology](#methodology) ·
[Reproducibility notes](#reproducibility-notes) · [Glossary](#glossary-of-vietnamese-identifiers) ·
[Citation](#citation) · [License and contributing](#license-and-contributing)

## Dataset information

**Download:** [Google Drive folder with the data of the paper](https://drive.google.com/drive/folders/1crU4gcElwFOpH0EFTAT-8VbaEEbtGVMd?usp=sharing)
(commands in [Data and other resources](#data-and-other-resources)).

The corpus contains 32 521 Vietnamese news articles collected by the authors from two online newspapers, VnExpress
(vnexpress.net) and Báo Tin tức (baotintuc.vn). Each article has a summary and keyphrases written by the editors.

| File on Google Drive | Articles | Use |
|---|---:|---|
| `data_split/train.csv` | 19 513 | training and self-pretraining |
| `data_split/val.csv` | 6 504 | validation |
| `data_split/test.csv` | 6 504 | test |
| `data_split/trainval.csv` | 26 017 | training + validation (not needed to run the model) |
| `VN-News-Full.csv` | 32 521 | whole corpus before the split (not needed to run the model) |

The files are UTF-8 CSV files with one article per row:

| Column | Content |
|---|---|
| `article_id` | article identifier, for example `art_000123` |
| `content` | article text (model input) |
| `summary` | reference summary |
| `cleaned_keywords` | reference keyphrases, separated by commas |
| `title`, `topic`, `publish_time` | title, topic labels and publication time; used only by some analysis scripts |
| `keywords`, `keywords_list`, `removed_keywords` | earlier stages of the keyphrase cleaning; not used |

Topic labels: `con_nguoi` people, `khoa_hoc` science, `kinh_te` economy, `giao_duc` education, `chinh_tri` politics,
`y_te` health, `moi_truong` environment. `splits/` lists the article IDs of each split and the SHA-256 checksums of
the split files.

**Terms of use.** The article texts are copyrighted by the newspapers. The data are provided for research and for
checking the results of the paper, and may not be redistributed.

## Code information

```
transmtl/                   model package (all code needed to train and evaluate the model)
  run_pipeline.py           end-to-end recipe: pretraining -> training -> decoding selection -> keyphrase voting
  pretrain.py               stage 1: self-pretraining (gap-sentence generation)
  train.py                  stage 2: multi-task training and test scoring (--train-only / --test-only)
  select_summary_decoding.py  choose summary decoding on validation, score test
  keyword_voting.py         keyphrase voting over beam hypotheses, final test scores
  model.py                  architecture (encoder, MMoE, decoders, copy mechanism, auxiliary CRF head)
  trainer.py                training loop (gradient balancing + PCGrad, learned task weights, EMA)
  tester.py, scoring.py     test-time decoding and scoring
  data_utils.py, preprocessing.py, keyword_targets.py   data loading, BPE tokenisation, targets
  embeddings.py             fastText initialisation and synonym-group alignment
  regularization.py, training_extras.py, utils.py, evaluation.py
  config.py                 hyper-parameters (overridable with V3_* environment variables)
  paths.py                  data / output locations (overridable with environment variables)
experiments/                scripts that produce the analyses in the paper
  revision/                 additional analyses requested during peer review
  english/                  English experiment: CNN/DailyMail (summaries) + KPTimes (keyphrases)
  seke/                     SEKE baseline (Martinc et al., 2025) on both languages
tokenizer/                  byte-level BPE tokenizer (40 000 tokens) used by every model
splits/                     article IDs of the train / validation / test splits and SHA-256 checksums of the split files
requirements.txt
```

Folders created when you run the code: `data/` (your data), `Results_Score/data_fkd/` (checkpoints, predictions,
result files) and `logs/data_fkd/` (logs).

## Requirements and installation

Tested with Python 3.10, PyTorch 2.8.0 and CUDA 12.8 on Linux. The package versions are pinned in `requirements.txt`.

```bash
git clone https://github.com/ductrunglyn/DTK-TransMTL-2025.git TransMTL && cd TransMTL
conda create -n transmtl python=3.10 -y
conda activate transmtl
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # pick the build for your CUDA
pip install -r requirements.txt
```

Hardware: one NVIDIA GPU with at least 16 GB of memory (batch size 24). On an RTX 5090, the main model takes
about 45 min for self-pretraining and about 5 h for multi-task training in FP32. Setting `V3_BF16=1` uses BF16
autocast with TF32, which is about 1.9× faster on that GPU.

### Data and other resources

The code expects these files (or point the environment variables below elsewhere):

```
data/
  split/train.csv  split/val.csv  split/test.csv      the fixed split
  vietnamese_synonyms.json                            synonym groups
word_embedding_pretrain/
  cc.vi.300.bin                                       fastText Vietnamese vectors
```

- **Split files.** Download the Google Drive folder, move the files and compare them with the published checksums:
  ```bash
  pip install gdown
  gdown --folder "https://drive.google.com/drive/folders/1crU4gcElwFOpH0EFTAT-8VbaEEbtGVMd?usp=sharing"
  mkdir -p data/split
  mv "Data VN-News/data_split/"*.csv data/split/
  (cd data/split && sha256sum -c ../../splits/SHA256SUMS)
  ```
  The last command must print `OK` for the three files. If `gdown` is refused by Google Drive, download the folder in a
  browser. To use your own data, create the three files with the columns `article_id`, `content`, `summary` and
  `cleaned_keywords`.
- **fastText.** Download and unzip the Common Crawl Vietnamese vectors:
  ```bash
  wget https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.vi.300.bin.gz -P word_embedding_pretrain && gunzip word_embedding_pretrain/cc.vi.300.bin.gz
  ```
- **Synonyms.** A JSON object `{"head phrase": ["synonym 1", "synonym 2", ...], ...}`. The file used in the paper
  (280 groups) is not part of this repository. Without it the program prints a warning and continues without synonym
  alignment, which is the "w/o Synonym" configuration of the ablation study.
- **Tokenizer.** Already included in `tokenizer/`. Do not retrain it, or checkpoints will not match. The code
  never overwrites it: `transmtl.preprocessing.ensure_tokenizer_for_csv` raises an error when the corpus
  checksum does not match, and trains a new tokenizer only in an empty folder with
  `TRANSMTL_ALLOW_TOKENIZER_TRAINING=1`.

Environment variables (all optional):

| Variable | Default | Meaning |
|---|---|---|
| `TRANSMTL_DATA_DIR` | `data` | data folder |
| `TRANSMTL_SPLIT_DIR` | `data/split` | folder with `train.csv`, `val.csv`, `test.csv` |
| `TRANSMTL_FASTTEXT` | `word_embedding_pretrain/cc.vi.300.bin` | fastText binary |
| `V3_SYN_PATH` | `data/vietnamese_synonyms.json` | synonym file used for training |
| `TRANSMTL_RUNS_DIR` | `Results_Score/data_fkd` | checkpoints, predictions and result files |
| `TRANSMTL_LOGS_DIR` | `logs/data_fkd` | logs written by `run_pipeline` |
| `TRANSMTL_BASELINES_DIR` | `../2025-ICTA-Single_Task/single_task` | single-task baselines (optional, see [Baselines](#baselines)) |
| `V3_SEED` | `42` | random seed (set by `run_pipeline --seed`) |
| `TRANSMTL_ALLOW_TOKENIZER_TRAINING` | unset | `1` = allow building a new tokenizer in an empty `TRANSMTL_TOKENIZER_DIR` |
| `V3_BF16` | unset | `1` = BF16 autocast + TF32 (faster; FP32 if unset) |
| `V3_DEVICE` | `cuda` | torch device |

## Usage instructions

### Reproduce the main model

Run every command from the repository root.

```bash
# train + test (all four steps), seed 42
python -m transmtl.run_pipeline

# other seeds of the paper
python -m transmtl.run_pipeline --seed 41
python -m transmtl.run_pipeline --seed 43
```

`run_pipeline` has three modes:

| Mode | What it runs | Command |
|---|---|---|
| `full` (default) | self-pretraining, multi-task training, test scoring | `python -m transmtl.run_pipeline` |
| `train` | self-pretraining and multi-task training; saves the checkpoint, no test scoring | `python -m transmtl.run_pipeline --mode train` |
| `test` | test scoring of an existing checkpoint | `python -m transmtl.run_pipeline --mode test` |

Other useful options: `--name` (run name), `--skip-pretrain --pretrain-ckpt <file>` (reuse a stage-1
checkpoint), `--pretrain-args` / `--train-args` (extra flags for stage 1 / stage 2). See
`python -m transmtl.run_pipeline --help`.

**Outputs** in `Results_Score/data_fkd/` for a run called `<name>`:

| File | Content |
|---|---|
| `TienHL_<name>.pt` | stage-1 (self-pretraining) checkpoint |
| `<name>.pt` | stage-2 checkpoint (EMA weights) |
| `<name>_cau_hinh.json` | architecture flags, read back by the scoring scripts |
| `<name>_train_info.json` | training time, best epoch, number of epochs |
| `<name>_test_fkd_results.json` | first test pass (beam 4 summaries, keyphrase decoding chosen on validation) |
| `<name>_test_fkd_giai_ma_tt_results.json` | summary decoding chosen on validation, test ROUGE |
| `<name>_test_fkd_bau_cum_results.json` | **final numbers**: keyphrase voting, `tom_tat_ROUGE-L`, `tu_khoa` (F1), `Combined` |
| `du_doan/<name>_test_fkd*.pkl` | per-article predictions |

### Run the steps one by one

These are exactly the commands that `run_pipeline` executes for the main model:

```bash
# 1. self-pretraining (40 epochs, keep ratio 0.5)
python -m transmtl.pretrain --out Results_Score/data_fkd/TienHL_SinhTK_CQK_GSG2_FTMT.pt \
    --epochs 40 --keep-ratio 0.5 --fixed-fasttext --token-gates

# 2. multi-task training; add --train-only to skip scoring, or --test-only to score an existing checkpoint
python -m transmtl.train --name SinhTK_CQK_GSG2_FTMT --mmoe 1 --syn 1 --mtl-extras --patience 10 \
    --generate-keywords --tie-weights --peak-lr 2e-4 --warmup-steps 2000 --regularize \
    --init-from Results_Score/data_fkd/TienHL_SinhTK_CQK_GSG2_FTMT.pt --fixed-fasttext --token-gates

# 3. choose summary decoding on validation, score test
python -m transmtl.select_summary_decoding --name SinhTK_CQK_GSG2_FTMT

# 4. keyphrase voting over beam hypotheses, final scores
python -m transmtl.keyword_voting --name SinhTK_CQK_GSG2_FTMT --beams 4,8
```

## Experiments

Every variant reuses the main recipe and changes one factor. Pass `--seed 41` / `--seed 43` and a name ending in
`_S41` / `_S43` for the other seeds. Variants that change stage 1 retrain it; the others reuse the main model's
stage-1 checkpoint (`--skip-pretrain --pretrain-ckpt Results_Score/data_fkd/TienHL_SinhTK_CQK_GSG2_FTMT.pt`,
abbreviated `$PT` below; for seeds 41/43 use `TienHL_SinhTK_CQK_GSG2_FTMT_S41.pt` / `_S43.pt`).

```bash
PT="--skip-pretrain --pretrain-ckpt Results_Score/data_fkd/TienHL_SinhTK_CQK_GSG2_FTMT.pt"
```

### Ablations (Table 12) and 2 × 2 Synonym × MMoE (Table 13)

| Variant | Command |
|---|---|
| w/o self-pretraining | `python -m transmtl.run_pipeline --name V4_KhongTienHL --no-pretrain` |
| w/o fastText fix | `python -m transmtl.run_pipeline --name V4_FastTextCu --old-fasttext` |
| w/o gradient balancing + PCGrad | `python -m transmtl.run_pipeline --name V4_NoPCGrad $PT --train-args "--no-pcgrad"` |
| w/o MMoE | `python -m transmtl.run_pipeline --name V4_NoMMoE --article-gates --pretrain-args "--no-mmoe" --train-args "--mmoe 0"` |
| w/o Synonym | `python -m transmtl.run_pipeline --name V4_NoSyn --pretrain-args "--no-synonym" --train-args "--syn 0"` |
| w/o MMoE and Synonym | `python -m transmtl.run_pipeline --name V4_NoMMoE_NoSyn --article-gates --pretrain-args "--no-mmoe --no-synonym" --train-args "--mmoe 0 --syn 0"` |
| article-level MMoE gates | `python -m transmtl.run_pipeline --name V4_CongBai --article-gates` |
| MMoE → shared FFN of equal size | `V3_FFN_CHIA_SE=1 python -m transmtl.run_pipeline --name V4PB_FFNChiaSe_S42` |
| learned → fixed task weights 0.5/0.5 | `V3_TRONG_SO_CO_DINH=1 python -m transmtl.run_pipeline --name V4PB_TrongSoCoDinh_S42 $PT` |
| train-only synonym resource | `V3_SYN_PATH=data/vietnamese_synonyms_train_only.json python -m transmtl.run_pipeline --name V4PB_SynTrain_S42` |

The train-only synonym file is created by `python experiments/revision/filter_synonyms_train_only.py`.

### Single-task variants of the same architecture

```bash
python -m transmtl.run_pipeline --name V4_ChiTomTat  $PT --train-args "--single-task sum"   # summary only
python -m transmtl.run_pipeline --name V4_ChiTuKhoa  $PT --train-args "--single-task key"   # keyphrases only
```

### Sensitivity

```bash
# synonym interpolation coefficient alpha (0 = main model, 1 = no synonym alignment)
for A in 0.25 0.5 0.75; do V3_SYN_ALPHA=$A python -m transmtl.run_pipeline --name V4PB_alpha${A}_S42; done
# MMoE gate-entropy regulariser lambda (main model: 0)
for L in 1e-5 1e-4 1e-3; do V3_MMOE_ENTROPY_LAMBDA=$L python -m transmtl.run_pipeline --name V4PB_lambda${L}_S42 $PT; done
```

### Robustness to hyper-parameters (3 seeds each)

| Variant | Environment variables |
|---|---|
| capacity down | `V3_NUM_LAYER=3 V3_NUM_HEADS=5 V3_DFF=768` |
| capacity up | `V3_NUM_LAYER=6 V3_NUM_HEADS=6 V3_DFF=1536` |
| fewer experts | `V3_MMOE_NUM_EXPERTS=2` |
| more experts | `V3_MMOE_NUM_EXPERTS=6 V3_MMOE_DROPOUT=0.05` |
| regularisation down | `V3_DROPOUT=0.2 V3_MMOE_ENTROPY_LAMBDA=1e-5` |
| regularisation up | `V3_DROPOUT=0.5 V3_MMOE_DROPOUT=0.05 V3_MMOE_GATE_TEMPERATURE=1.5 V3_MMOE_ENTROPY_LAMBDA=1e-4` |

```bash
for S in 41 42 43; do
  V3_NUM_LAYER=6 V3_NUM_HEADS=6 V3_DFF=1536 python -m transmtl.run_pipeline --seed $S --name V4DB_capacity_up_S$S
done
python experiments/robustness_anova.py          # repeated-measures ANOVA over the 18 runs
```

### Analysis scripts

They read the saved predictions and write JSON files to `Results_Score/data_fkd/` or `Results_Score/phan_bien/`.

| Script | Purpose |
|---|---|
| `experiments/compare_ablations.py --main <run> --variants "<run>:<label>,..." --out <file>.json` | paired bootstrap (2 000 resamples) of variants against a main run |
| `experiments/summarize_main_results.py` | main results and comparison with the pipelines (needs baselines) |
| `experiments/robustness_anova.py` | robustness study |
| `experiments/inference_speed.py [<run>]` | inference time on the whole test set (run alone on the GPU) |
| `experiments/revision/three_seed_summary.py`, `three_seed_metrics.py` | mean ± SD over seeds 41-43 |
| `experiments/revision/latency.py [<run>]`, `latency_baselines.py <system>` | batch-1 latency |
| `experiments/revision/routing_diagnostics.py [<run>]` | MMoE gate statistics on the test set |
| `experiments/revision/leakage_check.py`, `rescore_without_leaks.py` | near-duplicates between splits and re-scoring without them |
| `experiments/revision/data_analysis.py` | dataset statistics, synonym coverage, task-weight trajectory |
| `experiments/revision/filter_synonyms_train_only.py` | synonym resource restricted to training keyphrases |
| `experiments/revision/bertscore.py [<seed>]` | BERTScore (xlm-roberta-large) |
| `experiments/revision/sample_eval_articles.py` | stratified sample of 300 test articles |
| `experiments/revision/llm_judge.py` | LLM-as-a-judge (Qwen3-14B) on the sample |
| `experiments/revision/make_human_eval_sheets.py`, `human_eval_analysis.py`, `human_eval_extra.py` | blinded human-evaluation sheets and their analysis |
| `experiments/revision/pretrained_mtl_vs_single.py` | multi-task vs single-task mT5 |
| `experiments/revision/keyword_branch_comparison.py` | keyphrases from the auxiliary BIOES/CRF head vs the generative decoder, same checkpoints |
| `experiments/revision/bioes_label_stats.py` | statistics of the BIOES labels built for the auxiliary CRF loss |
| `experiments/revision/ablation_keyword_errors.py` | keyphrase error analysis of the 2 × 2 Synonym × MMoE ablation |
| `experiments/revision/mmoe_compute.py` | parameters and multiply–accumulates of the dense MMoE and the shared FFN |
| `experiments/revision/plot_task_weights.py` | figure of task-weight and validation-loss trajectories (3 seeds) |
| `experiments/revision/export_split_ids.py` | writes the split manifest in `splits/` |

### English experiment (CNN/DailyMail + KPTimes)

English has no public news corpus with editor summaries and editor keyphrases on the same article, so the two
tasks come from two standard corpora, with their standard splits:

| Task | Corpus | Train / validation / test | Licence |
|---|---|---|---|
| summaries | CNN/DailyMail 3.0.0 (`abisee/cnn_dailymail`) | 287 113 / 13 368 / 11 490 | Apache-2.0 |
| keyphrases | KPTimes (`taln-ls2n/kptimes`), input = title + body | 259 923 / 10 000 / 20 000 | CC-BY-4.0 |

The recipe is the one of the Vietnamese main model, with two differences: no synonym resource (the "w/o
Synonym" configuration), and every training step takes one CNN/DailyMail batch for the summary loss and one
KPTimes batch for the keyphrase loss (generation, auxiliary BIOES/CRF and class-weighted CE). The step itself
(gradient balancing + PCGrad + learned task weights, EMA, learning-rate schedule) is `transmtl.trainer`
unchanged; the English scripts only pass their own data loader, loss function and validation function to it.
One epoch draws 19 513 random articles from each corpus (the size of the Vietnamese training split).
Self-pretraining uses the Vietnamese budget too: 40 epochs over 19 513 training articles, half from each corpus.

```bash
python experiments/english/prepare_data.py            # download (about 14 GB with fastText), clean, tokenizer, caches
python experiments/english/run_english.py             # TransMTL: self-pretraining, training, test scoring
python experiments/english/run_english.py --task sum  # TransMTL-Sum (CNN/DailyMail only), same pretraining checkpoint
python experiments/english/run_english.py --task key  # TransMTL-Key (KPTimes only)
python experiments/english/run_english.py --mode test # re-score an existing checkpoint
python experiments/english/baselines_en.py lead3 bart-cnn pegasus-cnn kbir bart-kp
python experiments/english/baselines_en.py qwen --n 2000
python experiments/english/compare_en.py              # table + paired bootstrap -> Results_Score/english/SO_SANH_EN.json
```

| Script | Purpose |
|---|---|
| `experiments/english/prepare_data.py` | data under `data/english/` (`TRANSMTL_EN_DIR`): raw files, cleaned JSONL, tokenizer (40 000 tokens, train splits only), self-pretraining text, token caches |
| `experiments/english/train_en.py` | stage 2 on English (`--task both / sum / key`) |
| `experiments/english/score_en.py` | decoding selection on validation and test scoring: ROUGE-1/2/L/Lsum (Porter stemmer) on CNN/DailyMail; F1@M (micro), macro F1@M, F1@5, present / absent split (stemmed matching) on KPTimes |
| `experiments/english/baselines_en.py` | Lead-3, BART-large-CNN, PEGASUS-CNN/DM (released checkpoints), KBIR-KPTimes (released), BART-base One2Seq fine-tuned on KPTimes, Qwen3-8B zero-shot |
| `experiments/english/compare_en.py` | results table and paired bootstrap |
| `experiments/english/queue_gpu_en.sh` | order of the runs on one 32 GB GPU (TransMTL needs about 19 GB) |

Outputs go to `Results_Score/english/` and logs to `logs/english/`. BF16 autocast is on by default in
`run_english.py` (`V3_BF16=0` for FP32).

## Baselines

The single-task baselines (T5-small, ViT5, BARTpho, mT5, PhoBERT, BiLSTM, TextRank, LexRank, Qwen3) live in a
separate repository. `transmtl` itself does not need them: if `TRANSMTL_BASELINES_DIR` does not exist, the
scoring steps skip the comparison against the baselines. Scripts in `experiments/` that compare against the
baselines need that folder.

## Methodology

1. **Data.** The corpus is split once into training, validation and test sets (60/20/20). Texts are tokenised with a
   byte-level BPE vocabulary of 40 000 tokens; articles are cut to 512 tokens and summaries to 128.
2. **Embeddings.** Every BPE token is decoded to real text and initialised with its fastText vector (300 dimensions).
   Tokens of the same synonym group receive the mean vector of the group.
3. **Model.** A shared Transformer encoder (4 layers, 6 heads) is followed by an MMoE layer with 4 experts and one gate
   per task, computed for every token. Two pointer-generator decoders produce the summary and the keyphrase sequence
   (`phrase 1 <sep> phrase 2 ...`, present phrases first). A BIOES/CRF head serves as an auxiliary loss.
4. **Self-pretraining.** The model learns to generate key sentences removed from the training articles (gap-sentence
   generation). No external model, corpus or label is used.
5. **Multi-task training.** The gradient norms of the two tasks are balanced on the shared parameters, conflicts are
   removed with PCGrad and the task weights are learned. The checkpoint is chosen on the validation set.
6. **Decoding.** Summaries are generated by beam search. Keyphrases are obtained by voting over beam hypotheses. All
   decoding settings are chosen on the validation set, and the test set is scored once.
7. **Evaluation.** Summaries: ROUGE-1/2/L with a Vietnamese syllable tokenizer. Keyphrases: micro precision, recall and
   F1, with separate scores for present and absent keyphrases. Systems are compared with a paired bootstrap over
   articles (2 000 resamples), and the main results are reported over three seeds.

## Reproducibility notes

- A run is repeatable for a given seed on the same machine. A different GPU, or BF16 instead of FP32, changes
  the scores slightly; compare variants against a main run trained on the same machine and precision.
- The seed-42 numbers in the paper come from FP32 training on an RTX 5090. Some additional-seed runs used BF16
  or an RTX 4080 SUPER.
- `config.py` holds the default hyper-parameters. The `V3_*` environment variables override them for a whole
  run (stage 1, stage 2 and scoring all read the same values).

## Glossary of Vietnamese identifiers

Comments, messages and documentation are in English. Some variable names, result-file names and JSON keys are still
Vietnamese words without accents, because they are shared by the saved checkpoints, result files and analysis scripts.
The prompts of the LLM judge and the human-evaluation sheets are Vietnamese because they were used in that form.

| Identifier | Meaning |
|---|---|
| `tom_tat`, `tu_khoa`, `cum`, `bai` | summary, keyphrases, phrase, article |
| `du_doan`, `vang`, `ket_qua` | prediction, gold reference, results |
| `co_trong_bai`, `vang_mat` | present in the article, absent from the article |
| `cham`, `nap`, `giai_ma`, `sinh` | score, load, decode, generate |
| `bau_cum`, `bo_phieu`, `giu_dau` | phrase voting, voting, keep the top hypothesis |
| `chon`, `cach`, `diem`, `tong` | selected, method, normalised score, total |
| `cau_hinh`, `kien_truc`, `hau_to` | configuration, architecture, file suffix |
| `khoi_tao_tu`, `sua_fasttext`, `buoc_trong_so` | initialise from, decoded fastText look-up, weight tying |
| `can_bang_grad`, `trong_so_lop`, `giai_ma_am_tiet` | gradient balancing, class weights, syllable-level decoding |
| `lam_muot`, `bo_tu_enc`, `bo_tu_dec` | label smoothing, word dropout of the encoder / decoder input |
| `chi_tac_vu`, `khong_mmoe`, `khong_syn`, `khong_pcgrad` | single task only, without MMoE / synonyms / PCGrad |
| `dong_nghia`, `chuyen_gia`, `cong` | synonym, expert, gate |
| `phan_bien`, `cat_bo`, `do_ben`, `do_tre` | peer review, ablation, robustness, latency |
| `hieu`, `KTC`, `TB`, `so_bai`, `ty_le` | difference, confidence interval, mean, number of articles, rate |
| `TienHL_*`, `SinhTK_CQK_GSG2_FTMT` | self-pretraining checkpoint, run name of the main model |
| `V4_ChiTomTat`, `V4_ChiTuKhoa`, `V4_KhongTienHL` | summary-only, keyphrase-only, without self-pretraining |
| `đa nhiệm`, `chỉ tóm tắt`, `chỉ từ khoá` | multi-task, summary only, keyphrases only (system names) |
| `Tóm tắt vàng (biên tập viên)` | reference summary written by the editor |
| `Đúng nguồn`, `Bao quát`, `Mạch lạc`, `Không dư thừa` | faithfulness, coverage, coherence, non-redundancy |
| `Có lỗi sự kiện`, `Loại lỗi`, `có` / `không` | factual error, error type, yes / no |

Vietnamese names of command-line options (such as `--ten` for `--name`) are kept as aliases of the English ones.

## Citation

The paper is under review. Until it is published, please cite the manuscript and this repository:

```bibtex
@unpublished{dinh2026transmtl,
  title  = {TransMTL: A Lightweight Multi-Task Transformer with Multi-Gate Mixture-of-Experts for Joint
            Vietnamese Summarization and Keyphrase Generation},
  author = {Dinh, Thu Khanh and Hoang, Duc Trung and Vu, Duc Thi and Le, Hoang Son},
  year   = {2026},
  note   = {Manuscript under review. Code: https://github.com/ductrunglyn/DTK-TransMTL-2025}
}
```

`experiments/seke/seke_orig/` contains code of [SEKE](https://github.com/matejMartinc/SEKE_keyword_extraction)
(Martinc et al., Findings of EMNLP 2025); see its `PATCHES.md` for the changes.

## License and contributing

- **Code.** No license has been chosen yet. Until a `LICENSE` file is added, all rights are reserved by the authors;
  please contact them before reusing the code. `experiments/seke/seke_orig/` keeps its own MIT licence.
- **Data.** See the terms of use in [Dataset information](#dataset-information).
- **Contributing.** Report problems and suggestions in the
  [issue tracker](https://github.com/ductrunglyn/DTK-TransMTL-2025/issues). For a pull request, describe the change and
  keep code comments and messages in English.
