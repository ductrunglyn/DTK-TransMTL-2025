"""End-to-end recipe of the main TransMTL model (and of every variant built on it).

Steps
  1. transmtl.pretrain                 self-pretraining by gap-sentence generation (40 epochs, keep ratio 0.5)
  2. transmtl.train                    multi-task training initialised from step 1, then test scoring
  3. transmtl.select_summary_decoding  choose summary decoding on validation, score the test split
  4. transmtl.keyword_voting           vote keyphrases over beam hypotheses, final test scores

Modes
  --mode full   steps 1-4 (default)
  --mode train  steps 1-2 without scoring (checkpoint only)
  --mode test   scoring only (steps 2-4 on an existing checkpoint)

Examples (run from the repository root)
  python -m transmtl.run_pipeline                                   # main model, seed 42
  python -m transmtl.run_pipeline --seed 41                         # main model, seed 41
  python -m transmtl.run_pipeline --mode test                       # re-score the seed-42 checkpoint
  python -m transmtl.run_pipeline --name V4_NoMMoE --pretrain-args "--no-mmoe" --train-args "--mmoe 0"

The final result file is <runs dir>/<name>_test_fkd_bau_cum_results.json; logs go to TRANSMTL_LOGS_DIR (default logs/data_fkd).
"""
import argparse
import os
import subprocess
import sys
import time

from . import paths

MAIN = "SinhTK_CQK_GSG2_FTMT"
COMMON = ["--fixed-fasttext", "--token-gates"]
TRAIN_ARGS = ["--mmoe", "1", "--syn", "1", "--mtl-extras", "--patience", "10", "--generate-keywords",
              "--tie-weights", "--peak-lr", "2e-4", "--warmup-steps", "2000", "--regularize"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mode", choices=["full", "train", "test"], default="full")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--name", default=None, help=f"run name (default {MAIN} for seed 42, {MAIN}_S<seed> otherwise)")
ap.add_argument("--pretrain-ckpt", default=None, help="self-pretraining checkpoint (default <runs dir>/TienHL_<name>.pt)")
ap.add_argument("--skip-pretrain", action="store_true", help="reuse an existing --pretrain-ckpt instead of running step 1")
ap.add_argument("--no-pretrain", action="store_true", help="ablation: no self-pretraining, random initialisation")
ap.add_argument("--pretrain-args", default="", help='extra flags for step 1, e.g. "--no-mmoe"')
ap.add_argument("--train-args", default="", help='extra flags for step 2, e.g. "--single-task sum"; later flags win, '
                                                  'so "--mmoe 0" overrides the default')
ap.add_argument("--article-gates", action="store_true", help="ablation: one MMoE gate per article instead of per token")
ap.add_argument("--old-fasttext", action="store_true", help="ablation: original fastText lookup on raw BPE byte strings")
ap.add_argument("--beams", default="4,8")
a = ap.parse_args()

COMMON = [f for f in COMMON if not ((a.article_gates and f == "--token-gates") or (a.old_fasttext and f == "--fixed-fasttext"))]
name = a.name or (MAIN if a.seed == 42 else f"{MAIN}_S{a.seed}")
runs = paths.RUNS_DIR
ck = a.pretrain_ckpt or os.path.join(runs, f"TienHL_{name}.pt")
os.chdir(paths.ROOT)
logs = paths.LOGS_DIR
os.makedirs(logs, exist_ok=True)
os.environ.update(V3_SEED=str(a.seed), TF_CPP_MIN_LOG_LEVEL="3", USE_TF="0", TRANSFORMERS_NO_TF="1",
                  PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def step(title, log, module, args):
    print(f"[{time.strftime('%F %T')}] {title} -> {log}", flush=True)
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, "-m", module, *args], stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        sys.exit(f"step '{title}' failed (exit code {rc}); see {log}")


init = []
if not a.no_pretrain:
    init = ["--init-from", ck]
    if a.mode != "test":
        if a.skip_pretrain:
            if not os.path.isfile(ck):
                sys.exit(f"missing pretraining checkpoint {ck}")
        else:
            step("self-pretraining", f"{logs}/TienHL_{name}.log", "transmtl.pretrain",
                 ["--out", ck, "--epochs", "40", "--keep-ratio", "0.5", *COMMON, *a.pretrain_args.split()])

train = ["--name", name, *TRAIN_ARGS, *init, *COMMON, *a.train_args.split()]
if a.mode == "full":
    step("multi-task training + test", f"{logs}/{name}.log", "transmtl.train", train)
elif a.mode == "train":
    step("multi-task training", f"{logs}/{name}.log", "transmtl.train", [*train, "--train-only"])
    print(f"[{time.strftime('%F %T')}] done: checkpoint {os.path.join(runs, name + '.pt')}")
    sys.exit(0)
else:
    if not os.path.isfile(os.path.join(runs, f"{name}.pt")):
        sys.exit(f"missing checkpoint {os.path.join(runs, name + '.pt')}")
    step("test scoring", f"{logs}/{name}_test.log", "transmtl.train", [*train, "--test-only"])
step("summary decoding selection", f"{logs}/{name}_giai_ma_tt.log", "transmtl.select_summary_decoding",
     ["--name", name])
step("keyphrase voting", f"{logs}/{name}_bau_cum.log", "transmtl.keyword_voting",
     ["--name", name, "--beams", a.beams])
print(f"[{time.strftime('%F %T')}] done: {os.path.join(runs, name + '_test_fkd_bau_cum_results.json')}")
