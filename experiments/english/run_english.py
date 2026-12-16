"""R1.2 - end-to-end English run of TransMTL (CNN/DailyMail + KPTimes), mirroring transmtl/run_pipeline.py.

Steps
  0. prepare_data.py        download, clean, tokenizer, caches (skipped when done)
  1. transmtl.pretrain      self-pretraining on 19 513 English training articles, 40 epochs, keep ratio 0.5
                            (shared by the three variants; no synonym resource)
  2. train_en.py            multi-task (--task both) or single-task (--task sum | key) training
  3. score_en.py            decoding selection on validation, test scoring

Modes: --mode full (1-3) | train (1-2) | test (3)
  python experiments/english/run_english.py                         # TransMTL, seed 42
  python experiments/english/run_english.py --task sum              # TransMTL-Sum (CNN/DM only)
  python experiments/english/run_english.py --task key              # TransMTL-Key (KPTimes only)
  python experiments/english/run_english.py --mode test             # re-score an existing checkpoint
Outputs: Results_Score/english/<name>.pt, <name>_test_en_results.json; logs in logs/english/.
BF16 autocast + TF32 is on by default here (V3_BF16=1); set V3_BF16=0 for FP32.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

from transmtl import paths  # noqa: E402

NAMES = {"both": "EN_TransMTL", "sum": "EN_TransMTL_Sum", "key": "EN_TransMTL_Key"}
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mode", choices=["full", "train", "test"], default="full")
ap.add_argument("--task", choices=["both", "sum", "key"], default="both")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--name", default=None)
ap.add_argument("--pretrain-ckpt", default=None, help="default <runs dir>/TienHL_EN_S<seed>.pt (built when missing)")
a = ap.parse_args()

name = a.name or (NAMES[a.task] + ("" if a.seed == 42 else f"_S{a.seed}"))
runs, logs = paths.RUNS_DIR, paths.LOGS_DIR
os.chdir(paths.ROOT)
os.makedirs(runs, exist_ok=True)
os.makedirs(logs, exist_ok=True)
ck_pt = a.pretrain_ckpt or os.path.join(runs, f"TienHL_EN_S{a.seed}.pt")
os.environ.update(V3_SEED=str(a.seed), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
os.environ.setdefault("V3_BF16", "1")


def step(title, log, args):
    print(f"[{time.strftime('%F %T')}] {title} -> {log}", flush=True)
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, *args], stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        sys.exit(f"step '{title}' failed (exit code {rc}); see {log}")


if not os.path.exists(os.path.join(C.CACHE, "kptimes_test.pkl")) or not os.path.exists(os.environ["TRANSMTL_FASTTEXT"]):
    step("prepare English data", f"{logs}/prepare_data.log", [os.path.join(HERE, "prepare_data.py")])
if a.mode != "test":
    if not os.path.exists(ck_pt):
        step("self-pretraining (English)", f"{logs}/{os.path.basename(ck_pt)[:-3]}.log",
             ["-m", "transmtl.pretrain", "--split-dir", C.GSG_DIR, "--out", ck_pt, "--epochs", "40",
              "--keep-ratio", "0.5", "--fixed-fasttext", "--token-gates", "--no-synonym"])
    step(f"training ({a.task})", f"{logs}/{name}.log",
         [os.path.join(HERE, "train_en.py"), "--name", name, "--task", a.task, "--init-from", ck_pt])
if a.mode != "train":
    step("test scoring", f"{logs}/{name}_score.log", [os.path.join(HERE, "score_en.py"), "--name", name])
print(f"[{time.strftime('%F %T')}] done: {os.path.join(runs, name)}", flush=True)
