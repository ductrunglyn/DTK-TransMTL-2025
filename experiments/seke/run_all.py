"""Run every SEKE job, in parallel as far as GPU memory allows.

  python experiments/seke/run_all.py [--wait-english] [--only vi|en]

--wait-english  first wait until no English-experiment process is running (experiments/english/*, baselines_en.py)
Jobs: Vietnamese seeds 41, 42, 43 and KPTimes stage 1 start one after another, each only when the GPU has enough
free memory and at least 3 minutes after the previous start (memory has ramped up by then); KPTimes stage 2 starts
when stage 1 has finished. Logs: logs/seke/<job>.log and logs/seke/run_all.log.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LOG = os.path.join(ROOT, "logs", "seke")
PY = os.environ.get("SEKE_PYTHON", sys.executable)
os.makedirs(LOG, exist_ok=True)


def say(msg):
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOG, "run_all.log"), "a") as f:
        f.write(line + "\n")


def english_running():
    me = os.getpid()
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == me:
            continue
        try:
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if ("experiments/english/" in cmd or "baselines_en.py" in cmd) and "run_all.py" not in cmd:
            return True
    return False


def free_gb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) / 1024


def start(name, args):
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3", PYTHONHASHSEED="0", PYTHONUNBUFFERED="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    f = open(os.path.join(LOG, f"{name}.log"), "w")
    p = subprocess.Popen([PY, os.path.join(HERE, "run_seke.py"), *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    say(f"start {name} (pid {p.pid}): run_seke.py {' '.join(args)} | GPU free {free_gb():.1f} GB")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-english", action="store_true")
    ap.add_argument("--only", choices=["vi", "en"])
    a = ap.parse_args()
    if a.wait_english:
        say("waiting for the English experiment to finish")
        while english_running():
            time.sleep(60)
        say("English experiment finished")
    queue = []
    if a.only in (None, "vi"):
        queue += [(f"SEKE_vi_S{s}", ["--lang", "vi", "--seed", str(s)], 11) for s in (41, 42, 43)]
    if a.only in (None, "en"):
        queue += [("SEKE_kptimes_stage1_S42", ["--lang", "en", "--stage", "1", "--seed", "42", "--workers", "0"], 5)]
    running, last = {}, 0.0
    while queue or running:
        if queue and time.time() - last >= 180 and free_gb() >= queue[0][2]:
            name, args, _ = queue.pop(0)
            running[name] = start(name, args)
            last = time.time()
        for name, p in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[name]
            say(f"end {name}: exit {rc}")
            if name == "SEKE_kptimes_stage1_S42" and rc == 0:
                queue.append(("SEKE_kptimes_stage2_S42", ["--lang", "en", "--stage", "2", "--seed", "42", "--workers", "0"], 5))
        time.sleep(20)
    say("all SEKE jobs finished")


if __name__ == "__main__":
    main()
