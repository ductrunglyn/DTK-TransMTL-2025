"""R3.7 - training trajectories of the main model (seeds 42, 41, 43), parsed from the training logs.

Panels: (a) learned summary-task weight w_sum = softmax(theta)_sum (w_key = 1 - w_sum; floor 0.25 never reached),
(b) validation summary loss, (c) validation keyphrase loss (both un-weighted). The ratio of the summary and keyphrase
gradient norms on the shared parameters before balancing is logged with one decimal only (0.4-0.6 in every epoch and
seed), so it is reported in the caption and in QUY_DAO_3SEED.csv rather than plotted.
The marker on each line is the epoch of the selected checkpoint. No model is run.
Output: Results_Score/phan_bien/HINH_QUY_DAO_TRONG_SO.png / .pdf and QUY_DAO_3SEED.csv
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RUNS = {42: "SinhTK_CQK_GSG2_FTMT", 41: "SinhTK_CQK_GSG2_FTMT_S41", 43: "SinhTK_CQK_GSG2_FTMT_S43"}
COLOR = {41: "#257de0", 42: "#f47230", 43: "#00b894"}       # categorical slots 1-3 (validated, all pairs)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def doc_log(path):
    rows, ep, best = [], None, None
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.match(r"Epoch (\d+)/\d+ \| Train Loss ([\d.]+) \| Val SumLoss ([\d.]+) \| Val KeyLoss ([\d.]+)", line)
        if m:
            ep = {"epoch": int(m[1]), "train_loss": float(m[2]), "val_loss_sum": float(m[3]), "val_loss_key": float(m[4])}
            rows.append(ep); continue
        if ep is None:
            continue
        m = re.search(r"Auto-balancing weights: Sum ~ ([\d.]+), Key ~ ([\d.]+)", line)
        if m:
            ep["w_sum"], ep["w_key"] = float(m[1]), float(m[2])
        m = re.search(r"\|(?:grad tom tat|summary grad)\| / \|(?:grad tu khoa|keyphrase grad)\|.*: ([\d.]+)", line)
        if m:
            ep["grad_ratio"] = float(m[1])
        m = re.search(r"Val Score ([\d.]+)", line)
        if m:
            ep["val_score"] = float(m[1])
        if "Saved BEST" in line:
            best = ep["epoch"]
    return pd.DataFrame(rows), best


data = {}
for s, run in RUNS.items():
    df, best = doc_log(f"logs/data_fkd/{run}.log")
    df["seed"] = s
    data[s] = (df, best)
_os.makedirs("Results_Score/phan_bien", exist_ok=True)
pd.concat([d for d, _ in data.values()]).to_csv("Results_Score/phan_bien/QUY_DAO_3SEED.csv", index=False)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlesize": 9.5, "axes.titleweight": "bold"})
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharex=True)
PANELS = [("w_sum", "(a) Summary weight $w_{sum}$", None),
          ("val_loss_sum", "(b) Val. summary loss", None),
          ("val_loss_key", "(c) Val. keyphrase loss", None)]
for ax, (col, title, _) in zip(axes.flat, PANELS):
    for s in (41, 42, 43):
        df, best = data[s]
        ax.plot(df["epoch"], df[col], color=COLOR[s], lw=1.4, solid_capstyle="round",
                label=f"seed {s}")
        b = df[df["epoch"] == best]
        ax.plot(b["epoch"], b[col], "o", ms=5.5, color=COLOR[s], mec="white", mew=1.2, zorder=3)
    ax.set_title(title, loc="left", color=TEXT)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].axhline(0.5, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
axes[0].text(1, 0.4985, "fixed-weight control (0.5)", color=TEXT2, fontsize=7.5, va="top")
for ax in axes:
    ax.set_xlabel("Epoch")
axes[0].set_ylabel("weight"); axes[1].set_ylabel("NLL"); axes[2].set_ylabel("NLL")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, -0.02, "Markers: epoch of the selected checkpoint (seeds 41 and 43 both at epoch 31). "
         "The summary-weight floor (0.25) is never reached.",
         ha="center", color=TEXT2, fontsize=7.5)
fig.tight_layout(rect=(0, 0.02, 1, 0.9), w_pad=1.2)
for ext in ("png", "pdf"):
    fig.savefig(f"Results_Score/phan_bien/HINH_QUY_DAO_TRONG_SO.{ext}", dpi=300, bbox_inches="tight")
for s in (41, 42, 43):
    df, best = data[s]
    print(f"seed {s}: {len(df)} epochs, best {best}, w_sum range [{df.w_sum.min():.3f}, {df.w_sum.max():.3f}], "
          f"at best {df[df.epoch == best].w_sum.iloc[0]:.3f}, grad ratio [{df.grad_ratio.min()}, {df.grad_ratio.max()}]")
