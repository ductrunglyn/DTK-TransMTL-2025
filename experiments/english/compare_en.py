"""R1.2 - English results table and paired bootstrap (2 000 resamples, seed 42).

Rows: TransMTL (multi-task), TransMTL-Sum + TransMTL-Key (single-task pair), Lead-3, BART-large-CNN,
PEGASUS-CNN/DM, KBIR-KPTimes, BART-base One2Seq (KPTimes), SEKE (after stage 1 and after the published
stage-2 fine-tuning on KPTimes-valid, experiments/seke/run_seke.py), Qwen3-8B (fixed 2 000-article subsets).
Summary metrics on CNN/DM test, keyphrase metrics on KPTimes test. Because the two tasks use different
articles, Combined = (ROUGE-L + micro F1@M) / 2 is bootstrapped by resampling the CNN/DM and the KPTimes test
articles independently (the same resamples for every system, so differences are paired).

  python experiments/english/compare_en.py
Output: Results_Score/english/SO_SANH_EN.json
"""
import json
import os
import pickle

import common as C  # noqa: E402
import numpy as np

from transmtl import paths

R = paths.RUNS_DIR
DD, BL = os.path.join(R, "du_doan"), os.path.join(R, "baselines")
NB, SEED = 2000, 42


def load(p):
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


ct, kt = C.load_cache("cnndm", "test"), C.load_cache("kptimes", "test")
sum_ids, key_ids = list(ct["article_id"]), list(kt["article_id"])
gold = dict(zip(key_ids, kt["gold"]))


def sum_vec(d):
    m = dict(zip(d["article_id"], d["rougeL"]))
    return np.array([m.get(i, np.nan) for i in sum_ids])


def key_mat(d):
    m = dict(zip(d["article_id"], d["pred"]))
    return np.array([C.counts(m[i], gold[i]) if i in m else (np.nan,) * 3 for i in key_ids], dtype=float)


systems = {}


def add(name, s=None, k=None):
    systems[name] = {"sum": sum_vec(s) if s else None, "key": key_mat(k) if k else None}


add("TransMTL", load(f"{DD}/EN_TransMTL_test_en_sum.pkl"), load(f"{DD}/EN_TransMTL_test_en_key.pkl"))
add("TransMTL-Sum + TransMTL-Key", load(f"{DD}/EN_TransMTL_Sum_test_en_sum.pkl"), load(f"{DD}/EN_TransMTL_Key_test_en_key.pkl"))
add("Lead-3", load(f"{BL}/lead3_pred.pkl"))
add("BART-large-CNN", load(f"{BL}/bart_large_cnn_pred.pkl"))
add("PEGASUS-CNN/DM", load(f"{BL}/pegasus_cnn_dm_pred.pkl"))
add("KBIR-KPTimes", k=load(f"{BL}/kbir_pred.pkl"))
add("BART-base One2Seq", k=load(f"{BL}/bart_kp_pred.pkl"))
add("SEKE (stage 1)", k=load(f"{BL}/seke_stage1_pred.pkl"))
add("SEKE", k=load(f"{BL}/seke_stage2_pred.pkl"))
q = load(f"{BL}/qwen3_8b_pred.pkl")
if q:
    qs = q["summary"]
    rl = C.rouge_scores([ct["ref"][sum_ids.index(i)] for i in qs["article_id"]], qs["pred"])[1]
    add("Qwen3-8B (2 000-article subsets)", {"article_id": qs["article_id"], "rougeL": rl}, q["keyphrases"])


def f1(k):
    m, p, g = np.nansum(k, 0)
    P, Rr = m / max(p, 1), m / max(g, 1)
    return 2 * P * Rr / max(P + Rr, 1e-12)


rng = np.random.RandomState(SEED)
bs_s = [rng.randint(0, len(sum_ids), len(sum_ids)) for _ in range(NB)]
bs_k = [rng.randint(0, len(key_ids), len(key_ids)) for _ in range(NB)]


def stat(sys_, which, ix_s=None, ix_k=None, mask_s=None, mask_k=None):
    s, k = sys_["sum"], sys_["key"]
    rl = None if s is None else np.nanmean((s if ix_s is None else s[ix_s])[mask_s if mask_s is not None else slice(None)])
    fk = None if k is None else f1((k if ix_k is None else k[ix_k])[mask_k if mask_k is not None else slice(None)])
    return {"R-L": rl, "F1": fk, "Combined": None if (rl is None or fk is None) else (rl + fk) / 2}[which]


def ci(a, b, which):
    """Paired bootstrap of a - b on the articles both systems were scored on."""
    ms = None if a["sum"] is None or b["sum"] is None else ~(np.isnan(a["sum"]) | np.isnan(b["sum"]))
    mk = None if a["key"] is None or b["key"] is None else ~(np.isnan(a["key"][:, 0]) | np.isnan(b["key"][:, 0]))
    d0 = stat(a, which, mask_s=ms, mask_k=mk) - stat(b, which, mask_s=ms, mask_k=mk)
    ds = []
    for ix_s, ix_k in zip(bs_s, bs_k):
        msk_s = None if ms is None else ms[ix_s]
        msk_k = None if mk is None else mk[ix_k]
        ds.append(stat(a, which, ix_s, ix_k, msk_s, msk_k) - stat(b, which, ix_s, ix_k, msk_s, msk_k))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return {"diff": float(d0), "CI95": [float(lo), float(hi)], "n_sum": None if ms is None else int(ms.sum()),
            "n_key": None if mk is None else int(mk.sum())}


out = {"rows": {}, "paired": {}}
for n, s in systems.items():
    if s["sum"] is None and s["key"] is None:
        continue
    out["rows"][n] = {w: stat(s, w) for w in ("R-L", "F1", "Combined")}
    out["rows"][n]["n_sum"] = None if s["sum"] is None else int((~np.isnan(s["sum"])).sum())
    out["rows"][n]["n_key"] = None if s["key"] is None else int((~np.isnan(s["key"][:, 0])).sum())
main = systems["TransMTL"]
for n, s in systems.items():
    if n == "TransMTL" or n not in out["rows"]:
        continue
    out["paired"][f"TransMTL - {n}"] = {w: ci(main, s, w) for w in ("R-L", "F1", "Combined")
                                        if out["rows"][n][w] is not None and out["rows"]["TransMTL"][w] is not None}
for n, r in out["rows"].items():
    f = lambda x: "  -   " if x is None else f"{x:.4f}"
    print(f"{n:34s} R-L {f(r['R-L'])} | F1@M {f(r['F1'])} | Combined {f(r['Combined'])} | n {r['n_sum']}/{r['n_key']}")
for n, d in out["paired"].items():
    print(n, {w: f"{v['diff']:+.4f} [{v['CI95'][0]:+.4f}; {v['CI95'][1]:+.4f}]" for w, v in d.items()})
for p in (f"{R}/EN_TransMTL_test_en_results.json", f"{R}/EN_TransMTL_Sum_test_en_results.json", f"{R}/EN_TransMTL_Key_test_en_results.json"):
    if os.path.exists(p):
        out.setdefault("full_results", {})[os.path.basename(p)] = json.load(open(p))
for f in sorted(os.listdir(BL)) if os.path.isdir(BL) else []:
    if f.endswith("_results.json"):
        out.setdefault("baseline_results", {})[f] = json.load(open(os.path.join(BL, f)))
json.dump(out, open(os.path.join(R, "SO_SANH_EN.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("->", os.path.join(R, "SO_SANH_EN.json"))
