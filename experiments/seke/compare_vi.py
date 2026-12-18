"""SEKE vs TransMTL and PhoBERT on the Vietnamese test set, seed by seed (41, 42, 43), with paired bootstrap.

Same scorer as Table 6(b) (transmtl.evaluation.evaluate_keyphrase_full: micro P/R/F1 over all editor keyphrases,
present / absent split). Each seed of SEKE is paired with the same seed of TransMTL and of PhoBERT; the 95 % CI of
the F1 difference comes from 2 000 article-level paired bootstrap resamples.
Output: Results_Score/seke/SO_SANH_SEKE_VI.json
Run from the repo root: python experiments/seke/compare_vi.py
"""
import json, os, pickle, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
from transmtl import paths
from transmtl.evaluation import evaluate_keyphrase_full, _cum_co_trong_bai, tach_tu_xet_co_mat
sys.path.insert(0, paths.BASELINES_DIR)
from danh_gia import normalize_phrase
from du_lieu import doc_tap

KQ = os.path.join(paths.BASELINES_DIR, "ket_qua")
DD = os.path.join(ROOT, "Results_Score/data_fkd/du_doan")
test = doc_tap("test"); ids = [str(b["id"]) for b in test]
gold = [b["gold"] for b in test]; src = [b["content"] for b in test]


def load(system, seed):
    if system == "TransMTL":
        f = f"SinhTK_CQK_GSG2_FTMT{'' if seed == 42 else f'_S{seed}'}_test_fkd_bau_cum.pkl"
        p = pickle.load(open(os.path.join(DD, f), "rb")); m = dict(zip(map(str, p["article_id"]), p["pred_kws"]))
    else:
        d = {"PhoBERT": "tu_khoa_PhoBERT" + ("" if seed == 42 else f"_S{seed}"), "SEKE": f"tu_khoa_SEKE_mDeBERTa_S{seed}"}[system]
        m = {str(x["id"]): x["pred"] for x in pickle.load(open(os.path.join(KQ, d, "du_doan.pkl"), "rb"))}
    return [list(m.get(i, [])) for i in ids]


def counts(pred):
    """per-article (match, n_pred, n_gold) for all / present / absent."""
    c = np.zeros((len(pred), 9))
    for k, (pr, gt, s) in enumerate(zip(pred, gold, src)):
        ps = {normalize_phrase(x) for x in pr if str(x).strip()}; gs = {normalize_phrase(x) for x in gt if str(x).strip()}
        tu = tach_tu_xet_co_mat(s)  # 17/12
        gp = {g for g in gs if _cum_co_trong_bai(g, tu)}; pp = {p for p in ps if _cum_co_trong_bai(p, tu)}
        ga, pa = gs - gp, ps - pp
        c[k] = [len(ps & gs), len(ps), len(gs), len(pp & gp), len(pp), len(gp), len(pa & ga), len(pa), len(ga)]
    return c


def f1(c):
    p = c[..., 0] / np.maximum(c[..., 1], 1); r = c[..., 0] / np.maximum(c[..., 2], 1)
    return np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)


rng = np.random.default_rng(0); B = 2000
idx = rng.integers(0, len(ids), size=(B, len(ids)))
out = {"protocol": "Vietnamese test (6 504 articles), scorer of Table 6(b); paired bootstrap 2 000 resamples, 95 % CI",
       "per_seed": {}, "mean_sd": {}}
rows = {s: [] for s in ("TransMTL", "PhoBERT", "SEKE")}
for seed in (41, 42, 43):
    C = {}; res = {}
    for s in rows:
        pred = load(s, seed); r = evaluate_keyphrase_full(pred, gold, src); C[s] = counts(pred)
        res[s] = {"P": r["micro"]["Precision"], "R": r["micro"]["Recall"], "F1": r["micro"]["F1-score"],
                  "present_F1": r["present"]["F1-score"], "absent_F1": r["absent"]["F1-score"],
                  "phrases_per_article": float(np.mean([len({normalize_phrase(x) for x in p if str(x).strip()}) for p in pred]))}
        rows[s].append(res[s])
    for other in ("TransMTL", "PhoBERT"):
        for part, sl in (("F1", slice(0, 3)), ("present_F1", slice(3, 6)), ("absent_F1", slice(6, 9))):
            a = C[other][:, sl]; b = C["SEKE"][:, sl]
            d = f1(a[idx].sum(1)) - f1(b[idx].sum(1))
            res[f"{other}-SEKE_{part}"] = {"diff": float(f1(a.sum(0)) - f1(b.sum(0))),
                                           "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    out["per_seed"][seed] = res
    print(f"S{seed}: " + " | ".join(f"{s} F1 {res[s]['F1']:.4f}" for s in rows)
          + f" | TransMTL-SEKE {res['TransMTL-SEKE_F1']['diff']:+.4f} {np.round(res['TransMTL-SEKE_F1']['ci95'], 4)}"
          + f" | PhoBERT-SEKE {res['PhoBERT-SEKE_F1']['diff']:+.4f} {np.round(res['PhoBERT-SEKE_F1']['ci95'], 4)}", flush=True)
for s, rr in rows.items():
    out["mean_sd"][s] = {k: [float(np.mean([r[k] for r in rr])), float(np.std([r[k] for r in rr], ddof=1))] for k in rr[0]}
for other in ("TransMTL", "PhoBERT"):
    for part in ("F1", "present_F1", "absent_F1"):
        v = [out["per_seed"][s][f"{other}-SEKE_{part}"]["diff"] for s in (41, 42, 43)]
        out["mean_sd"][f"{other}-SEKE_{part}"] = [float(np.mean(v)), float(np.std(v, ddof=1)),
            f"{sum(out['per_seed'][s][f'{other}-SEKE_{part}']['ci95'][0] > 0 for s in (41, 42, 43))}/3 CI > 0"]
json.dump(out, open(os.path.join(ROOT, "Results_Score/seke/SO_SANH_SEKE_VI.json"), "w"), ensure_ascii=False, indent=2)
for k, v in out["mean_sd"].items():
    print(k, v if "-" in k else {m: f"{a:.4f} ± {b:.4f}" for m, (a, b) in v.items()})
