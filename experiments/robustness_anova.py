# robustness_anova.py — Bang 12–14 cua ban thao (muc 4.5, 5.4) cho v4 (05/12/2026).
#   Bang 12: R-L, F1, Combined cua 7 cau hinh x 3 seed (41, 42, 43).
#   Bang 13: RM-ANOVA trong tung nhom (3 muc: goc / tang / giam; seed = doi tuong lap), DF (2, 4).
#   Bang 14: diem do ben tong hop = TB Combined(tang, giam) / Combined(goc), theo nhom x seed;
#            RM-ANOVA theo nhom (khoi = seed), DF (2, 4).
#   eta^2 = eta^2 tung phan = SS_dieu_kien / (SS_dieu_kien + SS_sai_so) (cach thuong bao kem RM-ANOVA).
#   Kiem tra cheo bang statsmodels AnovaRM neu co. Chi dung seed co DU ca 3 muc trong nhom (in canh bao neu thieu).
#   Ra: Results_Score/data_fkd/DO_BEN_V4.json
import json, os, sys
import numpy as np
from scipy import stats

R = "Results_Score/data_fkd/"
SEEDS = [41, 42, 43]
NHOM = {"capacity": ("capacity_up", "capacity_down"),
        "regularization": ("regularization_up", "regularization_down"),
        "experts": ("more_experts", "fewer_experts")}


def ten(b, s):
    if b == "goc":
        return "SinhTK_CQK_GSG2_FTMT" if s == 42 else f"SinhTK_CQK_GSG2_FTMT_S{s}"
    return f"V4DB_{b}_S{s}"


def diem(b, s):
    p = R + ten(b, s) + "_test_fkd_bau_cum_results.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    rl, f1 = d["tom_tat_ROUGE-L"], d["tu_khoa"]["micro"]["F1-score"]
    return {"R-L": rl, "F1": f1, "Combined": (rl + f1) / 2}


def rm_anova(Y):
    """Y: mang (n_doi_tuong, k_dieu_kien). Tra F, df1, df2, p, eta2 tung phan."""
    n, k = Y.shape
    tb = Y.mean()
    ss_dk = n * ((Y.mean(0) - tb) ** 2).sum()
    ss_dt = k * ((Y.mean(1) - tb) ** 2).sum()
    ss_tong = ((Y - tb) ** 2).sum()
    ss_ss = ss_tong - ss_dk - ss_dt
    df1, df2 = k - 1, (k - 1) * (n - 1)
    F = (ss_dk / df1) / (ss_ss / df2)
    return {"F": float(F), "df": [df1, df2], "p": float(stats.f.sf(F, df1, df2)),
            "eta2_tung_phan": float(ss_dk / (ss_dk + ss_ss)), "n_seed": int(n)}


def kiem_cheo(Y, ten_dk):
    try:
        import pandas as pd
        from statsmodels.stats.anova import AnovaRM
    except Exception:
        return None
    rows = [{"seed": i, "dk": ten_dk[j], "y": Y[i, j]} for i in range(Y.shape[0]) for j in range(Y.shape[1])]
    r = AnovaRM(pd.DataFrame(rows), "y", "seed", within=["dk"]).fit().anova_table
    return {"F": float(r["F Value"].iloc[0]), "p": float(r["Pr > F"].iloc[0])}


bang12 = {s: {b: diem(b, s) for b in ["goc"] + [x for v in NHOM.values() for x in v]} for s in SEEDS}
thieu = [(b, s) for s in SEEDS for b, v in bang12[s].items() if v is None]
if thieu:
    print("CANH BAO — chua co:", ", ".join(f"{b}_S{s}" for b, s in thieu))

bang13, do_ben = {}, {}
for g, (len_, xuong) in NHOM.items():
    ss = [s for s in SEEDS if all(bang12[s][b] for b in ("goc", len_, xuong))]
    if len(ss) < 2:
        print(f"[{g}] chua du seed ({ss})"); continue
    Y = np.array([[bang12[s][b]["Combined"] for b in ("goc", len_, xuong)] for s in ss])
    bang13[g] = rm_anova(Y) | {"seed": ss, "kiem_cheo_statsmodels": kiem_cheo(Y, ["goc", "tang", "giam"]),
                               "TB_Combined": dict(zip(("goc", len_, xuong), Y.mean(0).round(4).tolist()))}
    do_ben[g] = {s: (bang12[s][len_]["Combined"] + bang12[s][xuong]["Combined"]) / 2 / bang12[s]["goc"]["Combined"] for s in ss}

ss14 = [s for s in SEEDS if all(s in do_ben.get(g, {}) for g in NHOM)]
bang14 = None
if len(ss14) >= 2:
    Y = np.array([[do_ben[g][s] for g in NHOM] for s in ss14])
    bang14 = rm_anova(Y) | {"seed": ss14, "kiem_cheo_statsmodels": kiem_cheo(Y, list(NHOM))}

kq = {"bang12": {str(s): v for s, v in bang12.items()}, "bang13": bang13,
      "diem_do_ben": {g: {str(s): v for s, v in d.items()} for g, d in do_ben.items()}, "bang14": bang14,
      "thieu": [f"{b}_S{s}" for b, s in thieu]}
json.dump(kq, open(R + "DO_BEN_V4.json", "w"), ensure_ascii=False, indent=2)

print("\nBang 13 (RM-ANOVA trong nhom, Combined):")
for g, r in bang13.items():
    kc = r["kiem_cheo_statsmodels"]
    print(f"  {g:15s} seed {r['seed']}  F({r['df'][0]},{r['df'][1]}) = {r['F']:.2f}  p = {r['p']:.4f}  eta2 = {r['eta2_tung_phan']:.2f}"
          f"  TB {r['TB_Combined']}" + (f"  [statsmodels F {kc['F']:.2f} p {kc['p']:.4f}]" if kc else ""))
print("\nDiem do ben (TB tang/giam / goc):")
for g, d in do_ben.items():
    print(f"  {g:15s} " + "  ".join(f"S{s} {v:.4f}" for s, v in d.items()))
if bang14:
    print(f"\nBang 14: F({bang14['df'][0]},{bang14['df'][1]}) = {bang14['F']:.2f}  p = {bang14['p']:.4f}  eta2 = {bang14['eta2_tung_phan']:.2f}  seed {bang14['seed']}")
else:
    print("\nBang 14: chua du seed")
