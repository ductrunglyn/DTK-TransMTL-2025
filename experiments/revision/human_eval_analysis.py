"""R1.4 — phân tích đánh giá bằng người (gan_nhan_300): độ hợp lệ, đồng thuận, điểm theo hệ, so với LLM giám khảo.
Tự nhận mọi file gan_nhan_300/PHIEU_GAN_NHAN_300_EVALUATED_*.xlsx (2, 3, ... người chấm; tất cả đều chấm tay — người dùng xác nhận 12/12/2026).
Đồng thuận: Krippendorff α (thứ bậc cho thang 1–5, danh định cho cờ lỗi) cho TẤT CẢ người chấm; κ (trọng số bậc 2) theo từng cặp.
Điểm cuối = trung bình các người chấm.
Ra: Results_Score/phan_bien/DANH_GIA_NGUOI_300_GOP.csv và DANH_GIA_NGUOI_300_TOM_TAT.json."""
import pandas as pd, numpy as np, json, re, glob, itertools, os
from sklearn.metrics import cohen_kappa_score
from scipy.stats import spearmanr, wilcoxon

G = 'gan_nhan_300/'
C = ['Đúng nguồn (1-5)', 'Bao quát (1-5)', 'Mạch lạc (1-5)', 'Không dư thừa (1-5)']
CN = ['dung_nguon', 'bao_quat', 'mach_lac', 'khong_du_thua']
HE = ['Tóm tắt vàng (biên tập viên)', 'BARTpho-syllable', 'mT5-base đa nhiệm + CRF', 'TransMTL v4']
TM = 'TransMTL v4'
ngan = lambda c: c.split(' (')[0]

# ---------- đọc + kiểm tra hợp lệ ----------
goc = pd.read_excel(G + 'PHIEU_GAN_NHAN_300.xlsx', sheet_name='Phieu', dtype=str)
k = pd.read_csv('Results_Score/phan_bien/GAN_NHAN_300_KHOA.csv')
FILES = sorted(glob.glob(G + 'PHIEU_GAN_NHAN_300_EVALUATED_*.xlsx'))
assert len(FILES) >= 2, FILES


def doc(f):
    d = pd.read_excel(f, sheet_name='Phieu', dtype=str)
    ten = os.path.basename(f)
    assert len(d) == len(goc) == 1200, (ten, len(d))
    for c in ['STT bài', 'Mã bản', 'article_id']:
        assert (d[c].values == goc[c].values).all(), (ten, c, 'lệch so với phiếu gốc')
    for c in C:
        assert d[c].notna().all(), (ten, c, 'còn ô trống')
        d[c] = d[c].astype(float).astype(int)
        assert d[c].between(1, 5).all(), (ten, c, 'ngoài 1–5')
    loi = d['Có lỗi sự kiện'].str.strip().str.lower()
    assert loi.isin(['có', 'không']).all(), (ten, 'cờ lỗi', loi.unique())
    d['loi'] = (loi == 'có').astype(int)
    d['stt'] = d['STT bài'].astype(int)
    d['he'] = d.merge(k, left_on=['stt', 'Mã bản'], right_on=['stt', 'ma_ban'], how='left')['he_thong'].values
    assert d.he.notna().all()
    canh = ((d['Đúng nguồn (1-5)'] <= 2) & (d.loi == 0)).sum()
    print(f"{ten}: hợp lệ; tỉ lệ có lỗi {d.loi.mean():.1%}; Đúng nguồn ≤2 mà không báo lỗi: {canh}")
    return d


N = [doc(f) for f in FILES]
R = len(N)
TEN = [f'N{i+1}' for i in range(R)]
for d in N[1:]:
    assert (d.he.values == N[0].he.values).all()
he = N[0].he.values


def kalpha(M, K=5, ordinal=True):
    """Krippendorff α, M: (đơn vị × người chấm), không thiếu; giá trị 1..K (thứ bậc) hoặc 0..K-1 (danh định)."""
    M = np.asarray(M, int)
    if not ordinal:
        M = M + 1
    o = np.zeros((K, K))
    m = M.shape[1]
    for row in M:
        for i, j in itertools.permutations(range(m), 2):
            o[row[i] - 1, row[j] - 1] += 1 / (m - 1)
    nc = o.sum(0)
    n = nc.sum()

    def d2(c, kk):
        if not ordinal:
            return float(c != kk)
        lo, hi = min(c, kk), max(c, kk)
        s = nc[lo:hi + 1].sum() - (nc[lo] + nc[hi]) / 2
        return s * s

    D = np.array([[d2(c, kk) for kk in range(K)] for c in range(K)])
    Do = (o * D).sum()
    De = (np.outer(nc, nc) * D).sum() / (n - 1)
    return 1 - Do / De


def mat(c, mask=None):
    X = np.column_stack([d[c].values for d in N])
    return X if mask is None else X[mask]


TT = {'so_nguoi_cham': R, 'file': [os.path.basename(f) for f in FILES]}

# ---------- đồng thuận ----------
def dong_thuan(mask, nhan):
    print(f'\n== Đồng thuận {R} người chấm — {nhan} (n={int(mask.sum())})')
    out = {}
    for c in C:
        X = mat(c, mask)
        a = kalpha(X)
        cap = {f'{TEN[i]}-{TEN[j]}': cohen_kappa_score(X[:, i], X[:, j], weights='quadratic') for i, j in itertools.combinations(range(R), 2)}
        lech = np.mean(X.max(1) - X.min(1) <= 1)
        trung = np.mean(X.max(1) == X.min(1))
        print(f"{ngan(c):15s} α_ord={a:.3f}  κ_w cặp: " + ' '.join(f'{p} {v:.3f}' for p, v in cap.items())
              + f"  trùng hết={trung:.1%}  lệch≤1 (max−min)={lech:.1%}  TB: " + ' '.join(f'{TEN[i]} {X[:, i].mean():.2f}' for i in range(R)))
        out[ngan(c)] = {'alpha_ord': a, 'kappa_w_cap': cap, 'trung_het': trung, 'lech_le_1': lech}
    X = mat('loi', mask)
    a = kalpha(X, K=2, ordinal=False)
    cap = {f'{TEN[i]}-{TEN[j]}': cohen_kappa_score(X[:, i], X[:, j]) for i, j in itertools.combinations(range(R), 2)}
    print(f"{'Có lỗi sự kiện':15s} α_nom={a:.3f}  κ cặp: " + ' '.join(f'{p} {v:.3f}' for p, v in cap.items())
          + '  tỉ lệ: ' + ' '.join(f'{TEN[i]} {X[:, i].mean():.1%}' for i in range(R)))
    out['Có lỗi sự kiện'] = {'alpha_nom': a, 'kappa_cap': cap}
    return out


TT['dong_thuan_tat_ca'] = dong_thuan(np.ones(len(he), bool), 'cả 4 hệ')
TT['dong_thuan_khong_TransMTL'] = dong_thuan(he != TM, 'bỏ TransMTL (3 hệ mạnh)')
print('\nα_ord trong từng hệ:')
for c in C:
    print(f"  {ngan(c):15s} " + ' '.join(f"{h.split()[0][:7]}:{kalpha(mat(c, he == h)):.2f}" for h in HE))
print('Cờ lỗi trong tóm tắt vàng: α_nom=%.3f; tỉ lệ ' % kalpha(mat('loi', he == HE[0]), 2, False)
      + ' '.join(f"{TEN[i]} {N[i].loi[he == HE[0]].mean():.1%}" for i in range(R)))

# loại lỗi khi tất cả cùng báo lỗi
L0 = np.column_stack([d['Loại lỗi'].fillna('').str.strip().str.lower() for d in N])
m = mat('loi').all(1)
print(f"Loại lỗi (khi cả {R} người cùng báo lỗi, n={m.sum()}): trùng hết {np.mean([len(set(r)) == 1 for r in L0[m]]):.1%}; κ cặp "
      + ' '.join(f'{TEN[i]}-{TEN[j]} {cohen_kappa_score(L0[m][:, i], L0[m][:, j]):.3f}' for i, j in itertools.combinations(range(R), 2)))

# ---------- điểm theo hệ ----------
t = N[0][['stt', 'article_id', 'he']].copy()
for c in C:
    t[c] = mat(c).mean(1)
t['loi_tb'] = mat('loi').mean(1)
t['loi_da_so'] = (mat('loi').sum(1) * 2 > R).astype(int)
print(f'\n== Điểm TB theo hệ (TB {R} người; ± SD theo bản tóm tắt)')
TT['theo_he'] = {}
for h in HE:
    s = t[t.he == h]
    print(f"{h:30s} " + '  '.join(f"{ngan(c)} {s[c].mean():.2f}±{s[c].std():.2f}" for c in C)
          + f"  lỗi TB {s.loi_tb.mean():.1%} (đa số {s.loi_da_so.mean():.1%}) | " + ' '.join(f"{TEN[i]} {N[i].loi[he == h].mean():.1%}" for i in range(R)))
    TT['theo_he'][h] = {**{ngan(c): s[c].mean() for c in C}, 'loi_tb': s.loi_tb.mean(), 'loi_da_so': s.loi_da_so.mean(),
                        'theo_nguoi': {TEN[i]: {**{ngan(c): N[i][c][he == h].mean() for c in C}, 'loi': N[i].loi[he == h].mean()} for i in range(R)}}
print('\n  theo từng người:')
for i in range(R):
    for h in HE:
        print(f"   {TEN[i]} {h:30s} " + ' '.join(f"{N[i][c][he == h].mean():.2f}" for c in C))

# thứ hạng 4 hệ có giống nhau giữa các người chấm không
print('\n  Thứ hạng 4 hệ theo từng người (Đúng nguồn):', {TEN[i]: list(pd.Series({h: N[i][C[0]][he == h].mean() for h in HE}).sort_values(ascending=False).index.str[:8]) for i in range(R)})

print(f'\n== TransMTL − hệ khác (cặp theo bài, TB {R} người), Wilcoxon + bootstrap 2000 lần KTC 95 %')
rng = np.random.RandomState(42)
P = t.pivot(index='stt', columns='he')
TT['TransMTL_tru_he_khac'] = {}
for h in HE[:3]:
    out, js = [], {}
    for c in C + ['loi_tb']:
        dd = (P[c][TM] - P[c][h]).values
        bs = [dd[rng.randint(0, len(dd), len(dd))].mean() for _ in range(2000)]
        p = wilcoxon(dd)[1] if np.any(dd != 0) else 1.0
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append(f"{ngan(c)} {dd.mean():+.2f} [{lo:+.2f};{hi:+.2f}] p={p:.1e}")
        js[ngan(c)] = {'delta': dd.mean(), 'ktc': [lo, hi], 'p_wilcoxon': p}
    print(f"  vs {h}: " + ' | '.join(out))
    TT['TransMTL_tru_he_khac'][h] = js
for c in C:
    X = P[c]; khac = X.drop(columns=TM)
    print(f"  {ngan(c):15s} TransMTL thấp nhất hẳn: {np.mean(X[TM].values < khac.min(1).values):.1%}  thấp nhất hoặc đồng hạng: {np.mean(X[TM].values <= khac.min(1).values):.1%}")

# ---------- người vs LLM giám khảo ----------
L = {}
for line in open('Results_Score/phan_bien/GIAM_KHAO_LLM_tho.jsonl'):
    r = json.loads(line)
    if r.get('loai') != 'diem':
        continue
    try:
        L[(r['he'], r['id'])] = json.loads(re.search(r'\{.*\}', r['tho'], re.S).group(0))
    except Exception:
        pass
hes = sorted({h for h, _ in L})
vang = [x for x in hes if 'tham' in x.lower() or 'vàng' in x.lower() or 'ref' in x.lower()]
llm_he = lambda h: h if h in hes else (vang[0] if h == HE[0] and vang else None)
rows = []
for idx, r in t.iterrows():
    x = L.get((llm_he(r.he), r.article_id))
    if x:
        rows.append({'he': r.he, **{f'H_{n}': r[c] for c, n in zip(C, CN)}, **{f'L_{n}': x[n] for n in CN},
                     'H_loi': r.loi_tb, 'L_loi': int(bool(x['co_loi_su_kien']))})
Q = pd.DataFrame(rows)
print(f'\n== Người (TB {R}) vs LLM giám khảo: {len(Q)} cặp', Q.he.value_counts().to_dict())
TT['nguoi_vs_LLM'] = {}
for nhan, q in [('tat_ca', Q), ('khong_TransMTL', Q[Q.he != TM])]:
    rho = {ngan(c): spearmanr(q[f'H_{n}'], q[f'L_{n}'])[0] for c, n in zip(C, CN)}
    rho['Có lỗi sự kiện'] = spearmanr(q.H_loi, q.L_loi)[0]
    print(f"  ρ {nhan:15s} " + ' '.join(f'{a} {v:.2f}' for a, v in rho.items()))
    TT['nguoi_vs_LLM'][nhan] = rho
for h in HE:
    s = Q[Q.he == h]
    print(f"  {h:30s} " + ' '.join(f"{ngan(c)} người {s[f'H_{n}'].mean():.2f}/LLM {s[f'L_{n}'].mean():.2f}" for c, n in zip(C, CN)))

t.to_csv('Results_Score/phan_bien/DANH_GIA_NGUOI_300_GOP.csv', index=False)
json.dump(TT, open('Results_Score/phan_bien/DANH_GIA_NGUOI_300_TOM_TAT.json', 'w'), ensure_ascii=False, indent=1, default=float)
print('\nĐã ghi Results_Score/phan_bien/DANH_GIA_NGUOI_300_GOP.csv + DANH_GIA_NGUOI_300_TOM_TAT.json')
