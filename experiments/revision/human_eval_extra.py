"""R1.4 - additional statistics of the human evaluation (3 annotators); run after human_eval_analysis.py.
- 95 % CI (bootstrap over articles, 2,000 resamples, seed 42) of the mean scores and of Krippendorff's alpha.
- Pairwise differences; Wilcoxon tests with Holm correction over 6 system pairs x 5 criteria = 30 tests.
- Error types per system; sensitivity to leaving out one annotator.
C, HE and the column names are the headers and system names of the Vietnamese sheets (glossary in README.md).
Output: Results_Score/phan_bien/DANH_GIA_NGUOI_300_BO_SUNG.json
"""
import pandas as pd, numpy as np, json, glob, itertools
from scipy.stats import wilcoxon
C = ['Đúng nguồn (1-5)', 'Bao quát (1-5)', 'Mạch lạc (1-5)', 'Không dư thừa (1-5)']; n_ = lambda c: c.split(' (')[0]
HE = ['Tóm tắt vàng (biên tập viên)', 'BARTpho-syllable', 'mT5-base đa nhiệm + CRF', 'TransMTL v4']
k = pd.read_csv('Results_Score/phan_bien/GAN_NHAN_300_KHOA.csv')
F = sorted(glob.glob('gan_nhan_300/PHIEU_GAN_NHAN_300_EVALUATED_*.xlsx')); R = len(F)
A = np.zeros((300, 4, 5, R)); LL = []
for r, f in enumerate(F):
    d = pd.read_excel(f, sheet_name='Phieu', dtype=str)
    d['stt'] = d['STT bài'].astype(int); d = d.merge(k[['stt', 'ma_ban', 'he_thong']], left_on=['stt', 'Mã bản'], right_on=['stt', 'ma_ban'])
    d['loi'] = (d['Có lỗi sự kiện'].str.strip().str.lower() == 'có').astype(float)
    for h, he in enumerate(HE):
        s = d[d.he_thong == he].sort_values('stt'); assert list(s.stt) == list(range(1, 301))
        A[:, h, :4, r] = s[C].astype(float).values; A[:, h, 4, r] = s.loi.values
    LL.append(d.groupby('he_thong')['Loại lỗi'].apply(lambda x: x.str.strip().str.lower().value_counts().to_dict()).unstack(fill_value=0))
CS = [n_(c) for c in C] + ['Có lỗi sự kiện']
idx = np.random.RandomState(42).randint(0, 300, (2000, 300))

def alpha(M, K, ordinal):
    """M: units x annotators, integer values 0..K-1."""
    M = M.astype(int); m = M.shape[1]
    cnt = np.stack([(M == v).sum(1) for v in range(K)], 1).astype(float)
    o = (cnt.T @ cnt - np.diag(cnt.sum(0))) / (m - 1); nc = o.sum(0); n = nc.sum()
    if ordinal:
        cs = np.concatenate([[0], np.cumsum(nc)])
        D = np.array([[(cs[max(a, b) + 1] - cs[min(a, b)] - (nc[a] + nc[b]) / 2) ** 2 if a != b else 0 for b in range(K)] for a in range(K)])
    else: D = 1 - np.eye(K)
    return 1 - (o * D).sum() / ((np.outer(nc, nc) * D).sum() / (n - 1))

out = {'alpha': {}, 'theo_he': {}, 'cap': {}, 'loai_loi': {}, 'bo_tung_nguoi': {}}
for nhan, hs in [('4 hệ', [0, 1, 2, 3]), ('3 hệ, bỏ TransMTL', [0, 1, 2]), ('tóm tắt vàng', [0])]:
    print('==', nhan); out['alpha'][nhan] = {}
    for j, c in enumerate(CS):
        B = A[:, hs, j, :] - (0 if j == 4 else 1); K = 2 if j == 4 else 5
        g = lambda X: alpha(X.reshape(-1, R), K, j < 4)
        a = g(B); lo, hi = np.percentile([g(B[i]) for i in idx], [2.5, 97.5])
        out['alpha'][nhan][c] = [a, lo, hi]; print(f'  α {c:15s} {a:.3f} [{lo:.3f}; {hi:.3f}]')
Z = A.mean(3)
for h, he in enumerate(HE):
    out['theo_he'][he] = {}
    for j, c in enumerate(CS):
        lo, hi = np.percentile(Z[idx, h, j].mean(1), [2.5, 97.5]); out['theo_he'][he][c] = [Z[:, h, j].mean(), lo, hi]
    print(f'{he:30s}', ' | '.join(f'{c} {v[0]:.3f} [{v[1]:.3f}; {v[2]:.3f}]' for c, v in out['theo_he'][he].items()))
ds = []
for a, b in itertools.combinations(range(4), 2):
    for j, c in enumerate(CS):
        x = Z[:, a, j] - Z[:, b, j]; lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5]); ds.append([f'{HE[a]} − {HE[b]}', c, x.mean(), lo, hi, wilcoxon(x)[1]])
o = np.argsort([x[5] for x in ds]); cur = 0
for i, t in enumerate(o): cur = max(cur, min(1, ds[t][5] * (len(ds) - i))); ds[t].append(cur)
for x in ds:
    out['cap'].setdefault(x[0], {})[x[1]] = dict(zip(['hieu', 'lo', 'hi', 'p', 'p_holm'], x[2:])); print(f'{x[0][:55]:55s} {x[1]:15s} {x[2]:+.2f} [{x[3]:+.2f}; {x[4]:+.2f}] p={x[5]:.1e} Holm={x[6]:.1e}')
print('Error types: counts per system (sum over the 3 annotators)'); t = sum(LL); print(t); out['loai_loi'] = t.T.to_dict()
for r in range(R):
    z = np.delete(A, r, 3).mean(3).mean(0); out['bo_tung_nguoi'][f'bỏ N{r+1}'] = z.tolist(); print(f'without N{r+1}:', np.round(z, 2).tolist())
json.dump(out, open('Results_Score/phan_bien/DANH_GIA_NGUOI_300_BO_SUNG.json', 'w'), ensure_ascii=False, indent=1, default=float)
