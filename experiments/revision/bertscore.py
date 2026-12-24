"""R1.4 - BERTScore (Zhang et al., 2020) with FacebookAI/xlm-roberta-large, layer 17 (the default of the
bert_score library for this model), without idf and without rescaling (no Vietnamese baseline exists), texts cut
at 510 tokens, special tokens removed, greedy cosine matching. Reports mean P/R/F1 on the 6,504 test articles and
the paired bootstrap CI (2,000 resamples) of TransMTL - other systems.
"""
import json, os, sys, numpy as np, torch
from transformers import AutoModel, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from systems import tom_tat
M = "FacebookAI/xlm-roberta-large"; LOP = 17
tok = AutoTokenizer.from_pretrained(M); mh = AutoModel.from_pretrained(M, torch_dtype=torch.float16).cuda().eval()
@torch.no_grad()
def nhung(ts, bs=64):
    out = []
    for i in range(0, len(ts), bs):
        e = tok(ts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        h = mh(**e, output_hidden_states=True).hidden_states[LOP].float()
        h = torch.nn.functional.normalize(h, dim=-1); m = e["attention_mask"].clone(); m[:, 0] = 0
        m[torch.arange(m.size(0)), e["attention_mask"].sum(1) - 1] = 0  # drop <s> and </s>
        out += [h[j][m[j].bool()].cpu() for j in range(h.size(0))]
    return out
he, ref = tom_tat(int(sys.argv[1]) if len(sys.argv) > 1 else 42); ids = list(ref)
E_ref = nhung([ref[i] for i in ids]); kq = {}; F = {}
for ten, d in he.items():
    E = nhung([d.get(i, "") or "." for i in ids]); P, Rr, F1 = [], [], []
    for a, b in zip(E, E_ref):
        if len(a) == 0 or len(b) == 0: P.append(0); Rr.append(0); F1.append(0); continue
        S = (a.cuda() @ b.cuda().T); p = S.max(1).values.mean().item(); r = S.max(0).values.mean().item()
        P.append(p); Rr.append(r); F1.append(2 * p * r / (p + r))
    F[ten] = np.array(F1); kq[ten] = {"P": float(np.mean(P)), "R": float(np.mean(Rr)), "F1": float(np.mean(F1))}
    print(ten, kq[ten], flush=True)
rng = np.random.RandomState(42); mau = [rng.randint(0, len(ids), len(ids)) for _ in range(2000)]
for ten in F:
    if ten == "TransMTL v4": continue
    d0 = F["TransMTL v4"] - F[ten]; bs = np.array([d0[ix].mean() for ix in mau])
    kq[ten]["TransMTL_tru_he_nay"] = {"chenh": float(d0.mean()), "KTC95": np.percentile(bs, [2.5, 97.5]).tolist()}
kq["_cau_hinh"] = {"mo_hinh": M, "lop": LOP, "idf": False, "rescale": False, "max_len": 512, "so_bai": len(ids)}
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42  # seeds other than 42 are written to separate files
json.dump(kq, open("Results_Score/phan_bien/BERTSCORE.json" if SEED == 42 else f"Results_Score/phan_bien/BERTSCORE_S{SEED}.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(kq, ensure_ascii=False, indent=1))
