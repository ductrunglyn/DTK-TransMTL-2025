"""R1.10 - latency of the baselines with the protocol of experiments/revision/latency.py: idle GPU, 10 warm-up runs
with batch 1 (not timed), torch.cuda.synchronize around every measurement, generation and conversion to text or
phrases included.
(a) batch 1 on the same 500 random test articles as TransMTL (RandomState(0)); (b) batch 32 on the whole test set in
the original order (not sorted by length). Subword tokenisation (CPU) is done beforehand and not timed.
Every system keeps the inference configuration of the reported results (decoding chosen on validation; automatic
BF16 for ptr_seq2seq, FP32 for T5-small and PhoBERT), checkpoint of seed 42.
Usage: python experiments/revision/latency_baselines.py <system>
       <system> = bartpho_sum | vit5_sum | mt5_joint | t5small_sum | phobert_key
Output: Results_Score/phan_bien/DO_TRE_BASELINE_<system>.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import json, os, sys, time
import numpy as np, torch
ST = paths.BASELINES_DIR
sys.path.insert(0, ST)
OUT = os.path.abspath("Results_Score/phan_bien")
os.chdir(ST)
import cau_hinh as cfg
from du_lieu import doc_tap, cum_tu_nhan
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForTokenClassification

HE = sys.argv[1]
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False  # PyTorch default, set explicitly
test = doc_tap("test")
THU = os.environ.get("THU") == "1"  # quick test: 64 articles, nothing is written
if THU: test = test[:64]
gpu = lambda: os.popen("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader").read().strip()
kq = {"he": HE, "gpu": torch.cuda.get_device_name(0), "khac_tren_gpu": gpu(), "so_bai_test": len(test)}
K = cfg.CHECKPOINT; KQ = cfg.KET_QUA

if HE in ("bartpho_sum", "vit5_sum", "mt5_joint"):
    import ptr_seq2seq as P
    ten_mh, che_do, max_in = {"bartpho_sum": ("bartpho-syllable", "sum", 1024), "vit5_sum": ("vit5-base", "sum", 1024),
                              "mt5_joint": ("mt5-base", "joint", 1200)}[HE]
    ten = f"ptr_{ten_mh}_{che_do}_S42"
    goc = json.load(open(f"{KQ}/{ten}/test_results.json"))
    gm = goc["giai_ma_chon"]; ten_hf = P.MO_HINH[ten_mh][0]
    tok = AutoTokenizer.from_pretrained(ten_hf); bt = P.BoTach(tok); tok._them_bos = ten_mh.startswith("bartpho")
    d = [P.ma_hoa(b, bt, tok, max_in, 128, False, 512) for b in test]
    mh = P.MoHinh(ten_hf, che_do).to(dev); mh.load_state_dict(torch.load(f"{K}/{ten}.pt", map_location=dev)); mh.eval()
    kq.update(checkpoint=ten, giai_ma=gm, do_chinh_xac="automatic BF16 (as in the reported results)", tham_so=sum(p.numel() for p in mh.parameters()))

    @torch.no_grad()
    def mot_lo(idx):
        x, m, _, vt, _, mk = P.lo([d[i] for i in idx], tok.pad_token_id, dev, nhan=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = mh.s2s.generate(input_ids=x, attention_mask=m, max_new_tokens=128, early_stopping=True, **gm)
        tt = [tok.decode(z, skip_special_tokens=True).strip() for z in g]
        if che_do == "joint":  # same batch: add the CRF keyphrase branch
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc = mh.s2s.get_encoder()(input_ids=x, attention_mask=m).last_hidden_state
            tk = [cum_tu_nhan(test[i]["content"], test[i]["at"], nn + [0] * (len(test[i]["at"]) - len(nn)))
                  for i, nn in zip(idx, mh.crf.decode(mh.phat_xa(enc, vt), mask=mk))]
            return tt, tk
        return tt

elif HE == "t5small_sum":
    import tom_tat_t5 as T
    tok = AutoTokenizer.from_pretrained(T.TEN_MO_HINH)
    d = T.ma_hoa(tok, test, 512, 128)
    mh = AutoModelForSeq2SeqLM.from_pretrained(T.TEN_MO_HINH).to(dev); mh.load_state_dict(torch.load(f"{K}/tom_tat_T5-small.pt", map_location=dev)); mh.eval()
    kq.update(checkpoint="tom_tat_T5-small", giai_ma="num_beams 2, repetition_penalty 2,5, length_penalty 1,0, max_length 128",
              do_chinh_xac="FP32 (as in the reported results)", tham_so=sum(p.numel() for p in mh.parameters()))

    @torch.no_grad()
    def mot_lo(idx):
        x, m = T.lo([d[i] for i in idx], tok.pad_token_id, dev, co_nhan=False)
        g = mh.generate(input_ids=x, attention_mask=m, max_length=128, num_beams=2, repetition_penalty=2.5, length_penalty=1.0, early_stopping=True)
        return [tok.decode(z, skip_special_tokens=True) for z in g]

elif HE == "phobert_key":
    import tu_khoa_phobert as B
    tok = AutoTokenizer.from_pretrained(B.TEN_MO_HINH); bt = B.BoTach(tok)
    d = [B.cat_doan(b, bt, 254, False) for b in test]
    mh = AutoModelForTokenClassification.from_pretrained(B.TEN_MO_HINH, num_labels=5).to(dev)
    mh.load_state_dict(torch.load(f"{K}/tu_khoa_PhoBERT.pt", map_location=dev)); mh.eval()
    kq.update(checkpoint="tu_khoa_PhoBERT", do_chinh_xac="FP32 (as in the reported results)", tham_so=sum(p.numel() for p in mh.parameters()),
              ghi_chu="long articles are split into chunks of <= 254 subwords; all chunks of a batch run together")

    @torch.no_grad()
    def mot_lo(idx):
        return B.du_doan(mh, [test[i] for i in idx], [d[i] for i in idx], tok, dev, bs=10**6)
else:
    raise SystemExit(f"unknown system: {HE}")

# (a) batch 1, the same 500 articles as TransMTL
idx500 = np.random.RandomState(0).choice(len(test), 500, replace=False).tolist() if not THU else list(range(22))
for i in idx500[:10]: mot_lo([i])  # warm-up
torch.cuda.reset_peak_memory_stats(); ts = []
for i in idx500:
    torch.cuda.synchronize(); t = time.perf_counter(); mot_lo([i]); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
ts = np.array(ts)
kq["batch1"] = {"so_bai": len(ts), "trung_vi_s": float(np.median(ts)), "p95_s": float(np.percentile(ts, 95)), "TB_s": float(ts.mean()),
                "dinh_VRAM_GiB": torch.cuda.max_memory_allocated() / 2**30}
print("batch1", kq["batch1"], flush=True)
# (b) batch 32, whole test set, original order
torch.cuda.reset_peak_memory_stats(); tl = []; n = 0
for s in range(0, len(test), 32):
    idx = list(range(s, min(s + 32, len(test))))
    torch.cuda.synchronize(); t = time.perf_counter(); mot_lo(idx); torch.cuda.synchronize(); tl.append(time.perf_counter() - t); n += len(idx)
kq["batch32"] = {"so_bai": n, "s_moi_bai": float(sum(tl) / n), "trung_vi_lo_s": float(np.median(tl)), "p95_lo_s": float(np.percentile(tl, 95)),
                 "dinh_VRAM_GiB": torch.cuda.max_memory_allocated() / 2**30}
kq["khac_tren_gpu_cuoi"] = gpu()
THU or json.dump(kq, open(f"{OUT}/DO_TRE_BASELINE_{HE}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(kq, ensure_ascii=False, indent=1), flush=True)
