"""R1.10 — đo ĐỘ TRỄ các baseline theo ĐÚNG giao thức của experiments/revision/latency.py (TransMTL v4), 12/12/2026.
Giao thức chung: chỉ chạy khi GPU sạch (kiểm tra ở script hàng đợi); làm nóng 10 lần batch 1 (không tính);
torch.cuda.synchronize ở ranh giới đo; tính cả sinh đến hết + giải mã ra văn bản / cụm từ khoá;
(a) batch 1 trên CÙNG 500 bài test ngẫu nhiên (RandomState(0)) như TransMTL; (b) batch 32 trên toàn bộ test theo thứ tự gốc
(KHÔNG sắp theo độ dài — giống DataLoader của TransMTL). Tách subword (CPU) làm trước, không tính (giống TransMTL).
Mỗi hệ giữ đúng cấu hình suy luận đã dùng để ra kết quả trong bài (giải mã chọn trên val, độ chính xác số: BF16 tự động cho
ptr_seq2seq, FP32 cho T5-small và PhoBERT), checkpoint seed 42.
Cách dùng: python experiments/revision/latency_baselines.py <he>, he ∈ bartpho_sum | vit5_sum | mt5_joint | t5small_sum | phobert_key
Ra: Results_Score/phan_bien/DO_TRE_BASELINE_<he>.json"""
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
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False   # mặc định PyTorch, ghi rõ
test = doc_tap("test")
THU = os.environ.get("THU") == "1"   # chạy thử: 64 bài, 12 bài batch 1, KHÔNG ghi kết quả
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
    kq.update(checkpoint=ten, giai_ma=gm, do_chinh_xac="BF16 tự động (như lúc ra kết quả)", tham_so=sum(p.numel() for p in mh.parameters()))

    @torch.no_grad()
    def mot_lo(idx):
        x, m, _, vt, _, mk = P.lo([d[i] for i in idx], tok.pad_token_id, dev, nhan=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = mh.s2s.generate(input_ids=x, attention_mask=m, max_new_tokens=128, early_stopping=True, **gm)
        tt = [tok.decode(z, skip_special_tokens=True).strip() for z in g]
        if che_do == "joint":   # cùng lô: thêm nhánh CRF trích từ khoá (như ptr_seq2seq.trich)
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
              do_chinh_xac="FP32 (như lúc ra kết quả)", tham_so=sum(p.numel() for p in mh.parameters()))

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
    kq.update(checkpoint="tu_khoa_PhoBERT", do_chinh_xac="FP32 (như lúc ra kết quả)", tham_so=sum(p.numel() for p in mh.parameters()),
              ghi_chu="bài dài chia đoạn ≤254 subword; mọi đoạn của các bài trong lô chạy chung một lượt")

    @torch.no_grad()
    def mot_lo(idx):
        return B.du_doan(mh, [test[i] for i in idx], [d[i] for i in idx], tok, dev, bs=10**6)
else:
    raise SystemExit(f"he khong hop le: {HE}")

# (a) batch 1 — cùng 500 bài với TransMTL
idx500 = np.random.RandomState(0).choice(len(test), 500, replace=False).tolist() if not THU else list(range(22))
for i in idx500[:10]: mot_lo([i])                                  # làm nóng
torch.cuda.reset_peak_memory_stats(); ts = []
for i in idx500:
    torch.cuda.synchronize(); t = time.perf_counter(); mot_lo([i]); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
ts = np.array(ts)
kq["batch1"] = {"so_bai": len(ts), "trung_vi_s": float(np.median(ts)), "p95_s": float(np.percentile(ts, 95)), "TB_s": float(ts.mean()),
                "dinh_VRAM_GiB": torch.cuda.max_memory_allocated() / 2**30}
print("batch1", kq["batch1"], flush=True)
# (b) batch 32 — toàn bộ test, thứ tự gốc
torch.cuda.reset_peak_memory_stats(); tl = []; n = 0
for s in range(0, len(test), 32):
    idx = list(range(s, min(s + 32, len(test))))
    torch.cuda.synchronize(); t = time.perf_counter(); mot_lo(idx); torch.cuda.synchronize(); tl.append(time.perf_counter() - t); n += len(idx)
kq["batch32"] = {"so_bai": n, "s_moi_bai": float(sum(tl) / n), "trung_vi_lo_s": float(np.median(tl)), "p95_lo_s": float(np.percentile(tl, 95)),
                 "dinh_VRAM_GiB": torch.cuda.max_memory_allocated() / 2**30}
kq["khac_tren_gpu_cuoi"] = gpu()
THU or json.dump(kq, open(f"{OUT}/DO_TRE_BASELINE_{HE}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(kq, ensure_ascii=False, indent=1), flush=True)
