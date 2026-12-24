"""R1.4 - LLM as a judge (in the style of G-Eval, Liu et al., 2023) on the 300 preselected articles.
Judge: Qwen/Qwen3-14B (not the Qwen3-8B model used as a system), no thinking, greedy decoding, JSON output. The judge
sees the source article (at most 1,500 syllables) and the summary, never the system name.
(1) Every summary is scored 1-5 for faithfulness, coverage, coherence and non-redundancy, with a factual-error flag
and an error type. (2) TransMTL is compared with every other system in BOTH orders, to check position bias.
Raw outputs are stored. Output: Results_Score/phan_bien/GIAM_KHAO_LLM.json and GIAM_KHAO_LLM_tho.jsonl
The prompts P1 and P2 are kept in Vietnamese, exactly as they were given to the judge (glossary in README.md).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import json, os, re, sys, numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from systems import tom_tat
import os
M = os.environ.get("GIAM_KHAO", "Qwen/Qwen3-14B"); BS = int(os.environ.get("BS", "2"))  # a larger batch does not fit in 32 GiB
THU = int(os.environ.get("THU", "0"))  # THU > 0: quick test on THU articles, written to *_thu files
mau = pd.read_csv("Results_Score/phan_bien/MAU_DANH_GIA_300.csv").article_id.tolist()
if THU: mau = mau[:THU]
RA = "Results_Score/phan_bien/GIAM_KHAO_LLM" + ("_thu" if THU else "")
te = pd.read_csv(paths.SPLIT_DIR + "/test.csv").set_index("article_id")
bai = {i: " ".join(str(te.loc[i, "content"]).split()[:1500]) for i in mau}
he, ref = tom_tat(42); he["Tóm tắt vàng (biên tập viên)"] = ref
P1 = ("Bạn là giám khảo đánh giá bản tóm tắt tin tức tiếng Việt. Đọc BÀI GỐC và BẢN TÓM TẮT, chấm theo thang 1–5 "
      "(1 = rất kém, 5 = rất tốt):\n- dung_nguon: mọi thông tin trong bản tóm tắt đều đúng với bài gốc, không bịa.\n"
      "- bao_quat: nêu được ý chính quan trọng nhất của bài.\n- mach_lac: câu văn trôi chảy, đúng ngữ pháp, dễ hiểu.\n"
      "- khong_du_thua: không lặp ý, không chi tiết thừa.\nĐồng thời cho biết co_loi_su_kien (true/false) và loai_loi "
      "(một trong: \"không\", \"thực thể\", \"con số\", \"quan hệ\", \"khác\").\nChỉ trả về JSON: {\"dung_nguon\":..,\"bao_quat\":..,"
      "\"mach_lac\":..,\"khong_du_thua\":..,\"co_loi_su_kien\":..,\"loai_loi\":\"..\"}\n\nBÀI GỐC:\n{bai}\n\nBẢN TÓM TẮT:\n{tt}")
P2 = ("Bạn là giám khảo đánh giá bản tóm tắt tin tức tiếng Việt. Đọc BÀI GỐC và hai bản tóm tắt A, B. Bản nào tốt hơn "
      "về tổng thể (đúng nguồn, bao quát ý chính, mạch lạc, không dư thừa)? Chỉ trả về JSON: {\"tot_hon\": \"A\"} hoặc "
      "{\"tot_hon\": \"B\"} hoặc {\"tot_hon\": \"ngang\"}.\n\nBÀI GỐC:\n{bai}\n\nBẢN A:\n{a}\n\nBẢN B:\n{b}")
def dien(p, **kw):
    for k, v in kw.items(): p = p.replace("{" + k + "}", str(v))
    return p
tok = AutoTokenizer.from_pretrained(M); tok.padding_side = "left"
mh = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
def hoi(prompts):
    out = []
    for i in range(0, len(prompts), BS):
        vb = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts[i:i + BS]]
        e = tok(vb, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad(): g = mh.generate(**e, max_new_tokens=96, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        out += [tok.decode(x[e["input_ids"].shape[1]:], skip_special_tokens=True) for x in g]
        if i % (BS * 25) == 0: print(f"[judge] {i + len(vb)}/{len(prompts)}", flush=True)
    return out
def js(s):
    m = re.search(r"\{.*?\}", s, flags=re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None
tho = open(RA + "_tho.jsonl", "w"); kq = {"giam_khao": M, "so_bai": len(mau), "diem": {}, "so_cap": {}}
# (1) score every summary
for ten, d in he.items():
    r = hoi([dien(P1, bai=bai[i], tt=d.get(i, "")) for i in mau]); v = [js(x) for x in r]
    for i, x, y in zip(mau, r, v): tho.write(json.dumps({"loai": "diem", "he": ten, "id": i, "tho": x}, ensure_ascii=False) + "\n")
    ok = [y for y in v if y and all(isinstance(y.get(c), (int, float)) for c in ("dung_nguon", "bao_quat", "mach_lac", "khong_du_thua"))]
    kq["diem"][ten] = {c: float(np.mean([y[c] for y in ok])) for c in ("dung_nguon", "bao_quat", "mach_lac", "khong_du_thua")}
    kq["diem"][ten].update({"ty_le_co_loi_su_kien": float(np.mean([bool(y.get("co_loi_su_kien")) for y in ok])),
                            "loai_loi": pd.Series([y.get("loai_loi") for y in ok]).value_counts().to_dict(), "loi_dinh_dang": len(v) - len(ok),
                            "_tung_bai": {i: y for i, y in zip(mau, v)}})
    print(ten, {k: v for k, v in kq["diem"][ten].items() if k != "_tung_bai"}, flush=True)
# (2) TransMTL against every other system, both orders
for ten in [t for t in he if t not in ("TransMTL v4", "Tóm tắt vàng (biên tập viên)", "TransMTL chỉ tóm tắt")]:
    a = hoi([dien(P2, bai=bai[i], a=he["TransMTL v4"][i], b=he[ten].get(i, "")) for i in mau])
    b = hoi([dien(P2, bai=bai[i], a=he[ten].get(i, ""), b=he["TransMTL v4"][i]) for i in mau])
    va = [(js(x) or {}).get("tot_hon") for x in a]; vb = [(js(x) or {}).get("tot_hon") for x in b]
    for i, x, y in zip(mau, a, b): tho.write(json.dumps({"loai": "so_cap", "he": ten, "id": i, "v4_la_A": x, "v4_la_B": y}, ensure_ascii=False) + "\n")
    # Seen from TransMTL: win / loss / tie; consistent when both orders give the same verdict
    ga = ["thang" if x == "A" else "thua" if x == "B" else "ngang" for x in va]; gb = ["thang" if x == "B" else "thua" if x == "A" else "ngang" for x in vb]
    nq = [x == y for x, y in zip(ga, gb)]
    kq["so_cap"][ten] = {"v4_thang": float(np.mean([x == "thang" and y == "thang" for x, y in zip(ga, gb)])),
                         "v4_thua": float(np.mean([x == "thua" and y == "thua" for x, y in zip(ga, gb)])),
                         "khong_nhat_quan_hoac_ngang": float(np.mean([not (x == y and x != "ngang") for x, y in zip(ga, gb)])),
                         "nhat_quan_hai_thu_tu": float(np.mean(nq)), "chon_vi_tri_A": float(np.mean([x == "A" for x in va + vb]))}
    print(ten, kq["so_cap"][ten], flush=True)
json.dump(kq, open(RA + ".json", "w"), ensure_ascii=False, indent=1)
