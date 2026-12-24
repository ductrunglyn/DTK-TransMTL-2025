"""R1.4 - build the sheets for the human evaluation of the summaries.
- All 300 articles of MAU_DANH_GIA_300.csv (chosen before looking at any result, stratified by length x topic,
  seed 42), the same sample as for the LLM judge.
- Four summaries per article in random order with hidden system names (codes A-D): TransMTL, BARTpho-syllable,
  multi-task mT5-base + CRF and the editor's reference summary.
- Criteria as for the LLM judge: faithfulness, coverage, coherence, non-redundancy (1-5), factual-error flag, error type.
The instructions and column headers are in Vietnamese because the annotators are Vietnamese (glossary in README.md).
Output: gan_nhan_300/ (.xlsx sheet, .txt articles, list) and the key in Results_Score/phan_bien/ (hidden from annotators).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))  # repo root
from transmtl import paths
import os, sys, numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from systems import tom_tat

N = 300; RA = "gan_nhan_300"; KHOA = "Results_Score/phan_bien/GAN_NHAN_300_KHOA.csv"
HE = ["TransMTL v4", "BARTpho-syllable", "mT5-base đa nhiệm + CRF", "Tóm tắt vàng (biên tập viên)"]
mau = pd.read_csv("Results_Score/phan_bien/MAU_DANH_GIA_300.csv")
rng = np.random.RandomState(42)
chon = mau.article_id.tolist()
assert len(chon) == N
ds = mau.set_index("article_id").loc[chon].reset_index()

te = pd.read_csv(paths.SPLIT_DIR + "/test.csv").set_index("article_id")
he, ref = tom_tat(42); he["Tóm tắt vàng (biên tập viên)"] = ref
for h in HE: assert h in he and all(a in he[h] for a in chon), h

os.makedirs(f"{RA}/bai_goc", exist_ok=True)
ds.insert(0, "stt", range(1, N + 1)); ds["tieu_de"] = [te.loc[a, "title"] for a in chon]
ds.to_csv(f"{RA}/DANH_SACH_300.csv", index=False)
for s, a in zip(ds.stt, chon):
    with open(f"{RA}/bai_goc/{s:03d}_{a}.txt", "w") as f:
        f.write(f"{te.loc[a, 'title']}\n\n{' '.join(str(te.loc[a, 'content']).split())}\n")

hang, khoa = [], []
for s, a in zip(ds.stt, chon):
    tt = rng.permutation(len(HE))
    for j, k in enumerate(tt):
        ma = "ABCD"[j]; hang.append((s, a, ma, he[HE[k]][a])); khoa.append((s, a, ma, HE[k]))
pd.DataFrame(khoa, columns=["stt", "article_id", "ma_ban", "he_thong"]).to_csv(KHOA, index=False)

wb = Workbook(); hd = wb.active; hd.title = "Huong_dan"
for d in ["HƯỚNG DẪN GÁN NHÃN (300 bài × 4 bản tóm tắt = 1 200 dòng)", "",
          "Mỗi bài có 4 bản tóm tắt A–D, đã xáo thứ tự và ẩn nguồn. Đọc bài gốc (cột Bài gốc, hoặc thư mục bai_goc/), rồi chấm từng bản.",
          "Thang 1–5 (1 = rất kém, 5 = rất tốt):",
          "  • Đúng nguồn: mọi thông tin trong bản tóm tắt đều đúng với bài gốc, không bịa.",
          "  • Bao quát: nêu được ý chính quan trọng nhất của bài.",
          "  • Mạch lạc: câu văn trôi chảy, đúng ngữ pháp, dễ hiểu.",
          "  • Không dư thừa: không lặp ý, không chi tiết thừa.",
          "Có lỗi sự kiện: có / không.  Loại lỗi: không / thực thể / con số / quan hệ / khác.",
          "Ghi chú: tuỳ ý.", "",
          "Chấm độc lập từng bản; không cố đoán bản nào do máy hay người viết."]:
    hd.append([d])
hd.column_dimensions["A"].width = 120; hd["A1"].font = Font(bold=True, size=13)

ws = wb.create_sheet("Phieu")
cot = ["STT bài", "article_id", "Mã bản", "Tiêu đề", "Bài gốc", "Bản tóm tắt", "Đúng nguồn (1-5)", "Bao quát (1-5)",
       "Mạch lạc (1-5)", "Không dư thừa (1-5)", "Có lỗi sự kiện", "Loại lỗi", "Ghi chú"]
ws.append(cot)
for c in ws[1]: c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDEBF7"); c.alignment = Alignment(wrap_text=True, vertical="top")
for s, a, ma, t in hang:
    goc = " ".join(str(te.loc[a, "content"]).split()) if ma == "A" else "(xem dòng bản A)"
    ws.append([s, a, ma, te.loc[a, "title"], goc, t, None, None, None, None, None, None, None])
for i, w in enumerate([7, 12, 7, 30, 70, 60, 10, 10, 10, 10, 10, 11, 25]): ws.column_dimensions["ABCDEFGHIJKLM"[i]].width = w
for r in ws.iter_rows(min_row=2):
    for c in r: c.alignment = Alignment(wrap_text=True, vertical="top")
cuoi = len(hang) + 1
d15 = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True); ws.add_data_validation(d15); d15.add(f"G2:J{cuoi}")
dcl = DataValidation(type="list", formula1='"có,không"', allow_blank=True); ws.add_data_validation(dcl); dcl.add(f"K2:K{cuoi}")
dll = DataValidation(type="list", formula1='"không,thực thể,con số,quan hệ,khác"', allow_blank=True); ws.add_data_validation(dll); dll.add(f"L2:L{cuoi}")
ws.freeze_panes = "G2"; ws.auto_filter.ref = f"A1:M{cuoi}"
wb.save(f"{RA}/PHIEU_GAN_NHAN_300.xlsx")
print(N, "articles;", len(hang), "sheet rows;", ds.nhom_dai.value_counts().to_dict(), ds.chu_de.value_counts().to_dict())
