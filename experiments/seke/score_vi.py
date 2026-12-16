"""Re-score a finished Vietnamese SEKE run from its saved window predictions (no GPU, no retraining).

Reads Results_Score/seke/SEKE_vi_S<seed>/test_predictions.tsv + run_info.json and data/seke/vi/test.jsonl,
merges windows into articles exactly as run_seke.py does, and scores with the shared keyphrase scorer.
Articles without windows are scored with no predictions.
Run from the repo root: python experiments/seke/score_vi.py 41 42 43
"""
import json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import pandas as pd
from transmtl import paths
sys.path.insert(0, paths.BASELINES_DIR)
from danh_gia import cham_tu_khoa, ghi_ket_qua
from du_lieu import doc_tap

test = doc_tap("test")
ids = [json.loads(l)["id"] for l in open(os.path.join(ROOT, "data/seke/vi/test.jsonl"), encoding="utf-8")]
for seed in sys.argv[1:] or ["41", "42", "43"]:
    run = os.path.join(ROOT, f"Results_Score/seke/SEKE_vi_S{seed}")
    df = pd.read_csv(os.path.join(run, "test_predictions.tsv"), sep="\t", keep_default_na=False)
    win = [[p for p in s.split(";") if p] for s in df["preds"]]
    assert len(win) == len(ids), (len(win), len(ids))
    merged = {}
    for i, p in zip(ids, win):
        seen = merged.setdefault(i, [])
        seen.extend(x for x in p if x not in seen)
    preds = [merged.get(str(b["id"]), []) for b in test]
    info = json.load(open(os.path.join(run, "run_info.json"), encoding="utf-8"))
    kq = cham_tu_khoa(preds, [b["gold"] for b in test], [b["content"] for b in test])
    kq.update({k: info[k] for k in ("system", "backbone", "max_length", "seed", "parameters", "trainable_parameters",
                                    "hyper_parameters", "precision", "best_epoch", "best_val_F1@10", "epochs_run",
                                    "training_time_s", "history", "seke_protocol_test_all") if k in info})
    kq.update({"thoi_gian_suy_luan_test_s": info["test_time_s"], "suy_luan_s_moi_bai": info["test_time_s"] / len(test),
               "test_windows": len(ids), "test_articles_without_windows": [str(b["id"]) for b in test if str(b["id"]) not in merged]})
    ghi_ket_qua(f"tu_khoa_SEKE_mDeBERTa_S{seed}", kq,
                [{"id": b["id"], "pred": p, "gold": b["gold"]} for b, p in zip(test, preds)])
    print(f"S{seed}: F1 {kq['F1-score']:.4f} (P {kq['Precision']:.4f}, R {kq['Recall']:.4f}) | present {kq['present_F1']:.4f}"
          f" | absent {kq['absent_F1']:.4f} | phrases/article {kq['so_cum_du_doan_TB']:.2f} | best epoch {kq.get('best_epoch')}"
          f" | missing {kq['test_articles_without_windows']}", flush=True)
