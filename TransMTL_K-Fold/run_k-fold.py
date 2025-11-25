# run_code.py
import os
import time
import torch
import conf as cfg
from train import train_model
from testing import run_test

# --- CẤU HÌNH 10 FOLD THÍ NGHIỆM ---
folds_config = [
    {
      "_fold": 0, "_note": "baseline",
      "NUM_LAYER": 4, "NUM_HEADS": 6, "DFF": 1024, "DROPOUT": 0.3, "LR_BASE": 3e-4, "WEIGHT_DECAY": 1e-3, "CLIP_NORM": 1.0,
      "ALPHA_SUM": 1.0, "ALPHA_KEY": 5.0, "MMOE_NUM_EXPERTS": 2, "MMOE_EXPERT_HIDDEN": 1024, "MMOE_GATE_HIDDEN": None,
      "MMOE_DROPOUT": 0.0, "MMOE_GATE_TEMPERATURE": 2.0, "MMOE_RESIDUAL_SCALE": 1.0, "WARMUP_MMOE_EPOCHS": 2, "MMOE_ENTROPY_LAMBDA": 0.0
    },
    {
      "_fold": 1, "_note": "A_increase_capacity",
      "NUM_LAYER": 6, "NUM_HEADS": 6, "DFF": 1536, "DROPOUT": 0.25, "LR_BASE": 2.5e-4, "WEIGHT_DECAY": 1e-3, "CLIP_NORM": 1.0,
      "ALPHA_SUM": 1.0, "ALPHA_KEY": 5.0, "MMOE_NUM_EXPERTS": 3, "MMOE_EXPERT_HIDDEN": 1536, "MMOE_GATE_HIDDEN": None,
      "MMOE_DROPOUT": 0.0, "MMOE_GATE_TEMPERATURE": 2.0, "MMOE_RESIDUAL_SCALE": 1.0, "WARMUP_MMOE_EPOCHS": 2, "MMOE_ENTROPY_LAMBDA": 0.0
    },
    {
      "_fold": 2, "_note": "B_increase_regularization",
      "NUM_LAYER": 4, "NUM_HEADS": 6, "DFF": 1024, "DROPOUT": 0.50, "LR_BASE": 3e-4, "WEIGHT_DECAY": 2e-3, "CLIP_NORM": 1.0,
      "ALPHA_SUM": 1.0, "ALPHA_KEY": 5.0, "MMOE_NUM_EXPERTS": 2, "MMOE_EXPERT_HIDDEN": 1024, "MMOE_GATE_HIDDEN": None,
      "MMOE_DROPOUT": 0.0, "MMOE_GATE_TEMPERATURE": 2.0, "MMOE_RESIDUAL_SCALE": 1.0, "WARMUP_MMOE_EPOCHS": 2, "MMOE_ENTROPY_LAMBDA": 0.0
    },
    {
      "_fold": 3, "_note": "C_MMoE_tuning",
      "NUM_LAYER": 4, "NUM_HEADS": 6, "DFF": 1024, "DROPOUT": 0.3, "LR_BASE": 3e-4, "WEIGHT_DECAY": 1e-3, "CLIP_NORM": 1.0,
      "ALPHA_SUM": 1.0, "ALPHA_KEY": 5.0, "MMOE_NUM_EXPERTS": 4, "MMOE_EXPERT_HIDDEN": 1536, "MMOE_GATE_HIDDEN": 256,
      "MMOE_DROPOUT": 0.05, "MMOE_GATE_TEMPERATURE": 1.0, "MMOE_RESIDUAL_SCALE": 0.5, "WARMUP_MMOE_EPOCHS": 2, "MMOE_ENTROPY_LAMBDA": 1e-4
    },
    {
      "_fold": 4, "_note": "D_LR_tuning",
      "NUM_LAYER": 4, "NUM_HEADS": 6, "DFF": 1024, "DROPOUT": 0.2, "LR_BASE": 5e-4, "WEIGHT_DECAY": 5e-4, "CLIP_NORM": 0.7,
      "ALPHA_SUM": 1.0, "ALPHA_KEY": 5.0, "MMOE_NUM_EXPERTS": 3, "MMOE_EXPERT_HIDDEN": 1024, "MMOE_GATE_HIDDEN": 128,
      "MMOE_DROPOUT": 0.05, "MMOE_GATE_TEMPERATURE": 2.5, "MMOE_RESIDUAL_SCALE": 1.5, "WARMUP_MMOE_EPOCHS": 2, "MMOE_ENTROPY_LAMBDA": 1e-5
    },
    {
      "_fold": 5, "_note": "E_prioritize_key",
      "NUM_LAYER": 4, "NUM_HEADS": 6, "DFF": 1024, "DROPOUT": 0.3, "LR_BASE": 3e-4, "WEIGHT_DECAY": 1e-3, "CLIP_NORM": 1.0,
      "ALPHA_SUM": 0.8, "ALPHA_KEY": 10.0, "MMOE_NUM_EXPERTS": 2, "MMOE_EXPERT_HIDDEN": 1024, "MMOE_GATE_HIDDEN": None,
      "MMOE_DROPOUT": 0.0, "MMOE_GATE_TEMPERATURE": 2.0, "MMOE_RESIDUAL_SCALE": 1.0, "WARMUP_MMOE_EPOCHS": 2, "MMOE_ENTROPY_LAMBDA": 0.0
    },
    {
      "_fold": 6, "_note": "A_plus_B",
      "NUM_LAYER": 6, "NUM_HEADS": 6, "DFF": 1536, "DROPOUT": 0.35, "LR_BASE": 2.5e-4, "WEIGHT_DECAY": 2e-3, "CLIP_NORM": 0.9,
      "ALPHA_SUM": 1.0, "ALPHA_KEY": 5.0, "MMOE_NUM_EXPERTS": 3, "MMOE_EXPERT_HIDDEN": 1536, "MMOE_GATE_HIDDEN": None,
      "MMOE_DROPOUT": 0.05, "MMOE_GATE_TEMPERATURE": 2.0, "MMOE_RESIDUAL_SCALE": 0.8, "WARMUP_MMOE_EPOCHS": 2, "MMOE_ENTROPY_LAMBDA": 1e-4
    },
    {
      "_fold": 7, "_note": "A_plus_C",
      "NUM_LAYER": 6, "NUM_HEADS": 6, "DFF": 1536, "DROPOUT": 0.25, "LR_BASE": 2.5e-4, "WEIGHT_DECAY": 1e-3, "CLIP_NORM": 1.0,
      "ALPHA_SUM": 1.0, "ALPHA_KEY": 5.0, "MMOE_NUM_EXPERTS": 4, "MMOE_EXPERT_HIDDEN": 1536, "MMOE_GATE_HIDDEN": 256,
      "MMOE_DROPOUT": 0.05, "MMOE_GATE_TEMPERATURE": 2.0, "MMOE_RESIDUAL_SCALE": 0.6, "WARMUP_MMOE_EPOCHS": 3, "MMOE_ENTROPY_LAMBDA": 1e-4
    },
    {
      "_fold": 8, "_note": "A_plus_B_plus_C",
      "NUM_LAYER": 6, "NUM_HEADS": 6, "DFF": 1536, "DROPOUT": 0.35, "LR_BASE": 2.5e-4, "WEIGHT_DECAY": 2e-3, "CLIP_NORM": 0.9,
      "ALPHA_SUM": 1.0, "ALPHA_KEY": 5.0, "MMOE_NUM_EXPERTS": 4, "MMOE_EXPERT_HIDDEN": 1536, "MMOE_GATE_HIDDEN": 256,
      "MMOE_DROPOUT": 0.05, "MMOE_GATE_TEMPERATURE": 1.0, "MMOE_RESIDUAL_SCALE": 0.5, "WARMUP_MMOE_EPOCHS": 3, "MMOE_ENTROPY_LAMBDA": 1e-4
    },
    {
      "_fold": 9, "_note": "robustness_repeat",
      "NUM_LAYER": 6, "NUM_HEADS": 6, "DFF": 1536, "DROPOUT": 0.35, "LR_BASE": 2.5e-4, "WEIGHT_DECAY": 2e-3, "CLIP_NORM": 0.9,
      "ALPHA_SUM": 1.0, "ALPHA_KEY": 5.0, "MMOE_NUM_EXPERTS": 4, "MMOE_EXPERT_HIDDEN": 1536, "MMOE_GATE_HIDDEN": 256,
      "MMOE_DROPOUT": 0.05, "MMOE_GATE_TEMPERATURE": 1.0, "MMOE_RESIDUAL_SCALE": 0.5, "WARMUP_MMOE_EPOCHS": 4, "MMOE_ENTROPY_LAMBDA": 1e-3
    }
]

# --- THAM SỐ CỐ ĐỊNH (LẤY TỪ CONF.PY) ---
DATA_PATH = "./Data/gen_final.csv"
PRETRAINED_VEC_PATH = "./word_embedding_pretrain/cc.vi.300.bin"
SYNONYM_PATH = "./Data/vietnamese_synonyms.json"
RESULT_DIR_LOSS = './Results_K-Fold_Loss'
RESULT_DIR_SCORE = './Results_K-Fold_Score'

if not os.path.exists(RESULT_DIR_LOSS):
    os.makedirs(RESULT_DIR_LOSS)
if not os.path.exists(RESULT_DIR_SCORE):
    os.makedirs(RESULT_DIR_SCORE)

if __name__ == "__main__":
    for fold in folds_config:
        fold_id = fold["_fold"]
        fold_note = fold["_note"]
        
        print(f"\n{'='*60}")
        print(f"🚀 STARTING FOLD {fold_id}: {fold_note}")
        print(f"{'='*60}")

        # Tạo đường dẫn lưu file weight riêng cho từng fold
        save_score_path = os.path.join(RESULT_DIR_SCORE, f'fold_{fold_id}_best_score.pt')
        save_loss_path = os.path.join(RESULT_DIR_LOSS, f'fold_{fold_id}_best_loss.pt')

        # Hàm lấy giá trị: Ưu tiên từ Fold config -> sau đó đến cfg -> cuối cùng là None
        def get_val(key, default=None):
            return fold.get(key, getattr(cfg, key, default))

        # Gọi Training
        print(f"Training Fold {fold_id}...")
        train_model(
            data_path=DATA_PATH,
            save_score_path=save_score_path,
            save_loss_path=save_loss_path,
            
            # Các tham số động (Thay đổi theo fold)
            num_layers=get_val("NUM_LAYER"),
            num_heads=get_val("NUM_HEADS"),
            dff=get_val("DFF"),
            dropout=get_val("DROPOUT"),
            lr=get_val("LR_BASE"),
            weight_decay=get_val("WEIGHT_DECAY"),
            clip_norm=get_val("CLIP_NORM"),
            alpha_sum=get_val("ALPHA_SUM"),
            alpha_key_base=get_val("ALPHA_KEY"),
            
            mmoe_num_experts=get_val("MMOE_NUM_EXPERTS"),
            mmoe_expert_hidden=get_val("MMOE_EXPERT_HIDDEN"),
            mmoe_gate_hidden=get_val("MMOE_GATE_HIDDEN"),
            mmoe_dropout=get_val("MMOE_DROPOUT"),
            mmoe_gate_temperature=get_val("MMOE_GATE_TEMPERATURE"),
            mmoe_residual_scale=get_val("MMOE_RESIDUAL_SCALE"),
            warmup_mmoe=get_val("WARMUP_MMOE_EPOCHS"),
            entropy_lambda=get_val("MMOE_ENTROPY_LAMBDA"),

            # Các tham số tĩnh (Lấy từ cfg)
            d_model=cfg.D_MODEL,
            len_in=cfg.LEN_IN,
            len_out=cfg.LEN_OUT,
            freeze_embeddings=cfg.FREEZE_EMBEDDINGS,
            mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
            num_epochs=cfg.NUM_EPOCHS,
            warmup_key=cfg.WARMUP_KEY_EPOCHS,
            ignore_index=cfg.IGNORE_INDEX,
            num_workers=cfg.NUM_WORKERS,
            batch_size=cfg.BATCH_SIZE,
            use_mmoe=cfg.USE_MMOE, # Vẫn lấy từ cfg, giả định là True
            use_synonym=cfg.USE_SYNONYM,
            pad_idx=cfg.PAD_IDX,
            label_smoothing=cfg.LABEL_SMOOTHING,
            pretrained_vec_path=PRETRAINED_VEC_PATH,
            synonym_path=SYNONYM_PATH,
            device=cfg.DEVICE
        )

        # Gọi Testing (Score Weight)
        print(f"\n--- Testing Fold {fold_id} (Best Score) ---")
        if os.path.exists(save_score_path):
            run_test(
                path_weight=save_score_path,
                data_path=DATA_PATH,
                len_in=cfg.LEN_IN,
                len_out=cfg.LEN_OUT,
                num_workers=cfg.NUM_WORKERS,
                batch_size=cfg.BATCH_SIZE,
                d_model=cfg.D_MODEL,
                pad_idx=cfg.PAD_IDX,
                pretrained_vec_path=PRETRAINED_VEC_PATH,
                ignore_index=cfg.IGNORE_INDEX,
                device=cfg.DEVICE,
                
                # Truyền lại cấu trúc model của Fold để load đúng weight
                num_layers=get_val("NUM_LAYER"),
                num_heads=get_val("NUM_HEADS"),
                dff=get_val("DFF"),
                dropout=get_val("DROPOUT"),
                freeze_embeddings=cfg.FREEZE_EMBEDDINGS,
                mmoe_num_experts=get_val("MMOE_NUM_EXPERTS"),
                mmoe_expert_hidden=get_val("MMOE_EXPERT_HIDDEN"),
                mmoe_gate_hidden=get_val("MMOE_GATE_HIDDEN"),
                mmoe_dropout=get_val("MMOE_DROPOUT"),
                mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
                mmoe_gate_temperature=get_val("MMOE_GATE_TEMPERATURE"),
                mmoe_residual_scale=get_val("MMOE_RESIDUAL_SCALE"),
                
                use_mmoe=cfg.USE_MMOE,
                n_examples=3
            )
        else:
            print(f"⚠️ Không tìm thấy file weight: {save_score_path}")

        # Gọi Testing (Loss Weight)
        print(f"\n--- Testing Fold {fold_id} (Best Loss) ---")
        if os.path.exists(save_loss_path):
            run_test(
                path_weight=save_loss_path,
                data_path=DATA_PATH,
                len_in=cfg.LEN_IN,
                len_out=cfg.LEN_OUT,
                num_workers=cfg.NUM_WORKERS,
                batch_size=cfg.BATCH_SIZE,
                d_model=cfg.D_MODEL,
                pad_idx=cfg.PAD_IDX,
                pretrained_vec_path=PRETRAINED_VEC_PATH,
                ignore_index=cfg.IGNORE_INDEX,
                device=cfg.DEVICE,
                
                # Truyền lại cấu trúc model của Fold
                num_layers=get_val("NUM_LAYER"),
                num_heads=get_val("NUM_HEADS"),
                dff=get_val("DFF"),
                dropout=get_val("DROPOUT"),
                freeze_embeddings=cfg.FREEZE_EMBEDDINGS,
                mmoe_num_experts=get_val("MMOE_NUM_EXPERTS"),
                mmoe_expert_hidden=get_val("MMOE_EXPERT_HIDDEN"),
                mmoe_gate_hidden=get_val("MMOE_GATE_HIDDEN"),
                mmoe_dropout=get_val("MMOE_DROPOUT"),
                mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
                mmoe_gate_temperature=get_val("MMOE_GATE_TEMPERATURE"),
                mmoe_residual_scale=get_val("MMOE_RESIDUAL_SCALE"),
                
                use_mmoe=cfg.USE_MMOE,
                n_examples=0 # Không cần in thêm ví dụ
            )
        
        print(f"✅ FINISHED FOLD {fold_id}")

        # --- PHẦN THÊM MỚI: NGHỈ NGƠI ---
        # Chỉ nghỉ nếu không phải là fold cuối cùng
        if fold_id < len(folds_config) - 1:
            print("\n" + "="*40)
            print("💤 GPU Resting for 60 seconds...")
            print("="*40 + "\n")
            
            # Giải phóng bộ nhớ đệm của CUDA trước khi nghỉ
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
            time.sleep(60)
        # --------------------------------
        