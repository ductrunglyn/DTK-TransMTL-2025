# Model and training hyper-parameters. The values read from V3_* variables (end of file) can be
# changed without editing this file.
DEVICE = "cuda"

# Model size and sequence lengths
LEN_IN = 512
LEN_OUT = 128
NUM_LAYER = 4
D_MODEL = 300
NUM_HEADS = 6
DFF = 1024
DROPOUT = 0.3
BATCH_SIZE = 24
NUM_WORKERS = 4
NUM_EPOCHS = 100

# Learning rate and optimiser
LR_BASE = 5e-5   
WEIGHT_DECAY = 1e-3
CLIP_NORM = 1.0

# Label smoothing for the summary cross-entropy (0.0 disables it)
LABEL_SMOOTHING = 0.15

SIZE_VOCAB = 40000  # BPE vocabulary size
USE_SYNONYM = False  # synonym synchronisation of the embeddings

# MMoE
USE_MMOE = None  # None = off, True = on
MMOE_NUM_EXPERTS = 4
MMOE_EXPERT_HIDDEN = 1024  # may be None
MMOE_GATE_HIDDEN = None
MMOE_DROPOUT = 0.0
MMOE_USE_RESIDUAL = True
MMOE_GATE_TEMPERATURE = 2.0
MMOE_RESIDUAL_SCALE = 1.0
WARMUP_MMOE_EPOCHS = 2
MMOE_ENTROPY_LAMBDA = 0.0

# BIOES labels
LABELS = {"O": 0, "B": 1, "I": 2, "E": 3, "S": 4}
IGNORE_INDEX = -100  # do not change to 0 (0 is the PAD token and the O label)
PAD_IDX = 0
FREEZE_EMBEDDINGS = False

# Overrides for the robustness and multi-seed runs. Pretraining, training and scoring all read this
# file, so one set of V3_* variables gives the whole run the same configuration.
import os as _os
NUM_LAYER = int(_os.environ.get("V3_NUM_LAYER", NUM_LAYER))
NUM_HEADS = int(_os.environ.get("V3_NUM_HEADS", NUM_HEADS))
DFF = int(_os.environ.get("V3_DFF", DFF))
DROPOUT = float(_os.environ.get("V3_DROPOUT", DROPOUT))
MMOE_NUM_EXPERTS = int(_os.environ.get("V3_MMOE_NUM_EXPERTS", MMOE_NUM_EXPERTS))
MMOE_DROPOUT = float(_os.environ.get("V3_MMOE_DROPOUT", MMOE_DROPOUT))
MMOE_GATE_TEMPERATURE = float(_os.environ.get("V3_MMOE_GATE_TEMPERATURE", MMOE_GATE_TEMPERATURE))
MMOE_ENTROPY_LAMBDA = float(_os.environ.get("V3_MMOE_ENTROPY_LAMBDA", MMOE_ENTROPY_LAMBDA))
SEED = int(_os.environ.get("V3_SEED", 42))
