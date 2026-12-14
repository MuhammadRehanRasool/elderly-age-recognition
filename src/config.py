"""Central configuration: paths, age groups, seed and hyperparameters."""
from pathlib import Path

# ---------------- paths ----------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "utkface" / "UTKFace"
EXTERNAL_DIR = ROOT / "data" / "external"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
SPLITS_CSV = OUTPUTS_DIR / "splits.csv"

# ---------------- labels ----------------
MAX_AGE = 100                     # ages > 100 are clipped (Assumption 2)
NUM_AGE_CLASSES = MAX_AGE + 1     # K = 101 (ages 0..100), DEX head

# Age groups: name -> inclusive (low, high). Elderly = 60+ (WHO).
AGE_GROUPS = {
    "Child": (0, 17),
    "Young Adult": (18, 39),
    "Middle-Aged": (40, 59),
    "Elderly": (60, MAX_AGE),
}
GROUP_NAMES = list(AGE_GROUPS.keys())
ELDERLY_IDX = GROUP_NAMES.index("Elderly")

GENDERS = {0: "Male", 1: "Female"}
RACES = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Other"}

# ---------------- experiment ----------------
SEED = 42
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)   # train / val / test
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BATCH_SIZE = 64
