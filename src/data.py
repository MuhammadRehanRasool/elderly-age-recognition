"""UTKFace loading, stratified splitting, balanced sampling, uint8 image cache and GPU preprocessing."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import WeightedRandomSampler

from . import config as C


# ---------------------------------------------------------------- labels
def age_to_group(age: int) -> int:
    """Map an age in years to a group index (0=Child .. 3=Elderly)."""
    for idx, (lo, hi) in enumerate(C.AGE_GROUPS.values()):
        if lo <= age <= hi:
            return idx
    raise ValueError(f"age {age} outside all groups")


def parse_filename(name: str):
    """'age_gender_race_datetime.jpg.chip.jpg' -> (age, gender, race) or None if malformed."""
    parts = name.split("_")
    if len(parts) != 4:
        return None
    try:
        age, gender, race = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None
    if gender not in C.GENDERS or race not in C.RACES or age < 0:
        return None
    return age, gender, race


def load_utkface(folder: Path = C.DATA_DIR):
    """Return (DataFrame[path, age, raw_age, gender, race, group, group_name], list_of_skipped_names)."""
    rows, skipped = [], []
    for p in sorted(Path(folder).glob("*.jpg")):
        parsed = parse_filename(p.name)
        if parsed is None:
            skipped.append(p.name)
            continue
        age, gender, race = parsed
        rows.append((str(p), min(age, C.MAX_AGE), age, gender, race))
    df = pd.DataFrame(rows, columns=["path", "age", "raw_age", "gender", "race"])
    df["group"] = df["age"].map(age_to_group)
    df["group_name"] = df["group"].map(dict(enumerate(C.GROUP_NAMES)))
    return df, skipped


# ---------------------------------------------------------------- split
def make_splits(df: pd.DataFrame, seed: int = C.SEED) -> pd.DataFrame:
    """Stratified (by age group) 70/15/15 split. Adds a 'split' column."""
    _, f_val, f_test = C.SPLIT_FRACTIONS
    train_df, rest = train_test_split(
        df, test_size=f_val + f_test, stratify=df["group"], random_state=seed)
    val_df, test_df = train_test_split(
        rest, test_size=f_test / (f_val + f_test), stratify=rest["group"], random_state=seed)
    out = pd.concat([train_df.assign(split="train"),
                     val_df.assign(split="val"),
                     test_df.assign(split="test")])
    return out.sort_index()


# ---------------------------------------------------------------- display
def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalisation for display (C,H,W) -> (H,W,C) in [0,1]."""
    mean = torch.tensor(C.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(C.IMAGENET_STD).view(3, 1, 1)
    return (x.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0)


# ---------------------------------------------------------------- sampling
def balanced_sampler(groups: np.ndarray, seed: int = C.SEED, power: float = 0.5) -> WeightedRandomSampler:
    """Sample each image with probability proportional to frequency(group)^(-power).

    power=1 -> every group 25% (hard balancing: over-predicts Elderly, distorts the age prior);
    power=0.5 (square-root balancing) -> rare groups up-weighted but the prior stays realistic.
    """
    counts = np.bincount(groups, minlength=len(C.GROUP_NAMES))
    weights = counts[groups].astype(float) ** -power
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                 num_samples=len(groups), replacement=True, generator=gen)


# ---------------------------------------------------------------- fast path: uint8 cache + GPU augmentation
# JPEG decoding + PIL augmentation in DataLoader workers made one epoch take ~6 min on Windows.
# Instead: decode every 200x200 chip once into a memory-mapped uint8 array and augment whole
# batches on the GPU (one affine warp = crop + scale + rotation + flip + resize to 224).
CACHE_NPY = C.DATA_DIR.parents[1] / "utkface_200_uint8.npy"


def build_cache(paths, out=CACHE_NPY):
    """Decode all images (in `paths` order) into an (N,200,200,3) uint8 .npy file. Run once."""
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(paths), 200, 200, 3))
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        if img.size != (200, 200):
            img = img.resize((200, 200), Image.BILINEAR)
        arr[i] = np.asarray(img)
    arr.flush()
    return out


def load_cache(splits: pd.DataFrame):
    """Memory-mapped cache aligned with `splits` row order (rebuilt if missing or stale)."""
    if not CACHE_NPY.exists() or np.load(CACHE_NPY, mmap_mode="r").shape[0] != len(splits):
        build_cache(splits["path"].tolist())
    return np.load(CACHE_NPY, mmap_mode="r")


_MEAN = torch.tensor(C.IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(C.IMAGENET_STD).view(1, 3, 1, 1)


def gpu_preprocess(x: torch.Tensor, train: bool) -> torch.Tensor:
    """x: (B,200,200,3) uint8 on GPU -> (B,3,224,224) normalised float. Train adds per-sample augmentation:
    random-resized-crop (scale 0.85-1), rotation +-15 deg, h-flip, brightness/contrast +-30 %,
    saturation +-10 %, webcam-like low resolution (p=0.25) and Gaussian blur (p=0.2)."""
    import torch.nn.functional as F
    from torchvision.transforms.v2.functional import gaussian_blur

    x = x.permute(0, 3, 1, 2).float().div_(255)
    B, dev = x.shape[0], x.device
    if not train:
        x = F.interpolate(x, size=(C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", antialias=True, align_corners=False)
        return (x - _MEAN.to(dev)) / _STD.to(dev)

    lowres = torch.rand(B, device=dev) < 0.25          # webcam-like resolution loss
    if lowres.any():
        s = int(np.random.choice([64, 96, 128]))
        small = F.interpolate(x[lowres], size=(s, s), mode="bilinear", antialias=True, align_corners=False)
        x[lowres] = F.interpolate(small, size=(200, 200), mode="bilinear", align_corners=False)

    side = torch.empty(B, device=dev).uniform_(0.85, 1.0).sqrt()      # crop side as fraction of image
    ang = torch.empty(B, device=dev).uniform_(-15, 15).deg2rad()
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    tx, ty = ((torch.rand(2, B, device=dev) * 2 - 1) * (1 - side))      # crop position
    cos, sin = ang.cos() * side, ang.sin() * side
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 3, C.IMG_SIZE, C.IMG_SIZE), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    bright = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    contrast = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    sat = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.9, 1.1)
    gray = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:])
    x = gray + (x - gray) * sat
    x = x * bright
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * contrast + m
    blur = torch.rand(B, device=dev) < 0.2
    if blur.any():
        x[blur] = gaussian_blur(x[blur], kernel_size=[5, 5], sigma=[float(np.random.uniform(0.1, 1.5))] * 2)
    x = x.clamp_(0, 1)
    return (x - _MEAN.to(dev)) / _STD.to(dev)
